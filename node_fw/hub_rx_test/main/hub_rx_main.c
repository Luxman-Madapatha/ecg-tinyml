// ESP-NOW receive test for the ESP32-S3 hub (Mode B check before Part 1's firmware exists).
// The receive path here is what Part 1's rx_task needs: callback -> queue -> task.
//
// Serial output (115200 baud):
//   RX,seq,record,beat,label,rr_ms,t_us,rssi,crc32,status    status: ok | gap:N | dup | ooo
//   BAD,len,reason
//   STAT,t_s,rx,missing,dup,ooo,bad,dropped_queue
//   SEC,t_s,encrypt=on,rejected=N      (encryption on: frames ignored from other boards)
//   EVT,...

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "beat_image.h"  // bi_crc32
#include "esp_log.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "espnow_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

typedef struct {
    uint8_t mac[6];
    int8_t rssi;
    int16_t len;
    int64_t t_us;
    uint8_t data[sizeof(ecg_pkt_i8_t)];
} rx_item_t;

static QueueHandle_t s_q;
static volatile uint32_t s_q_drops;

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    rx_item_t it;
    it.t_us = esp_timer_get_time();  // timestamp first, before any copying
    memcpy(it.mac, info->src_addr, 6);
    it.rssi = info->rx_ctrl->rssi;
    it.len = len;
    memcpy(it.data, data, len < (int)sizeof it.data ? len : (int)sizeof it.data);
    if (xQueueSend(s_q, &it, 0) != pdTRUE) s_q_drops++;  // never block the Wi-Fi task
}

static void on_send(LINK_SEND_CB_ARGS) {}

// Sequence tracking with a 1024-wide window, so late packets are recognised as out-of-order
// (and taken off the missing count) or as duplicates.
#define WIN 1024
static uint32_t s_win[WIN / 32];
static bool s_have;
static uint32_t s_max;
static struct { uint32_t rx, missing, dup, ooo, bad; } s_st;

static inline void win_set(uint32_t s) { s_win[(s % WIN) / 32] |= 1u << (s % 32); }
static inline void win_clr(uint32_t s) { s_win[(s % WIN) / 32] &= ~(1u << (s % 32)); }
static inline bool win_get(uint32_t s) { return s_win[(s % WIN) / 32] & (1u << (s % 32)); }

static void track(uint32_t seq, char *status, size_t n)
{
    strcpy(status, "ok");
    if (!s_have || (seq < s_max && s_max - seq >= WIN - 24) || (seq > s_max && seq - s_max >= WIN - 24)) {
        if (s_have) printf("EVT,seq_restart,%" PRIu32 "->%" PRIu32 "\n", s_max, seq);
        memset(s_win, 0, sizeof s_win);
        s_have = true;
        s_max = seq;
        win_set(seq);
        return;
    }
    if (seq > s_max) {
        uint32_t gap = seq - s_max - 1;
        for (uint32_t s = s_max + 1; s < seq; s++) win_clr(s);
        win_set(seq);
        s_max = seq;
        if (gap) {
            s_st.missing += gap;
            snprintf(status, n, "gap:%" PRIu32, gap);
        }
    } else if (win_get(seq)) {
        s_st.dup++;
        strcpy(status, "dup");
    } else {
        win_set(seq);
        s_st.ooo++;
        if (s_st.missing) s_st.missing--;
        strcpy(status, "ooo");
    }
}

static void rx_task(void *arg)
{
    rx_item_t it;
    ecg_pkt_i8_t pkt;
    int64_t t_stats = esp_timer_get_time();
    for (;;) {
        if (xQueueReceive(s_q, &it, pdMS_TO_TICKS(500)) == pdTRUE) {
            if (!link_peer_allowed(it.mac)) continue;  // encryption on: only the configured node
            if (it.len != (int)sizeof(ecg_pkt_i8_t)) {
                s_st.bad++;
                printf("BAD,%d,length\n", it.len);
                continue;
            }
            memcpy(&pkt, it.data, sizeof pkt);  // copy out: header fields are unaligned
            if (!ecg_pkt_valid(&pkt, it.len)) {
                s_st.bad++;
                printf("BAD,%d,header\n", it.len);
                continue;
            }
#if CONFIG_HUB_SEND_ACK
            // ack first, so processing time here adds as little as possible to the node's RTT
            if (link_add_peer(it.mac) == ESP_OK) {
                link_ack_t ack = {.magic = LINK_ACK_MAGIC, .ver = 1, .type = 1, .seq = pkt.hdr.seq};
                esp_now_send(it.mac, (const uint8_t *)&ack, sizeof ack);
            }
#endif
            s_st.rx++;
            char status[16];
            track(pkt.hdr.seq, status, sizeof status);
            printf("RX,%" PRIu32 ",%u,%" PRIu32 ",%c,%u,%" PRId64 ",%d,%08" PRIX32 ",%s\n", pkt.hdr.seq,
                   pkt.hdr.record, pkt.hdr.beat, "NSVFQ"[pkt.hdr.label % 5], pkt.hdr.rr_ms, it.t_us, it.rssi,
                   bi_crc32(pkt.s, ECG_N_SAMPLES), status);
        }
        int64_t now = esp_timer_get_time();
        if (now - t_stats >= 10000000) {
            t_stats = now;
            printf("STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", now / 1e6,
                   s_st.rx, s_st.missing, s_st.dup, s_st.ooo, s_st.bad, s_q_drops);
            if (link_encrypted()) printf("SEC,%.1f,encrypt=on,rejected=%" PRIu32 "\n", now / 1e6, link_rejected());
        }
    }
}

void app_main(void)
{
    s_q = xQueueCreate(32, sizeof(rx_item_t));
    link_init(CONFIG_HUB_WIFI_SSID, CONFIG_HUB_WIFI_CHANNEL);
    if (link_add_configured_peer() != ESP_OK) return;  // encryption on: the node must be known in advance
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_send));
    printf("EVT,hub_ready (copy the mac above into the node's NODE_HUB_MAC)\n");
    xTaskCreate(rx_task, "rx", 4096, NULL, 6, NULL);
}
