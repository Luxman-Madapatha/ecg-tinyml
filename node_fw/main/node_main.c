// Mode B: ESP32-C5 virtual sensor node (also builds for a classic ESP32: idf.py set-target esp32).
// Replays beats stored in the "beats" flash partition (generator/export_node.py) to the S3 hub over
// ESP-NOW, in the same 204-byte packet format as Mode A, paced by each beat's rr_ms.
//
// Serial output, one line per event (115200 baud), read by node_fw/tools/serial_log.py:
//   TX,seq,preset,pos,record,beat,label,rr_ms,t_us,late_us,status,mac_us
//   ACK,seq,rtt_us,rssi
//   EVT,...           preset change, loop, pause, speed, link info
//   STAT,t_s,sent,ok,fail,err,acks,rtt_avg_us,rtt_max_us
// Serial commands (single key): 0-9 preset, n next, p pause/resume, f 1x/10x, r restart preset, s stats.

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "beat_image.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_log.h"
#include "esp_now.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "espnow_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#if CONFIG_NODE_LED_RGB
#include "led_strip.h"
#endif

static const char *TAG = "node";

#define RING 64  // send times kept for matching acks

static bi_image_t s_img;
static uint8_t s_peer[6];
static bool s_broadcast;

static SemaphoreHandle_t s_send_done;
static volatile esp_now_send_status_t s_send_status;
static volatile int64_t s_send_cb_us;

typedef struct { uint32_t seq; int64_t t_us; } sent_slot_t;
static sent_slot_t s_sent[RING];

typedef struct { uint32_t seq; int64_t t_us; int8_t rssi; } ack_item_t;
static QueueHandle_t s_ack_q;

// Requests from the button / serial tasks, applied by tx_task between beats.
static volatile int s_req_preset = -1;
static volatile bool s_paused;
static volatile int s_speed_x10 = CONFIG_NODE_SPEED_X10;
static volatile bool s_restart;
static volatile bool s_req_stats;
static int s_preset = CONFIG_NODE_START_PRESET;

static struct {
    uint32_t sent, ok, fail, err, acks;
    int64_t rtt_sum, rtt_max;
} s_st;

// ---------------------------------------------------------------- beat LED
// On for 60 ms per beat (long enough to see); on the C5's RGB LED the colour shows the label.

static esp_timer_handle_t s_led_timer;
#if CONFIG_NODE_LED_RGB
static led_strip_handle_t s_led;
static const uint8_t LABEL_RGB[5][3] = {{0, 40, 0}, {40, 20, 0}, {50, 0, 0}, {30, 0, 30}, {0, 0, 40}};  // N S V F Q
#endif

static void led_set(bool on, uint8_t label)
{
#if CONFIG_NODE_LED_RGB
    if (!s_led) return;
    if (on) {
        const uint8_t *c = LABEL_RGB[label % 5];
        led_strip_set_pixel(s_led, 0, c[0], c[1], c[2]);
        led_strip_refresh(s_led);
    } else {
        led_strip_clear(s_led);
    }
#elif CONFIG_NODE_LED_GPIO
    gpio_set_level(CONFIG_NODE_LED_PIN, on ? 1 : 0);
#else
    (void)on;
    (void)label;
#endif
}

static void led_off_cb(void *arg) { led_set(false, 0); }

static void led_init(void)
{
#if CONFIG_NODE_LED_RGB
    led_strip_config_t cfg = {.strip_gpio_num = CONFIG_NODE_LED_PIN, .max_leds = 1};
    led_strip_rmt_config_t rmt = {.clk_src = RMT_CLK_SRC_DEFAULT, .resolution_hz = 10 * 1000 * 1000};
    if (led_strip_new_rmt_device(&cfg, &rmt, &s_led) != ESP_OK) {
        ESP_LOGW(TAG, "RGB LED on GPIO%d not available; continuing without it", CONFIG_NODE_LED_PIN);
        s_led = NULL;
        return;
    }
    led_strip_clear(s_led);
#elif CONFIG_NODE_LED_GPIO
    gpio_reset_pin(CONFIG_NODE_LED_PIN);
    gpio_set_direction(CONFIG_NODE_LED_PIN, GPIO_MODE_OUTPUT);
#endif
    const esp_timer_create_args_t ta = {.callback = led_off_cb, .name = "led_off"};
    esp_timer_create(&ta, &s_led_timer);
}

// interval_us: time to the next beat. The flash lasts at most half of it, so the off-timer has
// always fired before the next beat touches the LED (the LED driver is not shared between tasks).
static void led_beat(uint8_t label, int64_t interval_us)
{
    int64_t on_us = interval_us / 2 < 60000 ? interval_us / 2 : 60000;
    if (on_us < 1000) return;  // very high replay speeds: skip the LED
    esp_timer_stop(s_led_timer);  // harmless if not running
    led_set(true, label);
    esp_timer_start_once(s_led_timer, on_us);
}

// ---------------------------------------------------------------- ESP-NOW callbacks (Wi-Fi task)

static void on_send(LINK_SEND_CB_ARGS)
{
    s_send_cb_us = esp_timer_get_time();
    s_send_status = status;
    xSemaphoreGive(s_send_done);
}

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (len != sizeof(link_ack_t)) return;
    if (link_encrypted() && memcmp(info->src_addr, s_peer, 6)) return;  // only our hub
    link_ack_t ack;
    memcpy(&ack, data, sizeof ack);
    if (ack.magic != LINK_ACK_MAGIC || ack.type != 1) return;
    ack_item_t it = {.seq = ack.seq, .t_us = esp_timer_get_time(), .rssi = info->rx_ctrl->rssi};
    xQueueSend(s_ack_q, &it, 0);
}

// ---------------------------------------------------------------- helpers

static void wait_until(int64_t target_us)
{
    for (;;) {
        int64_t left = target_us - esp_timer_get_time();
        if (left <= 0) return;
        if (left > 3000) {
            vTaskDelay(pdMS_TO_TICKS((left - 2000) / 1000));  // sleep most of it
        } else if (left > 1500) {
            vTaskDelay(1);
        }
        // under 1.5 ms left: spin, so the packet leaves within a few microseconds of its time
    }
}

static void print_preset(void)
{
    const bi_preset_t *p = &s_img.presets[s_preset];
    printf("EVT,preset,%d,%s,beats=%" PRIu32 "\n", s_preset, p->name, p->count);
}

static void print_stats(void)
{
    printf("STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRId64 ",%" PRId64 "\n",
           esp_timer_get_time() / 1e6, s_st.sent, s_st.ok, s_st.fail, s_st.err, s_st.acks,
           s_st.acks ? s_st.rtt_sum / s_st.acks : 0, s_st.rtt_max);
}

static void drain_acks(void)
{
    ack_item_t it;
    while (xQueueReceive(s_ack_q, &it, 0) == pdTRUE) {
        sent_slot_t sl = s_sent[it.seq % RING];
        if (sl.seq != it.seq) continue;  // too old, slot reused
        int64_t rtt = it.t_us - sl.t_us;
        s_st.acks++;
        s_st.rtt_sum += rtt;
        if (rtt > s_st.rtt_max) s_st.rtt_max = rtt;
        printf("ACK,%" PRIu32 ",%" PRId64 ",%d\n", it.seq, rtt, it.rssi);
    }
}

// ---------------------------------------------------------------- tasks

static void tx_task(void *arg)
{
    ecg_pkt_i8_t pkt;
    uint32_t seq = 0, pos = 0;
    int64_t t0 = 0, t_sched = 0, t_stats = esp_timer_get_time();
    bool first = true;
    print_preset();

    for (;;) {
        // apply requests between beats
        int req = s_req_preset;
        if (req >= 0) {
            s_req_preset = -1;
            s_preset = req % s_img.hdr->n_presets;
            pos = 0;
            first = true;
            print_preset();
        }
        if (s_restart) {
            s_restart = false;
            pos = 0;
            first = true;
            printf("EVT,restart,%d\n", s_preset);
        }
        if (s_req_stats) {
            s_req_stats = false;
            print_stats();
        }
        if (s_paused) {
            drain_acks();
            first = true;  // restart the timeline when resumed
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        const bi_preset_t *p = &s_img.presets[s_preset];
        const bi_beat_t *b = &s_img.beats[p->first + pos];
        int speed = s_speed_x10 > 0 ? s_speed_x10 : 10;
        if (first) {
            t0 = esp_timer_get_time();
            t_sched = 0;
            first = false;
        } else {
            t_sched += (int64_t)b->rr_ms * 10000 / speed;  // rr_ms * 1000 us * 10 / speed_x10
        }
        int64_t target = t0 + t_sched;
        wait_until(target);
        int64_t late = esp_timer_get_time() - target;

        bi_make_packet(b, seq, &pkt);
        xSemaphoreTake(s_send_done, 0);  // clear a stale give
        int64_t t_send = esp_timer_get_time();
        s_sent[seq % RING] = (sent_slot_t){.seq = seq, .t_us = t_send};
        esp_err_t e = esp_now_send(s_peer, (const uint8_t *)&pkt, sizeof pkt);

        const char *status;
        int64_t mac_us = -1;
        if (e != ESP_OK) {
            status = (e == ESP_ERR_ESPNOW_NO_MEM) ? "nomem" : "err";
            s_st.err++;
        } else if (xSemaphoreTake(s_send_done, pdMS_TO_TICKS(100)) != pdTRUE) {
            status = "timeout";
            s_st.err++;
        } else {
            mac_us = s_send_cb_us - t_send;  // air time incl. MAC retries (unicast)
            if (s_send_status == ESP_NOW_SEND_SUCCESS) {
                status = "ok";
                s_st.ok++;
            } else {
                status = "fail";  // no MAC ack after all retries: counts as lost on air
                s_st.fail++;
            }
        }
        led_beat(b->label, (int64_t)b->rr_ms * 10000 / speed);  // after the send, never delays a packet
        s_st.sent++;

#if CONFIG_NODE_LOG_EVERY_PACKET
        printf("TX,%" PRIu32 ",%d,%" PRIu32 ",%u,%" PRIu32 ",%c,%u,%" PRId64 ",%" PRId64 ",%s,%" PRId64 "\n",
               seq, s_preset, pos, b->record, b->beat, "NSVFQ"[b->label % 5], b->rr_ms, t_send, late, status,
               mac_us);
#endif
        drain_acks();

        seq++;
        if (++pos >= p->count) {
            pos = 0;
            printf("EVT,loop,%d,seq=%" PRIu32 "\n", s_preset, seq);
        }
        int64_t now = esp_timer_get_time();
        if (now - t_stats >= 10000000) {
            t_stats = now;
            print_stats();
        }
    }
}

static void button_task(void *arg)
{
    gpio_config_t io = {
        .pin_bit_mask = 1ULL << CONFIG_NODE_BUTTON_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
    };
    gpio_config(&io);
    int stable = 1, last = 1, same = 0;
    for (;;) {
        int lvl = gpio_get_level(CONFIG_NODE_BUTTON_GPIO);
        same = (lvl == last) ? same + 1 : 0;
        last = lvl;
        if (same == 5 && lvl != stable) {  // 5 x 10 ms debounce
            stable = lvl;
            if (stable == 0) s_req_preset = (s_preset + 1) % s_img.hdr->n_presets;  // pressed
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

static void uart_task(void *arg)
{
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);
    uint8_t c;
    for (;;) {
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100)) != 1) continue;
        if (c >= '0' && c <= '9') {
            if (c - '0' < s_img.hdr->n_presets) s_req_preset = c - '0';
        } else if (c == 'n') {
            s_req_preset = (s_preset + 1) % s_img.hdr->n_presets;
        } else if (c == 'p') {
            s_paused = !s_paused;
            printf("EVT,%s\n", s_paused ? "paused" : "resumed");
        } else if (c == 'f') {
            s_speed_x10 = (s_speed_x10 == 10) ? 100 : 10;
            s_restart = true;
            printf("EVT,speed,%d.%d\n", s_speed_x10 / 10, s_speed_x10 % 10);
        } else if (c == 'r') {
            s_restart = true;
        } else if (c == 's') {
            s_req_stats = true;
        }
    }
}

// ---------------------------------------------------------------- main

void app_main(void)
{
    // 1. Map and check the beat image (zero-copy: beats are read straight from flash).
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "beats");
    if (!part) {
        ESP_LOGE(TAG, "no 'beats' partition: is partitions.csv in use? (idf.py fullclean, then build)");
        return;
    }
    const void *base;
    esp_partition_mmap_handle_t mh;
    ESP_ERROR_CHECK(esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &mh));
    char err[96];
    if (bi_open(base, part->size, &s_img, err, sizeof err) != 0) {
        ESP_LOGE(TAG, "beat image invalid: %s", err);
        ESP_LOGE(TAG, "run generator/export_node.py, then flash node_image/beats.bin (see README)");
        return;
    }
    printf("EVT,image,beats=%" PRIu32 ",presets=%u,bytes=%u,crc=0x%08" PRIX32 "\n", s_img.hdr->n_beats,
           s_img.hdr->n_presets, (unsigned)s_img.total_bytes, s_img.hdr->payload_crc32);
    for (unsigned i = 0; i < s_img.hdr->n_presets; i++) {
        printf("EVT,preset_table,%u,%s,first=%" PRIu32 ",count=%" PRIu32 "\n", i, s_img.presets[i].name,
               s_img.presets[i].first, s_img.presets[i].count);
    }
    if (s_preset >= s_img.hdr->n_presets) s_preset = 0;

    // 2. Radio.
    link_init(CONFIG_NODE_WIFI_SSID, CONFIG_NODE_WIFI_CHANNEL);
    if (link_parse_mac(CONFIG_NODE_HUB_MAC, s_peer) != 0) {
        ESP_LOGE(TAG, "bad NODE_HUB_MAC '%s'", CONFIG_NODE_HUB_MAC);
        return;
    }
    static const uint8_t bcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    s_broadcast = memcmp(s_peer, bcast, 6) == 0;
    if (link_encrypted() && s_broadcast) {
        printf("EVT,link_error,encryption needs the hub's real MAC: set NODE_HUB_MAC\n");
        return;
    }
    ESP_ERROR_CHECK(link_add_peer(s_peer));
    if (s_broadcast) {
        ESP_LOGW(TAG, "broadcasting: no MAC acks, so 'fail' can never be seen. Set NODE_HUB_MAC for loss stats.");
    }
    s_send_done = xSemaphoreCreateBinary();
    s_ack_q = xQueueCreate(32, sizeof(ack_item_t));
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_send));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));

    led_init();

    // 3. Tasks. tx_task gets the highest priority of the three so pacing stays tight.
    xTaskCreate(button_task, "button", 2048, NULL, 4, NULL);
    xTaskCreate(uart_task, "uart", 3072, NULL, 4, NULL);
    xTaskCreate(tx_task, "tx", 4096, NULL, 6, NULL);
}
