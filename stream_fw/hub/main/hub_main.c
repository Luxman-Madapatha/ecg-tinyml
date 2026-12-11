// Mode D, option A: ESP32-S3 raw-stream hub. Receives raw 360 Hz ECG frames from the C5 over ESP-NOW,
// puts them back in order (asking the node to resend missing ones), then filters, finds R-peaks,
// cuts 187-sample beats and classifies them (TinyML model when built with -DWITH_TFLM=1).
//
// Tasks: Wi-Fi callback -> rx_task (core 0: order, NACK, gaps) -> proc_task (core 1: DSP + model)
//        -> log_task (core 0: serial lines). The receive and processing code is plain C in
//        components/ecg_stream, the same code the PC test (test/host_stream.c) runs.
//
// Serial lines (115200 baud), scored by tools/mode_d_check.py:
//   S,n,record  M,n,label  R,n,amp,sb  C,n,pred,conf,rr_ms,flag(? = below the confidence floor)  G,n,len,interp|reset  N,seq,count
//   X,n,len,pre_s,post_s,pre_local,post_local,hex (key x: the exact model inputs, for training/10_s3_check.py)
//   CLS,invokes,avg_us,max_us,arena_used (with STAT)   EVT,golden,pass=.../... (boot and key g)
//   H,n,bpm,state(-|A|B|T|V|S),rmssd/mean,share_big_dRR,V_60s,S_60s (every 10 s)   W,n,AF_START|AF_END|PAUSE|VRUN|VFREQ_START|SFREQ_START|...,value
//   B,seq,n,len,rr_ms,hex (key b)   A,n,code,filtered_uV (key w)   F,seq,first,status (key v)
//   STAT,t_s,frames,dup,late,retx,nacks,gaps_interp,gaps_reset,samples_lost,samples,dets,beats,classified,qdrop
//   RSSI,avg,min,node_mac   SEC,t_s,encrypt=on,rejected=N (encryption on)   EVT,...
//   BLESTAT,t_s,connected|advertising,subscribed=N,sent=N,failed=N,alerts=N  or  WEBSTAT,t_s,clients=N,sent=N,failed=N,alerts=N
// Feature 5 (menuconfig "Status output"): status once a second, every alert, every beat (ecg_stream/ble_proto.h packets)
// over a Wi-Fi hotspot + web page (web_out.c, default) or Bluetooth LE (ble_out.c, sdkconfig.ble)
// Keys: h help, s stats, r reset detector, b B lines, c C lines, x X lines, g golden self-test, w raw A lines, v F lines,
//       n resend requests on/off, j jitter depth 1/2/3/4/6, i interpolation 0/90/180/360 samples.

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "ble_out.h"
#include "web_out.h"
#include "ble_proto.h"
#include "classifier.h"
#include "driver/uart.h"
#include "ecg_stream.h"
#include "esp_log.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "espnow_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "rf_shadow.h"
#include "rhythm.h"
#include "stream_proc.h"
#include "stream_rx.h"
#if CONFIG_HUB_LED
#include "led_strip.h"
#endif

static const char *TAG = "stream_hub";

// A bool menuconfig option is left undefined when it is off, so turn each into 0 / 1 here.
#ifdef CONFIG_HUB_BEATS_AT_BOOT
#define HUB_BEATS_AT_BOOT 1
#else
#define HUB_BEATS_AT_BOOT 0
#endif
#ifdef CONFIG_HUB_NACK
#define HUB_NACK 1
#else
#define HUB_NACK 0
#endif
#ifdef CONFIG_HUB_OUT_BEATS
#define HUB_OUT_BEATS 1
#else
#define HUB_OUT_BEATS 0
#endif
#ifndef CONFIG_HUB_BLE_NAME
#define CONFIG_HUB_BLE_NAME "ECG-hub"
#endif

// feature 5: the same packets to whichever output is built (the other one is a no-op)
static void out_status(const uint8_t *p) { ble_out_status(p); web_out_status(p); }
static void out_alert(const uint8_t *p) { ble_out_alert(p); web_out_alert(p); }
static void out_beat(const uint8_t *p) { ble_out_beat(p); web_out_beat(p); }

typedef struct { uint8_t mac[6]; int8_t rssi; int16_t len; es_frame_t f; } rx_item_t;
typedef struct { char type; es_frame_t f; uint32_t a, b; int32_t c; uint16_t code; } proc_item_t;  // F frame, G gap, Y resync
typedef struct { char kind; sp_event_t e; uint32_t x, y; char st[6]; } log_item_t;                  // E event, N nack, F status

typedef struct { uint32_t n; float rr[CLS_N_RR]; bs_beat_t b; } x_item_t;                         // X line

static QueueHandle_t s_rx_q, s_proc_q, s_log_q, s_beat_q, s_led_q, s_x_q;
static sr_state_t s_rx;
static sp_state_t s_proc;
static uint8_t s_node[6];
static bool s_have_node;
static volatile uint32_t s_qdrop;
static volatile bool s_req_stats, s_req_reset, s_req_golden, s_beats_on = HUB_BEATS_AT_BOOT, s_cls_on = true, s_frames_on;
static volatile int32_t s_rssi_sum, s_rssi_n, s_rssi_min = 0;
static volatile uint32_t s_last_rx_ms, s_alerts;  // feature 5: stream alive?, alerts sent

static uint32_t now_ms(void) { return (uint32_t)(esp_timer_get_time() / 1000); }

static void log_post(const log_item_t *it)
{
    if (xQueueSend(s_log_q, it, 0) != pdTRUE) s_qdrop++;
}

// ---------------------------------------------------------------- radio -> rx_task

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (len != sizeof(es_frame_t)) return;
    static rx_item_t it;  // Wi-Fi task only: one at a time
    memcpy(it.mac, info->src_addr, 6);
    it.rssi = info->rx_ctrl->rssi;
    it.len = len;
    memcpy(&it.f, data, sizeof it.f);
    if (xQueueSend(s_rx_q, &it, 0) != pdTRUE) s_qdrop++;  // never block the Wi-Fi task
}

static void proc_post(const proc_item_t *p)
{
    if (xQueueSend(s_proc_q, p, pdMS_TO_TICKS(20)) != pdTRUE) s_qdrop++;
}

static void rx_on_frame(void *ctx, const es_frame_t *f)
{
    static proc_item_t p;
    p.type = 'F';
    p.f = *f;
    proc_post(&p);
}

static void rx_on_gap(void *ctx, uint32_t first, uint32_t n, int action, uint16_t next)
{
    static proc_item_t p;
    p.type = 'G';
    p.a = first;
    p.b = n;
    p.c = action;
    p.code = next;
    proc_post(&p);
}

static void rx_on_resync(void *ctx, uint32_t seq, uint32_t first)
{
    static proc_item_t p;
    p.type = 'Y';
    p.a = seq;
    p.b = first;
    proc_post(&p);
}

static void rx_on_nack(void *ctx, uint32_t seq, uint8_t count)
{
    if (!s_have_node) return;
    es_nack_t nk = {.magic = ES_MAGIC, .ver = ES_VERSION, .type = ES_TYPE_NACK, .seq = seq, .count = count};
    esp_now_send(s_node, (const uint8_t *)&nk, sizeof nk);
    log_item_t it = {.kind = 'N', .x = seq, .y = count};
    log_post(&it);
}

static void rx_on_status(void *ctx, const es_frame_t *f, const char *status)
{
    if (!s_frames_on) return;
    log_item_t it = {.kind = 'F', .x = f->seq, .y = f->first};
    strncpy(it.st, status, sizeof it.st - 1);
    log_post(&it);
}

static void rx_task(void *arg)
{
    static rx_item_t it;
    for (;;) {
        if (xQueueReceive(s_rx_q, &it, pdMS_TO_TICKS(10)) == pdTRUE) {
            if (!link_peer_allowed(it.mac)) {  // encryption on: only the configured node
                sr_tick(&s_rx, now_ms());
                continue;
            }
            if (es_frame_valid(&it.f, it.len)) {
                if (!s_have_node || memcmp(s_node, it.mac, 6)) {
                    memcpy(s_node, it.mac, 6);
                    link_add_peer(s_node);  // resend requests go back to whoever sends the stream
                    s_have_node = true;
                    printf("EVT,node,%02X:%02X:%02X:%02X:%02X:%02X\n", it.mac[0], it.mac[1], it.mac[2], it.mac[3],
                           it.mac[4], it.mac[5]);
                }
                s_rssi_sum += it.rssi;
                s_rssi_n++;
                if (it.rssi < s_rssi_min) s_rssi_min = it.rssi;
                s_last_rx_ms = now_ms();
                sr_push(&s_rx, &it.f, now_ms());
            } else {
                s_rx.st.bad++;
            }
        }
        sr_tick(&s_rx, now_ms());
    }
}

// ---------------------------------------------------------------- processing (core 1)

static void on_event(void *ctx, const sp_event_t *e)
{
    if (e->type == 'X') {
        x_item_t x = {.n = e->n, .b = *e->beat};
        memcpy(x.rr, e->rr, sizeof x.rr);
        if (xQueueSend(s_x_q, &x, 0) != pdTRUE) s_qdrop++;
        return;
    }
    if (e->type == 'Q' || e->type == 'T') {  // signal-quality values (key q): the block is valid only now
        static char qline[160];
        sp_format(qline, sizeof qline, e);
        puts(qline);
        return;
    }
    if (e->type == 'W') {  // feature 5: every alert also goes out at once (BLE or hotspot)
        uint8_t pk[BP_ALERT_LEN];
        bool sqe = e->a == RH_EV_SQ_START || e->a == RH_EV_SQ_END;
        bp_pack_alert(pk, e->a, e->g, sqe ? (uint8_t)e->g : (s_proc.sq.bad ? s_proc.sq.reason : 0), s_proc.rh.state, e->n);
        s_alerts++;
        out_alert(pk);
    }
    if (e->type == 'C' && HUB_OUT_BEATS) {
        uint8_t pk[BP_BEAT_LEN];
        bp_pack_beat_rf(pk, e->pred, e->b, e->f, e->n, e->a, s_proc.rf_last);
        out_beat(pk);
    }
    if (e->type == 'C') {
        int colour = e->pred >= 0 && !e->b ? e->pred : 5;  // white: no classifier, or an unsure abnormal call
        if (e->b != 2) xQueueSend(s_led_q, &colour, 0);   // no flash for a beat in bad signal
        if (s_beats_on && e->beat && xQueueSend(s_beat_q, e->beat, 0) != pdTRUE) s_qdrop++;
        if (!s_cls_on) return;
    }
    log_item_t it = {.kind = 'E', .e = *e};
    it.e.beat = NULL;
    it.e.rr = NULL;
    log_post(&it);
}

static void proc_task(void *arg)
{
    static proc_item_t p;
    for (;;) {
        if (xQueueReceive(s_proc_q, &p, portMAX_DELAY) != pdTRUE) continue;
        if (s_req_reset) {
            s_req_reset = false;
            sp_reset_detector(&s_proc);
        }
        if (s_req_golden) {  // the interpreter belongs to this task: run the self-test here, between beats
            s_req_golden = false;
            const classifier_t *c = classifier_get();
            if (c && c->selftest) c->selftest();
            else printf("EVT,golden,no classifier\n");
        }
        switch (p.type) {
        case 'F': sp_frame(&s_proc, &p.f); break;
        case 'G': sp_gap(&s_proc, p.a, p.b, p.c, p.code); break;
        case 'Y':
            printf("EVT,resync,seq=%" PRIu32 ",first=%" PRIu32 "\n", p.a, p.b);
            sp_resync(&s_proc, p.b);
            break;
        }
    }
}

// ---------------------------------------------------------------- output

static void log_task(void *arg)
{
    static log_item_t it;
    static bs_beat_t b;
    static x_item_t x;
    static char line[512];
    int64_t t_stats = esp_timer_get_time(), t_ble = t_stats;
    for (;;) {
        if (esp_timer_get_time() - t_ble >= 1000000) {  // feature 5: status once a second
            t_ble += 1000000;
            bp_status_t st = {.alerts = s_alerts};
            sp_status(&s_proc, &st);  // read from the other core: single words, a status may mix two beats
            if (now_ms() - s_last_rx_ms < 2000 && s_have_node) st.flags |= BP_F_LIVE;
            if (classifier_get()) st.flags |= BP_F_MODEL;
            uint8_t pk[BP_STATUS_LEN];
            bp_pack_status(pk, &st);
            out_status(pk);
            bp_models_t md = {0};
            sp_models(&s_proc, &md);  // the three models (hotspot page; the Bluetooth build has no channel for it)
            uint8_t mk[BP_MODELS_LEN];
            bp_pack_models(mk, &md);
            web_out_models(mk);
        }
        if (xQueueReceive(s_log_q, &it, pdMS_TO_TICKS(20)) == pdTRUE) {
            if (it.kind == 'E') {
                sp_format(line, sizeof line, &it.e);
                puts(line);
            } else if (it.kind == 'N') {
                printf("N,%" PRIu32 ",%" PRIu32 "\n", it.x, it.y);
            } else if (it.kind == 'F') {
                printf("F,%" PRIu32 ",%" PRIu32 ",%s\n", it.x, it.y, it.st);
            }
        }
        while (xQueueReceive(s_x_q, &x, 0) == pdTRUE) {
            sp_format_x(line, sizeof line, x.n, &x.b, x.rr);
            puts(line);
        }
        while (xQueueReceive(s_beat_q, &b, 0) == pdTRUE) {
            sp_format_beat_hex(line, sizeof line, &b);
            puts(line);
        }
        int64_t now = esp_timer_get_time();
        if (s_req_stats || now - t_stats >= 10000000) {
            s_req_stats = false;
            t_stats = now;
            sp_format_stat(line, sizeof line, now / 1e6, &s_rx.st, &s_proc, s_qdrop);
            puts(line);
            const classifier_t *c = classifier_get();
            if (c && c->report && c->report(line, sizeof line) > 0) puts(line);
            if (s_rssi_n) {
                printf("RSSI,%.1f,%" PRId32 ",%02X:%02X:%02X:%02X:%02X:%02X\n", (double)s_rssi_sum / s_rssi_n, s_rssi_min,
                       s_node[0], s_node[1], s_node[2], s_node[3], s_node[4], s_node[5]);
                s_rssi_sum = s_rssi_n = 0;
                s_rssi_min = 0;
            }
            if (s_proc.rf_on && rf_available() && s_proc.rf_n)
                printf("SHADOW,%.1f,beats=%" PRIu32 ",agree=%.1f%%,cnn_alarms=%" PRIu32 ",alarms_confirmed=%.1f%%\n", now / 1e6,
                       s_proc.rf_n, 100.0 * s_proc.rf_agree / s_proc.rf_n, s_proc.rf_alarm,
                       s_proc.rf_alarm ? 100.0 * s_proc.rf_alarm_agree / s_proc.rf_alarm : 0.0);
            if (link_encrypted()) printf("SEC,%.1f,encrypt=on,rejected=%" PRIu32 "\n", now / 1e6, link_rejected());
            uint32_t os, of;
            int on;
#if CONFIG_HUB_OUT_BLE
            ble_out_counts(&os, &of, &on);
            printf("BLESTAT,%.1f,%s,subscribed=%d,sent=%" PRIu32 ",failed=%" PRIu32 ",alerts=%" PRIu32 "\n", now / 1e6,
                   ble_out_connected() ? "connected" : "advertising", on, os, of, s_alerts);
#elif CONFIG_HUB_OUT_WIFI_AP
            web_out_counts(&os, &of, &on);
            printf("WEBSTAT,%.1f,clients=%d,sent=%" PRIu32 ",failed=%" PRIu32 ",alerts=%" PRIu32 "\n", now / 1e6, on, os, of,
                   s_alerts);
#else
            (void)os, (void)of, (void)on;
#endif
        }
    }
}

static void led_task(void *arg)
{
#if CONFIG_HUB_LED
    static const uint8_t RGB[6][3] = {{0, 40, 0}, {40, 20, 0}, {50, 0, 0}, {30, 0, 30}, {0, 0, 40}, {20, 20, 20}};
    led_strip_handle_t led = NULL;
    led_strip_config_t cfg = {.strip_gpio_num = CONFIG_HUB_LED_PIN, .max_leds = 1};
    led_strip_rmt_config_t rmt = {.clk_src = RMT_CLK_SRC_DEFAULT, .resolution_hz = 10 * 1000 * 1000};
    if (led_strip_new_rmt_device(&cfg, &rmt, &led) != ESP_OK) led = NULL;
    if (led) led_strip_clear(led);
#endif
    int c;
    for (;;) {
        if (xQueueReceive(s_led_q, &c, portMAX_DELAY) != pdTRUE) continue;
#if CONFIG_HUB_LED
        if (!led) continue;
        led_strip_set_pixel(led, 0, RGB[c % 6][0], RGB[c % 6][1], RGB[c % 6][2]);
        led_strip_refresh(led);
        vTaskDelay(pdMS_TO_TICKS(60));
        led_strip_clear(led);
#endif
    }
}

static void help(void)
{
    printf("EVT,keys,h help|s stats|r reset detector|b B lines|c C lines|x X lines|g golden self-test|u confidence floor|"
           "w raw A lines|v F lines|q Q/T signal-quality lines|o signal quality on/off|"
           "n resend requests|j jitter depth|i interpolation limit|k shadow model on/off|y irregular rhythm: rule / learned\n");
}

static void print_config(void)
{
    printf("EVT,config,depth=%d,interp_max=%" PRIu32 ",nack=%s,min_wait_ms=%" PRIu32 ",timeout_ms=%" PRIu32
           ",conf_floor=%.2f,sq=%s,sq_hf=%.3f,sq_pp=%.2f,sq_corr=%.2f,sq_beats=%d\n",
           s_rx.cfg.depth, s_rx.cfg.interp_max, s_rx.cfg.nack_on ? "on" : "off", s_rx.cfg.min_wait_ms,
           s_rx.cfg.timeout_ms, (double)s_proc.conf_floor, s_proc.sq_on ? "on" : "off", (double)s_proc.sq.cfg.hf_ratio,
           (double)s_proc.sq.cfg.pp_ratio, (double)s_proc.sq.cfg.corr_min, s_proc.sq.cfg.bad_beats);
    printf("EVT,models,cnn=%s,shadow=%s(%s%d trees),af=%s(%s),af_enter=%d,af_exit=%d\n",
           classifier_get() ? classifier_get()->name : "none", s_proc.rf_on && rf_available() ? "on" : "off",
           rf_available() ? "random forest, " : "none, ", rf_trees(), s_proc.rh.cfg.af_ml ? "learned" : "rule",
           rh_ml_available() ? "learned model built in" : "no learned model", s_proc.rh.cfg.af_enter, s_proc.rh.cfg.af_exit);
}

static void uart_task(void *arg)
{
    static const int DEPTH[] = {1, 2, 3, 4, 6};
    static const uint32_t INTERP[] = {0, 90, 180, 360};
    int dj = 2, ii = 1;
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);
    uint8_t c;
    for (;;) {
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100)) != 1) continue;
        switch (c) {
        case 'h': help(); print_config(); break;
        case 's': s_req_stats = true; break;
        case 'r': s_req_reset = true; printf("EVT,detector_reset\n"); break;
        case 'b': s_beats_on = !s_beats_on; printf("EVT,beat_lines,%s\n", s_beats_on ? "on" : "off"); break;
        case 'c': s_cls_on = !s_cls_on; printf("EVT,class_lines,%s\n", s_cls_on ? "on" : "off"); break;
        case 'x': s_proc.x_on = !s_proc.x_on; printf("EVT,x_lines,%s\n", s_proc.x_on ? "on" : "off"); break;
        case 'g': s_req_golden = true; break;
        case 'u': {  // confidence floor: off -> 0.5 -> 0.6 -> 0.7 -> 0.8 -> 0.9 -> off
            static const float F[] = {0.0f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f};
            int k = 0;
            while (k < 6 && F[k] < s_proc.conf_floor - 1e-3f) k++;
            s_proc.conf_floor = F[(k + 1) % 6];
            printf("EVT,conf_floor,%.2f\n", (double)s_proc.conf_floor);
            break;
        }
        case 'q': s_proc.q_on = !s_proc.q_on; printf("EVT,q_lines,%s\n", s_proc.q_on ? "on" : "off"); break;
        case 'o': s_proc.sq_on = !s_proc.sq_on; print_config(); break;
        case 'k': s_proc.rf_on = !s_proc.rf_on; print_config(); break;
        case 'y':
            if (!rh_ml_available()) printf("EVT,af_ml,no learned model built in (training/18_rhythm_ml.py)\n");
            rh_set_ml(&s_proc.rh.cfg, !s_proc.rh.cfg.af_ml);
            print_config();
            break;
        case 'w': s_proc.raw_on = !s_proc.raw_on; printf("EVT,raw_lines,%s\n", s_proc.raw_on ? "on" : "off"); break;
        case 'v': s_frames_on = !s_frames_on; printf("EVT,frame_lines,%s\n", s_frames_on ? "on" : "off"); break;
        case 'n': s_rx.cfg.nack_on = !s_rx.cfg.nack_on; print_config(); break;
        case 'j': dj = (dj + 1) % 5; s_rx.cfg.depth = DEPTH[dj]; print_config(); break;
        case 'i': ii = (ii + 1) % 4; s_rx.cfg.interp_max = INTERP[ii]; print_config(); break;
        default: break;
        }
    }
}

// ---------------------------------------------------------------- main

void app_main(void)
{
    s_rx_q = xQueueCreate(16, sizeof(rx_item_t));
    s_proc_q = xQueueCreate(24, sizeof(proc_item_t));
    s_log_q = xQueueCreate(256, sizeof(log_item_t));
    s_beat_q = xQueueCreate(8, sizeof(bs_beat_t));
    s_led_q = xQueueCreate(4, sizeof(int));
    s_x_q = xQueueCreate(8, sizeof(x_item_t));

    sr_config_t cfg;
    sr_default_config(&cfg);
    cfg.depth = CONFIG_HUB_DEPTH;
    cfg.interp_max = CONFIG_HUB_INTERP_MAX;
    cfg.nack_on = HUB_NACK;
    sr_callbacks_t cb = {.on_frame = rx_on_frame, .on_gap = rx_on_gap, .on_nack = rx_on_nack,
                         .on_resync = rx_on_resync, .on_frame_status = rx_on_status};
    sr_init(&s_rx, &cfg, &cb);
    sp_init(&s_proc, on_event, NULL);

    const classifier_t *cl = NULL;
    if (classifier_start() == 0) cl = classifier_get();
    printf("EVT,classifier,%s\n", cl ? cl->name : "none (beats are detected and cut, not classified)");
    if (cl && cl->selftest) cl->selftest();  // EVT,golden,pass=50/50,... before any beat arrives

#if CONFIG_HUB_OUT_WIFI_AP
    // feature 5, hotspot: the hub is also an access point on the ESP-NOW channel (no router: HUB_WIFI_SSID unused)
    link_init_ap(CONFIG_HUB_WIFI_CHANNEL, CONFIG_HUB_AP_SSID, CONFIG_HUB_AP_PASS, CONFIG_HUB_AP_MAX_CLIENTS);
    web_out_start();
#else
    link_init(CONFIG_HUB_WIFI_SSID, CONFIG_HUB_WIFI_CHANNEL);
    ble_out_start(CONFIG_HUB_BLE_NAME);  // feature 5, Bluetooth (after Wi-Fi: the two share the radio)
#endif
    if (link_add_configured_peer() != ESP_OK) return;  // encryption on: the node must be known in advance
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));

    xTaskCreatePinnedToCore(rx_task, "rx", 4096, NULL, 8, NULL, 0);
    xTaskCreatePinnedToCore(proc_task, "proc", 8192, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(log_task, "log", 4096, NULL, 4, NULL, 0);
    xTaskCreate(led_task, "led", 3072, NULL, 3, NULL);
    xTaskCreate(uart_task, "uart", 3072, NULL, 4, NULL);
    print_config();
    printf("EVT,hub_ready (copy the mac above into the node's STREAM_HUB_MAC)\n");
    help();
    (void)TAG;
}
