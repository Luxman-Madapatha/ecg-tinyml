// Mode D, option A: ESP32-C5 raw-stream node. Replays a continuous ECG record at 360 Hz: one record
// (generator/export_analog.py) or one of a library of records (generator/export_library.py) and sends the raw samples to the ESP32-S3 hub over ESP-NOW,
// 90 samples (250 ms) per frame. No filtering or detection here: the hub does all of it.
// Keeps the last 32 frames (8 s) so it can resend any the hub asks for (NACK).
//
// Serial lines (115200 baud):
//   TX,seq,first,n,marks,status,mac_us,event    one per frame (key v)   status: ok fail timeout err | -
//   RT,seq,status                               a resend after a NACK   event: sent drop burst held dup
//   NK,seq,count                                resend request received
//   STAT,t_s,frames,ok,fail,inj_drop,dup,held,nacks,resent,resend_miss,samples,loops,backlog_max,qfull
//   EVT,...
// Keys: h help, p pause, r restart record, s stats, v TX lines, l loss 0/1/5/10/20 %, b drop 1 s,
//       o drop 3 s, x reorder next pair, d duplicates 0/5/20 %, k resends on/off,
//       f e z c 10 s test faults, i list records, n / m next / previous record, 0-9 record by index.
// Button: next record (with a library), else drop 1 s.

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "analog_image.h"
#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "driver/uart.h"
#include "ecg_stream.h"
#include "esp_log.h"
#include "esp_now.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "espnow_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "stream_tx.h"
#if CONFIG_STREAM_LED
#include "led_strip.h"
#endif

static const char *TAG = "stream_node";

// A bool menuconfig option is left undefined when it is off, so turn it into 0 / 1 here.
#ifdef CONFIG_STREAM_LOG_TX
#define STREAM_LOG_TX 1
#else
#define STREAM_LOG_TX 0
#endif

#define RING 32  // frames kept for resends (8 s)

static ai_image_t s_img;
static const void *s_lib;       // the mapped 'ecgdata' partition
static size_t s_lib_size;
static int s_n_rec, s_rec_i;    // records in it, the one playing
static bool s_rec_ok[AI_LIB_MAX];
static volatile int s_req_rec = -1;  // record index to switch to at the next frame boundary
static st_state_t s_tx;
static uint8_t s_peer[6];
static TaskHandle_t s_sample_task;
static QueueHandle_t s_frame_q, s_nack_q, s_led_q;
static SemaphoreHandle_t s_send_done, s_ring_lock;
static volatile esp_now_send_status_t s_send_status;
static volatile int64_t s_send_cb_us;
static es_frame_t s_ring[RING];

static volatile uint32_t s_period_i;
static const uint16_t PERIOD_US[9] = {2778, 2778, 2778, 2778, 2777, 2778, 2778, 2778, 2777};  // 25 000 us / 9

// settings changed by keys / button
static volatile bool s_paused, s_req_restart, s_req_stats, s_log_tx = STREAM_LOG_TX, s_resend_on = true;
static volatile int s_loss_pct, s_dup_pct, s_burst_left, s_swap_req;
static volatile int s_fault_req = -1;  // test fault to start at the next frame (keys f e z c)
static volatile uint32_t s_samples, s_backlog_max, s_qfull;

static struct {
    uint32_t frames, ok, fail, inj_drop, dup, held, nacks, resent, resend_miss;
} s_st;

// ---------------------------------------------------------------- timer -> sample task

static bool on_alarm(gptimer_handle_t t, const gptimer_alarm_event_data_t *e, void *arg)
{
    gptimer_alarm_config_t next = {.alarm_count = e->alarm_value + PERIOD_US[s_period_i++ % 9]};
    gptimer_set_alarm_action(t, &next);
    BaseType_t hp = pdFALSE;
    vTaskNotifyGiveFromISR(s_sample_task, &hp);
    return hp == pdTRUE;
}

static void sample_task(void *arg)
{
    static es_frame_t f;  // frame being filled
    f.n = 0;
    for (;;) {
        uint32_t pending = ulTaskNotifyTake(pdFALSE, portMAX_DELAY);
        if (pending > s_backlog_max) s_backlog_max = pending;
        if (s_paused) continue;  // the stream index stops too: the hub sees no gap
        int rq = s_req_rec;
        if (f.n == 0 && rq >= 0) {  // switch record: a new patient from its first sample
            s_req_rec = -1;
            char err[96];
            ai_image_t img;
            if (ai_lib_open(s_lib, s_lib_size, rq, &img, false, err, sizeof err) == 0) {
                s_img = img;
                s_rec_i = rq;
                st_set_image(&s_tx, &s_img);
                printf("EVT,record,index=%d,record=%u,minutes=%.1f,marks=%" PRIu32 ",first=%" PRIu32 "\n", rq,
                       s_img.hdr->record, s_img.hdr->n_samples / 360.0 / 60.0, s_img.hdr->n_marks, s_tx.first);
            } else {
                printf("EVT,record_error,index=%d,%s\n", rq, err);
            }
        }
        if (f.n == 0 && s_req_restart) {
            s_req_restart = false;
            st_restart(&s_tx);
            printf("EVT,restart,first=%" PRIu32 "\n", s_tx.first);
        }
        int fr = s_fault_req;
        if (f.n == 0 && fr >= 0) {  // feature 4 bench test: 10 s of a signal fault
            s_fault_req = -1;
            st_fault(&s_tx, fr, 10.0f);
            printf("EVT,fault,%s,10s,first=%" PRIu32 "\n", st_fault_name(fr), s_tx.first);
        }
        uint16_t code;
        int label;
        bool done = st_add_sample(&s_tx, &f, &code, &label);
        s_samples++;
        if (label >= 0) xQueueSend(s_led_q, &label, 0);
        if (done) {
            if (xQueueSend(s_frame_q, &f, 0) != pdTRUE) s_qfull++;
            f.n = 0;
        }
    }
}

// ---------------------------------------------------------------- sending

static void on_send(LINK_SEND_CB_ARGS)
{
    s_send_cb_us = esp_timer_get_time();
    s_send_status = status;
    xSemaphoreGive(s_send_done);
}

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    if (len != sizeof(es_nack_t)) return;
    if (link_encrypted() && memcmp(info->src_addr, s_peer, 6)) return;  // only our hub
    es_nack_t nk;
    memcpy(&nk, data, sizeof nk);
    if (nk.magic != ES_MAGIC || nk.type != ES_TYPE_NACK || nk.count == 0) return;
    xQueueSend(s_nack_q, &nk, 0);
}

// Sends one frame and waits for the radio's result. Returns "ok", "fail", "timeout" or "err".
static const char *send_frame(const es_frame_t *f, int64_t *mac_us)
{
    xSemaphoreTake(s_send_done, 0);
    int64_t t0 = esp_timer_get_time();
    *mac_us = -1;
    if (esp_now_send(s_peer, (const uint8_t *)f, sizeof *f) != ESP_OK) return "err";
    if (xSemaphoreTake(s_send_done, pdMS_TO_TICKS(50)) != pdTRUE) return "timeout";
    *mac_us = s_send_cb_us - t0;
    if (s_send_status == ESP_NOW_SEND_SUCCESS) {
        s_st.ok++;
        return "ok";
    }
    s_st.fail++;
    return "fail";
}

static bool inject_loss(void) { return s_loss_pct && (esp_random() % 100) < (uint32_t)s_loss_pct; }

static void log_tx(const es_frame_t *f, const char *status, int64_t mac_us, const char *event)
{
    if (s_log_tx)
        printf("TX,%" PRIu32 ",%" PRIu32 ",%u,%u,%s,%" PRId64 ",%s\n", f->seq, f->first, f->n, f->n_marks, status, mac_us, event);
}

static void handle_nack(const es_nack_t *nk)
{
    s_st.nacks++;
    printf("NK,%" PRIu32 ",%u\n", nk->seq, nk->count);
    if (!s_resend_on) return;
    for (uint32_t s = nk->seq; s != nk->seq + nk->count; s++) {
        es_frame_t r;
        xSemaphoreTake(s_ring_lock, portMAX_DELAY);
        r = s_ring[s % RING];
        xSemaphoreGive(s_ring_lock);
        if (r.magic != ES_MAGIC || r.seq != s) {  // older than 8 s: gone
            s_st.resend_miss++;
            continue;
        }
        r.flags |= ES_F_RETX;
        s_st.resent++;
        int64_t mac_us;
        const char *st = inject_loss() ? "drop" : send_frame(&r, &mac_us);
        if (s_log_tx) printf("RT,%" PRIu32 ",%s\n", s, st);
    }
}

static void tx_task(void *arg)
{
    static es_frame_t f, held;
    bool have_held = false;
    int64_t t_stats = esp_timer_get_time();
    for (;;) {
        es_nack_t nk;
        while (xQueueReceive(s_nack_q, &nk, 0) == pdTRUE) handle_nack(&nk);
        if (xQueueReceive(s_frame_q, &f, pdMS_TO_TICKS(20)) == pdTRUE) {
            s_st.frames++;
            xSemaphoreTake(s_ring_lock, portMAX_DELAY);
            s_ring[f.seq % RING] = f;  // kept even when dropped below, so a resend can recover it
            xSemaphoreGive(s_ring_lock);
            int64_t mac_us = -1;
            if (s_burst_left > 0) {
                s_burst_left--;
                s_st.inj_drop++;
                log_tx(&f, "-", -1, "burst");
            } else if (inject_loss()) {
                s_st.inj_drop++;
                log_tx(&f, "-", -1, "drop");
            } else if (s_swap_req && !have_held) {
                s_swap_req = 0;
                held = f;
                have_held = true;
                s_st.held++;
                log_tx(&f, "-", -1, "held");
            } else {
                const char *st = send_frame(&f, &mac_us);
                bool dup = s_dup_pct && (esp_random() % 100) < (uint32_t)s_dup_pct;
                log_tx(&f, st, mac_us, dup ? "dup" : "sent");
                if (dup) {
                    s_st.dup++;
                    send_frame(&f, &mac_us);
                }
                if (have_held) {  // the held frame goes out after its successor: arrives out of order
                    have_held = false;
                    st = send_frame(&held, &mac_us);
                    log_tx(&held, st, mac_us, "late");
                }
            }
        }
        int64_t now = esp_timer_get_time();
        if (s_req_stats || now - t_stats >= 10000000) {
            s_req_stats = false;
            t_stats = now;
            printf("STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                   ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                   now / 1e6, s_st.frames, s_st.ok, s_st.fail, s_st.inj_drop, s_st.dup, s_st.held, s_st.nacks,
                   s_st.resent, s_st.resend_miss, s_samples, s_tx.loops, s_backlog_max, s_qfull);
        }
    }
}

// ---------------------------------------------------------------- LED, button, keys

static void led_task(void *arg)
{
#if CONFIG_STREAM_LED
    static const uint8_t RGB[5][3] = {{0, 40, 0}, {40, 20, 0}, {50, 0, 0}, {30, 0, 30}, {0, 0, 40}};  // N S V F Q
    led_strip_handle_t led = NULL;
    led_strip_config_t cfg = {.strip_gpio_num = CONFIG_STREAM_LED_PIN, .max_leds = 1};
    led_strip_rmt_config_t rmt = {.clk_src = RMT_CLK_SRC_DEFAULT, .resolution_hz = 10 * 1000 * 1000};
    if (led_strip_new_rmt_device(&cfg, &rmt, &led) != ESP_OK) {
        ESP_LOGW(TAG, "RGB LED on GPIO%d not available", CONFIG_STREAM_LED_PIN);
        led = NULL;
    }
    if (led) led_strip_clear(led);
#endif
    int label;
    for (;;) {
        if (xQueueReceive(s_led_q, &label, portMAX_DELAY) != pdTRUE) continue;
#if CONFIG_STREAM_LED
        if (!led) continue;
        const uint8_t *c = RGB[label % 5];
        led_strip_set_pixel(led, 0, c[0], c[1], c[2]);
        led_strip_refresh(led);
        vTaskDelay(pdMS_TO_TICKS(60));
        led_strip_clear(led);
#endif
    }
}

// Ask for record index i (wraps around; skips records that failed their check at boot).
static void request_record(int i)
{
    if (s_n_rec <= 1) {
        printf("EVT,record,only one record in flash (export a library: generator/export_library.py)\n");
        return;
    }
    for (int k = 0; k < s_n_rec; k++) {
        int j = ((i + k) % s_n_rec + s_n_rec) % s_n_rec;
        if (s_rec_ok[j]) {
            s_req_rec = j;
            return;
        }
    }
}

static void list_records(void)
{
    for (int i = 0; i < s_n_rec; i++)
        printf("EVT,library,index=%d,record=%u,%s%s\n", i, ai_lib_record(s_lib, s_lib_size, i),
               s_rec_ok[i] ? "ok" : "BAD", i == s_rec_i ? ",playing" : "");
}

static void button_task(void *arg)
{
    gpio_config_t io = {.pin_bit_mask = 1ULL << CONFIG_STREAM_BUTTON_GPIO, .mode = GPIO_MODE_INPUT,
                        .pull_up_en = GPIO_PULLUP_ENABLE};
    gpio_config(&io);
    int stable = 1, last = 1, same = 0;
    for (;;) {
        int lvl = gpio_get_level(CONFIG_STREAM_BUTTON_GPIO);
        same = (lvl == last) ? same + 1 : 0;
        last = lvl;
        if (same == 5 && lvl != stable) {
            stable = lvl;
            if (stable == 0) {
                if (s_n_rec > 1) {
                    request_record(s_rec_i + 1);
                } else {
                    s_burst_left = 4;
                    printf("EVT,inject,burst,frames=4\n");
                }
            }
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

static void help(void)
{
    printf("EVT,keys,h help|p pause|r restart record|s stats|v TX lines|l loss 0/1/5/10/20%%|b drop 1 s|"
           "o drop 3 s|x reorder next pair|d duplicates 0/5/20%%|k resends on/off|"
           "f flat line 10 s|e electrode off 10 s|z noise 10 s|c clipping 10 s|"
           "i list records|n next record|m previous record|0-9 record by index\n");
}

static void uart_task(void *arg)
{
    static const int LOSS[] = {0, 1, 5, 10, 20}, DUP[] = {0, 5, 20};
    int li = 0, di = 0;
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);
    uint8_t c;
    for (;;) {
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100)) != 1) continue;
        switch (c) {
        case 'h': help(); break;
        case 'p': s_paused = !s_paused; printf("EVT,%s\n", s_paused ? "paused" : "resumed"); break;
        case 'r': s_req_restart = true; break;
        case 's': s_req_stats = true; break;
        case 'v': s_log_tx = !s_log_tx; printf("EVT,tx_lines,%s\n", s_log_tx ? "on" : "off"); break;
        case 'l': li = (li + 1) % 5; s_loss_pct = LOSS[li]; printf("EVT,inject,loss,%d%%\n", s_loss_pct); break;
        case 'b': s_burst_left = 4; printf("EVT,inject,burst,frames=4\n"); break;
        case 'o': s_burst_left = 12; printf("EVT,inject,burst,frames=12\n"); break;
        case 'x': s_swap_req = 1; printf("EVT,inject,reorder\n"); break;
        case 'd': di = (di + 1) % 3; s_dup_pct = DUP[di]; printf("EVT,inject,dup,%d%%\n", s_dup_pct); break;
        case 'k': s_resend_on = !s_resend_on; printf("EVT,resend,%s\n", s_resend_on ? "on" : "off"); break;
        case 'f': s_fault_req = ST_FAULT_FLAT; break;
        case 'e': s_fault_req = ST_FAULT_LEADOFF; break;
        case 'z': s_fault_req = ST_FAULT_NOISE; break;
        case 'c': s_fault_req = ST_FAULT_CLIP; break;
        case 'i': list_records(); break;
        case 'n': request_record(s_rec_i + 1); break;
        case 'm': request_record(s_rec_i - 1); break;
        default:
            if (c >= '0' && c <= '9') {
                if (c - '0' < s_n_rec && s_rec_ok[c - '0']) request_record(c - '0');
                else printf("EVT,record,no record at index %c (key i lists them)\n", c);
            }
            break;
        }
    }
}

// ---------------------------------------------------------------- main

void app_main(void)
{
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x41, "ecgdata");
    if (!part) {
        ESP_LOGE(TAG, "no 'ecgdata' partition: idf.py fullclean, delete sdkconfig, then build and flash");
        return;
    }
    const void *base;
    esp_partition_mmap_handle_t mh;
    esp_err_t me = esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &mh);
    if (me != ESP_OK) {
        ESP_LOGE(TAG, "cannot map 'ecgdata' (%u kB): %s; make the partition smaller in partitions.csv",
                 (unsigned)(part->size / 1024), esp_err_to_name(me));
        return;
    }
    s_lib = base;
    s_lib_size = part->size;
    s_n_rec = ai_lib_count(base, part->size);
    if (s_n_rec == 0) {
        ESP_LOGE(TAG, "no record image in 'ecgdata'");
        ESP_LOGE(TAG, "run generator/export_library.py (or export_analog.py), then flash the .bin into 'ecgdata'");
        return;
    }
    // check every record once (CRC + decode), so switching later is instant
    char err[96];
    s_rec_i = -1;
    for (int i = 0; i < s_n_rec; i++) {
        ai_image_t img;
        s_rec_ok[i] = ai_lib_open(base, part->size, i, &img, true, err, sizeof err) == 0;
        if (!s_rec_ok[i]) ESP_LOGE(TAG, "record index %d: %s", i, err);
        if (s_rec_ok[i] && s_rec_i < 0) {
            s_rec_i = i;
            s_img = img;
        }
    }
    printf("EVT,library,records=%d,flash=%u kB\n", s_n_rec, (unsigned)(part->size / 1024));
    list_records();
    if (s_rec_i < 0) {
        ESP_LOGE(TAG, "no valid record: re-export and flash the image");
        return;
    }
    const ai_header_t *h = s_img.hdr;
    printf("EVT,image,record=%u,samples=%" PRIu32 ",minutes=%.1f,marks=%" PRIu32 ",codes_per_mv=%.0f\n", h->record,
           h->n_samples, h->n_samples / 360.0 / 60.0, h->n_marks, h->codes_per_mv);
    st_init(&s_tx, &s_img);

    link_init(CONFIG_STREAM_WIFI_SSID, CONFIG_STREAM_WIFI_CHANNEL);
    if (link_parse_mac(CONFIG_STREAM_HUB_MAC, s_peer) != 0) {
        ESP_LOGE(TAG, "bad STREAM_HUB_MAC '%s'", CONFIG_STREAM_HUB_MAC);
        return;
    }
    static const uint8_t bcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    if (link_encrypted() && !memcmp(s_peer, bcast, 6)) {
        printf("EVT,link_error,encryption needs the hub's real MAC: set STREAM_HUB_MAC\n");
        return;
    }
    ESP_ERROR_CHECK(link_add_peer(s_peer));
    if (!memcmp(s_peer, bcast, 6)) ESP_LOGW(TAG, "broadcasting: set STREAM_HUB_MAC for radio retries and send status");
    s_send_done = xSemaphoreCreateBinary();
    s_ring_lock = xSemaphoreCreateMutex();
    s_frame_q = xQueueCreate(8, sizeof(es_frame_t));
    s_nack_q = xQueueCreate(16, sizeof(es_nack_t));
    s_led_q = xQueueCreate(4, sizeof(int));
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_send));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));

    xTaskCreate(sample_task, "sample", 4096, NULL, 20, &s_sample_task);
    xTaskCreate(tx_task, "tx", 4096, NULL, 10, NULL);
    xTaskCreate(led_task, "led", 3072, NULL, 3, NULL);
    xTaskCreate(button_task, "button", 2048, NULL, 4, NULL);
    xTaskCreate(uart_task, "uart", 3072, NULL, 4, NULL);

    gptimer_handle_t timer;
    gptimer_config_t tc = {.clk_src = GPTIMER_CLK_SRC_DEFAULT, .direction = GPTIMER_COUNT_UP, .resolution_hz = 1000000};
    ESP_ERROR_CHECK(gptimer_new_timer(&tc, &timer));
    gptimer_event_callbacks_t cbs = {.on_alarm = on_alarm};
    ESP_ERROR_CHECK(gptimer_register_event_callbacks(timer, &cbs, NULL));
    ESP_ERROR_CHECK(gptimer_enable(timer));
    gptimer_alarm_config_t first = {.alarm_count = PERIOD_US[0]};
    ESP_ERROR_CHECK(gptimer_set_alarm_action(timer, &first));
    s_period_i = 1;
    ESP_ERROR_CHECK(gptimer_start(timer));
    printf("EVT,streaming,360 Hz,%d samples/frame,%u B/frame\n", ES_N, (unsigned)sizeof(es_frame_t));
    help();
}
