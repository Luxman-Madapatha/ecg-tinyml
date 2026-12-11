// Mode C sampler for the ESP32-S3: reads the AD8232 at 360 Hz, detects R-peaks (Pan-Tompkins) and cuts
// Kaggle-layout beats in the Mode A/B packet format. Logs the player's SYNC and R-MARK pulses on the same
// sample clock, so the PC can score detection exactly.
//
// Serial lines (115200 baud), n = sample index on the S3's 360 Hz clock:
//   S,n                   SYNC pulse (player started playback)
//   M,n                   R-MARK pulse (an annotated beat was played)
//   R,n,amp,searchback    detected R-peak
//   B,seq,n,n_valid,rr_ms,<374 hex chars = 187 int8 samples>   cut beat
//   A,n,adc               raw sample (only while raw streaming is on)
//   LO,n,lo_plus,lo_minus lead-off state change
//   STAT,t_s,samples,detections,beats,marks,backlog_max,dropped_events
// Keys: w raw stream on/off, b beat lines on/off, r reset the detector, s stats now.

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "beat_seg.h"
#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "driver/uart.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "pan_tompkins.h"
#include "sdkconfig.h"

static const char *TAG = "sampler";
static const uint16_t PERIOD_US[9] = {2778, 2778, 2778, 2778, 2777, 2778, 2778, 2778, 2777};  // 25 000 us / 9

typedef struct { char type; uint32_t n; int32_t a; int32_t b; float f; } evt_t;

static TaskHandle_t s_sample_task;
static QueueHandle_t s_evt_q, s_beat_q;
static adc_oneshot_unit_handle_t s_adc;
static adc_channel_t s_chan;
static volatile uint32_t s_period_i, s_n;
// A bool menuconfig option is left undefined when it is off, so turn each into 0 / 1 here.
#ifdef CONFIG_SAMPLER_RAW_AT_BOOT
#define SAMPLER_RAW_AT_BOOT 1
#else
#define SAMPLER_RAW_AT_BOOT 0
#endif
#ifdef CONFIG_SAMPLER_BEATS_AT_BOOT
#define SAMPLER_BEATS_AT_BOOT 1
#else
#define SAMPLER_BEATS_AT_BOOT 0
#endif
static volatile bool s_raw = SAMPLER_RAW_AT_BOOT, s_beats_on = SAMPLER_BEATS_AT_BOOT;
static volatile bool s_reset, s_req_stats;
static volatile uint32_t s_dets, s_beats, s_marks, s_backlog_max, s_dropped;

static pt_state_t s_pt;
static bs_state_t s_bs;

static bool on_alarm(gptimer_handle_t t, const gptimer_alarm_event_data_t *e, void *arg)
{
    BaseType_t hp = pdFALSE;
    gptimer_alarm_config_t next = {.alarm_count = e->alarm_value + PERIOD_US[s_period_i++ % 9]};
    gptimer_set_alarm_action(t, &next);
    vTaskNotifyGiveFromISR(s_sample_task, &hp);
    return hp == pdTRUE;
}

// SYNC and R-MARK edges: timestamp with the current sample index
static void IRAM_ATTR on_edge(void *arg)
{
    evt_t e = {.type = (char)(uintptr_t)arg, .n = s_n};
    BaseType_t hp = pdFALSE;
    if (xQueueSendFromISR(s_evt_q, &e, &hp) != pdTRUE) s_dropped++;
    if (hp) portYIELD_FROM_ISR();
}

static void post(const evt_t *e)
{
    if (xQueueSend(s_evt_q, e, 0) != pdTRUE) s_dropped++;
}

static void sample_task(void *arg)
{
    int lo_p = -1, lo_m = -1;
    pt_beat_t det;
    bs_beat_t beat;
    for (;;) {
        uint32_t pending = ulTaskNotifyTake(pdFALSE, portMAX_DELAY);
        if (pending > s_backlog_max) s_backlog_max = pending;
        if (s_reset) {
            s_reset = false;
            pt_init(&s_pt);
            bs_init(&s_bs);
        }
        int raw = 0;
        adc_oneshot_read(s_adc, s_chan, &raw);
        uint32_t n = s_n;
        // the detector counts its own samples from its last reset; convert to the global index
        uint32_t base = n - s_pt.n;
        bs_push(&s_bs, (float)raw);
        if (pt_process(&s_pt, (float)raw, &det)) {
            s_dets++;
            evt_t e = {.type = 'R', .n = det.r + base, .a = det.searchback, .f = det.amp};
            post(&e);
            bs_add_r(&s_bs, det.r);
        }
        while (bs_pop(&s_bs, &beat)) {
            s_beats++;
            beat.r += base;
            beat.pkt.hdr.beat = beat.r;
            if (s_beats_on && xQueueSend(s_beat_q, &beat, 0) != pdTRUE) s_dropped++;
        }
        if (s_raw) {
            evt_t e = {.type = 'A', .n = n, .a = raw};
            post(&e);
        }
        if (n % 36 == 0) {  // lead-off pins, 10 times a second
            int p = gpio_get_level(CONFIG_SAMPLER_LOP_GPIO), m = gpio_get_level(CONFIG_SAMPLER_LOM_GPIO);
            if (p != lo_p || m != lo_m) {
                lo_p = p;
                lo_m = m;
                evt_t e = {.type = 'L', .n = n, .a = p, .b = m};
                post(&e);
            }
        }
        s_n = n + 1;
    }
}

static void log_task(void *arg)
{
    evt_t e;
    bs_beat_t b;
    int64_t t_stats = esp_timer_get_time();
    char hex[2 * ECG_N_SAMPLES + 1];
    for (;;) {
        if (xQueueReceive(s_evt_q, &e, pdMS_TO_TICKS(20)) == pdTRUE) {
            switch (e.type) {
            case 'S': printf("S,%" PRIu32 "\n", e.n); break;
            case 'M': s_marks++; printf("M,%" PRIu32 "\n", e.n); break;
            case 'R': printf("R,%" PRIu32 ",%.1f,%" PRId32 "\n", e.n, e.f, e.a); break;
            case 'A': printf("A,%" PRIu32 ",%" PRId32 "\n", e.n, e.a); break;
            case 'L': printf("LO,%" PRIu32 ",%" PRId32 ",%" PRId32 "\n", e.n, e.a, e.b); break;
            }
        }
        while (xQueueReceive(s_beat_q, &b, 0) == pdTRUE) {
            for (int k = 0; k < ECG_N_SAMPLES; k++) sprintf(hex + 2 * k, "%02X", (uint8_t)b.pkt.s[k]);
            printf("B,%" PRIu32 ",%" PRIu32 ",%u,%u,%s\n", b.pkt.hdr.seq, b.r, b.n_valid, b.pkt.hdr.rr_ms, hex);
        }
        int64_t now = esp_timer_get_time();
        if (s_req_stats || now - t_stats >= 10000000) {
            s_req_stats = false;
            t_stats = now;
            printf("STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", now / 1e6, s_n,
                   s_dets, s_beats, s_marks, s_backlog_max, s_dropped);
        }
    }
}

static void uart_task(void *arg)
{
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);
    uint8_t c;
    for (;;) {
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100)) != 1) continue;
        if (c == 'w') {
            s_raw = !s_raw;
            printf("EVT,raw,%s\n", s_raw ? "on" : "off");
        } else if (c == 'b') {
            s_beats_on = !s_beats_on;
            printf("EVT,beats,%s\n", s_beats_on ? "on" : "off");
        } else if (c == 'r') {
            s_reset = true;
            printf("EVT,detector_reset\n");
        } else if (c == 's') {
            s_req_stats = true;
        }
    }
}

void app_main(void)
{
    s_evt_q = xQueueCreate(512, sizeof(evt_t));
    s_beat_q = xQueueCreate(8, sizeof(bs_beat_t));
    pt_init(&s_pt);
    bs_init(&s_bs);

    adc_unit_t unit;
    ESP_ERROR_CHECK(adc_oneshot_io_to_channel(CONFIG_SAMPLER_ADC_GPIO, &unit, &s_chan));
    if (unit != ADC_UNIT_1) {
        ESP_LOGE(TAG, "GPIO%d is not an ADC1 pin", CONFIG_SAMPLER_ADC_GPIO);
        return;
    }
    adc_oneshot_unit_init_cfg_t ui = {.unit_id = ADC_UNIT_1};
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&ui, &s_adc));
    adc_oneshot_chan_cfg_t cc = {.atten = ADC_ATTEN_DB_12, .bitwidth = ADC_BITWIDTH_12};
    ESP_ERROR_CHECK(adc_oneshot_config_channel(s_adc, s_chan, &cc));

    gpio_config_t in = {.pin_bit_mask = (1ULL << CONFIG_SAMPLER_LOP_GPIO) | (1ULL << CONFIG_SAMPLER_LOM_GPIO),
                        .mode = GPIO_MODE_INPUT};
    gpio_config(&in);
    gpio_config_t edges = {.pin_bit_mask = (1ULL << CONFIG_SAMPLER_SYNC_GPIO) | (1ULL << CONFIG_SAMPLER_RMARK_GPIO),
                           .mode = GPIO_MODE_INPUT, .pull_down_en = GPIO_PULLDOWN_ENABLE,
                           .intr_type = GPIO_INTR_POSEDGE};
    gpio_config(&edges);
    ESP_ERROR_CHECK(gpio_install_isr_service(0));
    gpio_isr_handler_add(CONFIG_SAMPLER_SYNC_GPIO, on_edge, (void *)(uintptr_t)'S');
    gpio_isr_handler_add(CONFIG_SAMPLER_RMARK_GPIO, on_edge, (void *)(uintptr_t)'M');

    printf("EVT,sampler,adc_gpio=%d,fs=360,sync=%d,rmark=%d,lo+=%d,lo-=%d\n", CONFIG_SAMPLER_ADC_GPIO,
           CONFIG_SAMPLER_SYNC_GPIO, CONFIG_SAMPLER_RMARK_GPIO, CONFIG_SAMPLER_LOP_GPIO, CONFIG_SAMPLER_LOM_GPIO);

    xTaskCreatePinnedToCore(sample_task, "sample", 6144, NULL, 20, &s_sample_task, 1);
    xTaskCreatePinnedToCore(log_task, "log", 4096, NULL, 4, NULL, 0);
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
    printf("EVT,sampling,360 Hz\n");
}
