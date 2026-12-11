// Mode C analog player for the ESP32-C5: replays a continuous ECG record at 360 Hz.
// Output: LEDC PWM (12-bit, 19.5 kHz) into the RC low-pass, or an MCP4725 I2C DAC.
// Timing lines to the S3 sampler: SYNC (10 ms at each playback start), R-MARK (one sample at each
// annotated beat). Serial lines (115200): EVT,..., STAT,t_s,sample,loops,beats,backlog_max
// Keys: p pause/resume (output held at 0 mV), r restart from the beginning, s stats now.

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "analog_image.h"
#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "driver/uart.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#if CONFIG_PLAYER_OUT_PWM
#include "driver/ledc.h"
#else
#include "driver/i2c_master.h"
#endif

static const char *TAG = "player";
static ai_image_t s_img;
static TaskHandle_t s_play_task;
static volatile uint32_t s_period_i;
// 9 samples at 360 Hz = exactly 25 000 us; a 1 MHz timer cannot hit 2777.78 us, so alternate.
static const uint16_t PERIOD_US[9] = {2778, 2778, 2778, 2778, 2777, 2778, 2778, 2778, 2777};

static volatile bool s_paused, s_restart, s_req_stats;
static volatile uint32_t s_i, s_loops, s_beats, s_backlog_max;

#if CONFIG_PLAYER_OUT_MCP4725
static i2c_master_dev_handle_t s_dac;
#endif

static void dac_init(void)
{
#if CONFIG_PLAYER_OUT_PWM
    ledc_timer_config_t t = {.speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = LEDC_TIMER_12_BIT,
                             .timer_num = LEDC_TIMER_0, .freq_hz = 19531, .clk_cfg = LEDC_AUTO_CLK};
    ESP_ERROR_CHECK(ledc_timer_config(&t));
    ledc_channel_config_t c = {.gpio_num = CONFIG_PLAYER_PWM_GPIO, .speed_mode = LEDC_LOW_SPEED_MODE,
                               .channel = LEDC_CHANNEL_0, .timer_sel = LEDC_TIMER_0, .duty = 2048, .hpoint = 0};
    ESP_ERROR_CHECK(ledc_channel_config(&c));
    printf("EVT,output,pwm,gpio=%d,freq=19531,bits=12\n", CONFIG_PLAYER_PWM_GPIO);
#else
    i2c_master_bus_config_t b = {.i2c_port = -1, .sda_io_num = CONFIG_PLAYER_I2C_SDA, .scl_io_num = CONFIG_PLAYER_I2C_SCL,
                                 .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
                                 .flags.enable_internal_pullup = true};
    i2c_master_bus_handle_t bus;
    ESP_ERROR_CHECK(i2c_new_master_bus(&b, &bus));
    i2c_device_config_t d = {.dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = CONFIG_PLAYER_MCP4725_ADDR,
                             .scl_speed_hz = 400000};
    ESP_ERROR_CHECK(i2c_master_bus_add_device(bus, &d, &s_dac));
    printf("EVT,output,mcp4725,addr=0x%02X,sda=%d,scl=%d\n", CONFIG_PLAYER_MCP4725_ADDR, CONFIG_PLAYER_I2C_SDA,
           CONFIG_PLAYER_I2C_SCL);
#endif
}

static inline void dac_write(uint16_t code)
{
#if CONFIG_PLAYER_OUT_PWM
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, code);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
#else
    uint8_t buf[2] = {(uint8_t)((code >> 8) & 0x0F), (uint8_t)(code & 0xFF)};  // fast-write command
    i2c_master_transmit(s_dac, buf, 2, 5);
#endif
}

static bool on_alarm(gptimer_handle_t t, const gptimer_alarm_event_data_t *e, void *arg)
{
    BaseType_t hp = pdFALSE;
    gptimer_alarm_config_t next = {.alarm_count = e->alarm_value + PERIOD_US[s_period_i++ % 9]};
    gptimer_set_alarm_action(t, &next);
    vTaskNotifyGiveFromISR(s_play_task, &hp);
    return hp == pdTRUE;
}

static void play_task(void *arg)
{
    const ai_header_t *h = s_img.hdr;
    uint32_t i = 0, mk = 0, sync_hold = 0;
    bool rmark_on = false;
    for (;;) {
        uint32_t pending = ulTaskNotifyTake(pdFALSE, portMAX_DELAY);  // one sample per notification
        if (pending > s_backlog_max) s_backlog_max = pending;
        if (s_restart) {
            s_restart = false;
            i = 0;
        }
        if (rmark_on) {
            gpio_set_level(CONFIG_PLAYER_RMARK_GPIO, 0);
            rmark_on = false;
        }
        if (sync_hold && --sync_hold == 0) gpio_set_level(CONFIG_PLAYER_SYNC_GPIO, 0);
        if (s_paused) {
            dac_write(h->zero_code);
            continue;
        }
        if (i == 0) {
            mk = 0;
            gpio_set_level(CONFIG_PLAYER_SYNC_GPIO, 1);
            sync_hold = 4;  // ~11 ms
        }
        dac_write(s_img.samples[i]);
        if (mk < h->n_marks && s_img.marks[mk].sample == i) {
            gpio_set_level(CONFIG_PLAYER_RMARK_GPIO, 1);
            rmark_on = true;
            mk++;
            s_beats++;
        }
        if (++i >= h->n_samples) {
            i = 0;
            s_loops++;
        }
        s_i = i;
    }
}

static void stats_task(void *arg)
{
    int64_t t_last = 0;
    uint32_t loops_seen = 0;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(100));
        int64_t now = esp_timer_get_time();
        if (s_loops != loops_seen) {
            loops_seen = s_loops;
            printf("EVT,loop,%" PRIu32 "\n", loops_seen);
        }
        if (s_req_stats || now - t_last >= 10000000) {
            s_req_stats = false;
            t_last = now;
            printf("STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", now / 1e6, s_i, s_loops, s_beats,
                   s_backlog_max);
        }
    }
}

static void uart_task(void *arg)
{
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);
    uint8_t c;
    for (;;) {
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100)) != 1) continue;
        if (c == 'p') {
            s_paused = !s_paused;
            printf("EVT,%s\n", s_paused ? "paused" : "resumed");
        } else if (c == 'r') {
            s_restart = true;
            printf("EVT,restart\n");
        } else if (c == 's') {
            s_req_stats = true;
        }
    }
}

void app_main(void)
{
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x41, "ecgdata");
    if (!part) {
        ESP_LOGE(TAG, "no 'ecgdata' partition: idf.py fullclean, then build and flash");
        return;
    }
    const void *base;
    esp_partition_mmap_handle_t mh;
    ESP_ERROR_CHECK(esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &mh));
    char err[96];
    if (ai_open(base, part->size, &s_img, err, sizeof err) != 0) {
        ESP_LOGE(TAG, "record image invalid: %s", err);
        ESP_LOGE(TAG, "run generator/export_analog.py, then flash analog_image/ecg_record.bin (see guide)");
        return;
    }
    if (!s_img.samples) {  // the DAC player reads raw samples by index: export without packing
        ESP_LOGE(TAG, "packed image: the Mode C player needs generator/export_analog.py output (version 1)");
        return;
    }
    const ai_header_t *h = s_img.hdr;
    printf("EVT,image,record=%u,samples=%" PRIu32 ",minutes=%.1f,marks=%" PRIu32 ",codes_per_mv=%.0f\n", h->record,
           h->n_samples, h->n_samples / 360.0 / 60.0, h->n_marks, h->codes_per_mv);

    gpio_config_t io = {.pin_bit_mask = (1ULL << CONFIG_PLAYER_SYNC_GPIO) | (1ULL << CONFIG_PLAYER_RMARK_GPIO),
                        .mode = GPIO_MODE_OUTPUT};
    gpio_config(&io);
    gpio_set_level(CONFIG_PLAYER_SYNC_GPIO, 0);
    gpio_set_level(CONFIG_PLAYER_RMARK_GPIO, 0);
    dac_init();
    dac_write(h->zero_code);

    xTaskCreate(play_task, "play", 4096, NULL, 20, &s_play_task);
    xTaskCreate(stats_task, "stats", 3072, NULL, 3, NULL);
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
    printf("EVT,playing,360 Hz\n");
}
