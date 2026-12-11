#include "ble_out.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sdkconfig.h"

#if CONFIG_HUB_OUT_BLE
#include "ble_proto.h"
#include "esp_log.h"
#include "host/ble_hs.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"

static const char *TAG = "ble_out";

// the UUIDs of ble_proto.h, bytes in reverse (NimBLE stores 128-bit UUIDs little-endian)
#define ECG_UUID(x) BLE_UUID128_INIT(0x01, 0xf0, 0xb0, 0x11, 0x6a, 0xec, 0x1d, 0x9b, 0x8e, 0x4c, 0x2c, 0x7a, x, 0x00, 0x4b, 0x6e)
static const ble_uuid128_t SVC = ECG_UUID(0x01), STATUS = ECG_UUID(0x02), ALERT = ECG_UUID(0x03), BEAT = ECG_UUID(0x04);

enum { CH_STATUS, CH_ALERT, CH_BEAT, CH_N };
static uint16_t s_handle[CH_N];
static uint8_t s_value[CH_N][BP_STATUS_LEN];
static const uint8_t s_len[CH_N] = {BP_STATUS_LEN, BP_ALERT_LEN, BP_BEAT_LEN};
static volatile bool s_sub[CH_N];
static volatile uint16_t s_conn = BLE_HS_CONN_HANDLE_NONE;
static volatile uint32_t s_sent, s_failed;
static uint8_t s_addr_type;
static char s_name[32];

static int access_cb(uint16_t conn, uint16_t attr, struct ble_gatt_access_ctxt *ctxt, void *arg)
{
    int ch = (int)(intptr_t)arg;
    if (ctxt->op != BLE_GATT_ACCESS_OP_READ_CHR) return BLE_ATT_ERR_UNLIKELY;
    return os_mbuf_append(ctxt->om, s_value[ch], s_len[ch]) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
}

static const struct ble_gatt_svc_def SVCS[] = {
    {.type = BLE_GATT_SVC_TYPE_PRIMARY,
     .uuid = &SVC.u,
     .characteristics =
         (struct ble_gatt_chr_def[]){
             {.uuid = &STATUS.u, .access_cb = access_cb, .arg = (void *)(intptr_t)CH_STATUS,
              .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY, .val_handle = &s_handle[CH_STATUS]},
             {.uuid = &ALERT.u, .access_cb = access_cb, .arg = (void *)(intptr_t)CH_ALERT,
              .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY, .val_handle = &s_handle[CH_ALERT]},
             {.uuid = &BEAT.u, .access_cb = access_cb, .arg = (void *)(intptr_t)CH_BEAT,
              .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY, .val_handle = &s_handle[CH_BEAT]},
             {0},
         }},
    {0},
};

static int gap_cb(struct ble_gap_event *ev, void *arg);

static void advertise(void)
{
    struct ble_hs_adv_fields f = {0};
    f.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    f.uuids128 = &SVC;
    f.num_uuids128 = 1;
    f.uuids128_is_complete = 1;
    int rc = ble_gap_adv_set_fields(&f);
    struct ble_hs_adv_fields r = {0};
    r.name = (uint8_t *)s_name;
    r.name_len = strlen(s_name);
    r.name_is_complete = 1;
    if (!rc) rc = ble_gap_adv_rsp_set_fields(&r);
    struct ble_gap_adv_params p = {0};
    p.conn_mode = BLE_GAP_CONN_MODE_UND;
    p.disc_mode = BLE_GAP_DISC_MODE_GEN;
    p.itvl_min = BLE_GAP_ADV_ITVL_MS(200);  // slow advertising: leaves the radio to ESP-NOW
    p.itvl_max = BLE_GAP_ADV_ITVL_MS(300);
    if (!rc) rc = ble_gap_adv_start(s_addr_type, NULL, BLE_HS_FOREVER, &p, gap_cb, NULL);
    if (rc) printf("EVT,ble,advertise_error,%d\n", rc);
}

static int gap_cb(struct ble_gap_event *ev, void *arg)
{
    switch (ev->type) {
    case BLE_GAP_EVENT_CONNECT:
        if (ev->connect.status == 0) {
            s_conn = ev->connect.conn_handle;
            printf("EVT,ble,connected\n");
            // ask for a slow connection interval (50-100 ms): a few packets a second need no more, and the
            // radio stays free for ESP-NOW most of the time
            struct ble_gap_upd_params up = {.itvl_min = 40, .itvl_max = 80, .latency = 0, .supervision_timeout = 400};
            ble_gap_update_params(s_conn, &up);
        } else {
            advertise();
        }
        break;
    case BLE_GAP_EVENT_DISCONNECT:
        s_conn = BLE_HS_CONN_HANDLE_NONE;
        for (int i = 0; i < CH_N; i++) s_sub[i] = false;
        printf("EVT,ble,disconnected,reason=0x%x\n", ev->disconnect.reason);
        advertise();
        break;
    case BLE_GAP_EVENT_ADV_COMPLETE: advertise(); break;
    case BLE_GAP_EVENT_SUBSCRIBE:
        for (int i = 0; i < CH_N; i++)
            if (ev->subscribe.attr_handle == s_handle[i]) {
                s_sub[i] = ev->subscribe.cur_notify;
                static const char *N[CH_N] = {"status", "alert", "beat"};
                printf("EVT,ble,subscribe,%s,%s\n", N[i], s_sub[i] ? "on" : "off");
            }
        break;
    case BLE_GAP_EVENT_MTU: printf("EVT,ble,mtu,%d\n", ev->mtu.value); break;
    case BLE_GAP_EVENT_CONN_UPDATE: {
        struct ble_gap_conn_desc d;
        if (ble_gap_conn_find(ev->conn_update.conn_handle, &d) == 0)
            printf("EVT,ble,interval_ms,%.1f\n", d.conn_itvl * 1.25);
        break;
    }
    default: break;
    }
    return 0;
}

static void on_sync(void)
{
    ble_hs_util_ensure_addr(0);
    ble_hs_id_infer_auto(0, &s_addr_type);
    uint8_t a[6] = {0};
    ble_hs_id_copy_addr(s_addr_type, a, NULL);
    printf("EVT,ble,advertising,name=%s,addr=%02X:%02X:%02X:%02X:%02X:%02X\n", s_name, a[5], a[4], a[3], a[2], a[1],
           a[0]);
    advertise();
}

static void on_reset(int reason) { printf("EVT,ble,host_reset,%d\n", reason); }

static void host_task(void *param)
{
    nimble_port_run();
    nimble_port_freertos_deinit();
}

void ble_out_start(const char *name)
{
    strncpy(s_name, name, sizeof s_name - 1);
    esp_err_t e = nimble_port_init();
    if (e != ESP_OK) {
        printf("EVT,ble,init_error,%d\n", e);
        return;
    }
    ble_hs_cfg.sync_cb = on_sync;
    ble_hs_cfg.reset_cb = on_reset;
    ble_svc_gap_init();
    ble_svc_gatt_init();
    int rc = ble_gatts_count_cfg(SVCS);
    if (!rc) rc = ble_gatts_add_svcs(SVCS);
    if (!rc) rc = ble_svc_gap_device_name_set(s_name);
    if (rc) {
        printf("EVT,ble,gatt_error,%d\n", rc);
        return;
    }
    nimble_port_freertos_init(host_task);
    (void)TAG;
}

static void send(int ch, const uint8_t *p)
{
    memcpy(s_value[ch], p, s_len[ch]);  // also what a read returns
    uint16_t c = s_conn;
    if (c == BLE_HS_CONN_HANDLE_NONE || !s_sub[ch]) return;
    struct os_mbuf *om = ble_hs_mbuf_from_flat(p, s_len[ch]);
    if (!om) {
        s_failed++;
        return;
    }
    if (ble_gatts_notify_custom(c, s_handle[ch], om) == 0) s_sent++;  // consumes om either way
    else s_failed++;
}

bool ble_out_connected(void) { return s_conn != BLE_HS_CONN_HANDLE_NONE; }
void ble_out_status(const uint8_t *p) { send(CH_STATUS, p); }
void ble_out_alert(const uint8_t *p) { send(CH_ALERT, p); }
void ble_out_beat(const uint8_t *p) { send(CH_BEAT, p); }
void ble_out_counts(uint32_t *sent, uint32_t *failed, int *subscribed)
{
    *sent = s_sent;
    *failed = s_failed;
    *subscribed = s_sub[CH_STATUS] + s_sub[CH_ALERT] + s_sub[CH_BEAT];
}

#else  // no Bluetooth in this build

void ble_out_start(const char *name) {}
bool ble_out_connected(void) { return false; }
void ble_out_status(const uint8_t *p) {}
void ble_out_alert(const uint8_t *p) {}
void ble_out_beat(const uint8_t *p) {}
void ble_out_counts(uint32_t *sent, uint32_t *failed, int *subscribed)
{
    *sent = *failed = 0;
    *subscribed = 0;
}
#endif
