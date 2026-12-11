#include "espnow_link.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "sdkconfig.h"

static const char *TAG = "link";

// A bool menuconfig option is left undefined when it is off.
#ifdef CONFIG_ECG_LINK_ENCRYPT
#define LINK_ENCRYPT 1
#else
#define LINK_ENCRYPT 0
#endif

static volatile uint32_t s_rejected;
#if LINK_ENCRYPT
static const uint8_t BCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
#endif

bool link_encrypted(void) { return LINK_ENCRYPT; }
uint32_t link_rejected(void) { return s_rejected; }

static int scan_channel(const char *ssid)
{
    wifi_scan_config_t sc = {.ssid = (uint8_t *)ssid, .show_hidden = true};
    for (int attempt = 0; attempt < 3; attempt++) {
        if (esp_wifi_scan_start(&sc, true) != ESP_OK) continue;
        uint16_t n = 0;
        esp_wifi_scan_get_ap_num(&n);
        if (n == 0) continue;
        wifi_ap_record_t rec;
        uint16_t one = 1;
        esp_wifi_scan_get_ap_records(&one, &rec);  // also frees the scan list
        return rec.primary;
    }
    return -1;
}

static int link_start(const char *ssid, int channel, const char *ap_ssid, const char *ap_pass, int max_clients);

int link_init(const char *ssid, int channel) { return link_start(ssid, channel, NULL, NULL, 0); }

int link_init_ap(int channel, const char *ap_ssid, const char *ap_pass, int max_clients)
{
    return link_start(NULL, channel, ap_ssid, ap_pass, max_clients);
}

static int link_start(const char *ssid, int channel, const char *ap_ssid, const char *ap_pass, int max_clients)
{
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        r = nvs_flash_init();
    }
    ESP_ERROR_CHECK(r);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    if (ap_ssid) esp_netif_create_default_wifi_ap();  // DHCP server for the hotspot's clients
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    if (ap_ssid) {
        // station (ESP-NOW, MAC unchanged) + access point on the ESP-NOW channel: the AP fixes the channel
        wifi_config_t ap = {0};
        strncpy((char *)ap.ap.ssid, ap_ssid, sizeof ap.ap.ssid - 1);
        ap.ap.ssid_len = strlen(ap_ssid);
        ap.ap.channel = channel;
        ap.ap.max_connection = max_clients > 0 ? max_clients : 4;
        if (ap_pass && strlen(ap_pass) >= 8) {
            strncpy((char *)ap.ap.password, ap_pass, sizeof ap.ap.password - 1);
            ap.ap.authmode = WIFI_AUTH_WPA2_PSK;
        } else {
            ap.ap.authmode = WIFI_AUTH_OPEN;
        }
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
        ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    }
    ESP_ERROR_CHECK(esp_wifi_start());
    if (ap_ssid) esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT20);  // 20 MHz: the hotspot needs little, and stays
                                                                   // off the neighbouring channels
#if CONFIG_BT_ENABLED
    // Bluetooth in the same build (hub feature 5): Wi-Fi / BT coexistence does not allow WIFI_PS_NONE; the two
    // share the radio in time slices. ESP-NOW losses are covered by the resend requests.
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_MIN_MODEM));
#else
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));  // radio always on: lowest latency, no missed acks
#endif
#if CONFIG_SOC_WIFI_SUPPORT_5G
    // Dual-band chips (ESP32-C5): ESP-NOW only works on 2.4 GHz, and the S3 hub is 2.4 GHz only.
    // Locking the band also makes the SSID scan find the router's 2.4 GHz radio.
    ESP_ERROR_CHECK(esp_wifi_set_band_mode(WIFI_BAND_MODE_2G_ONLY));
#endif

    int ch = channel;
    if (ssid && ssid[0]) {
        int found = scan_channel(ssid);
        if (found > 0) {
            ch = found;
            ESP_LOGI(TAG, "AP '%s' is on channel %d", ssid, ch);
        } else {
            ESP_LOGW(TAG, "AP '%s' not found, using channel %d", ssid, ch);
        }
    }
    if (!ap_ssid) ESP_ERROR_CHECK(esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE));  // with the AP: set by its config
    ESP_ERROR_CHECK(esp_now_init());
#if LINK_ENCRYPT
    if (strlen(CONFIG_ECG_LINK_PMK) != ESP_NOW_KEY_LEN || strlen(CONFIG_ECG_LINK_LMK) != ESP_NOW_KEY_LEN) {
        printf("EVT,link_error,PMK and LMK must each be exactly %d characters (menuconfig: ECG ESP-NOW link security)\n",
               ESP_NOW_KEY_LEN);
        ESP_LOGE(TAG, "bad key length: PMK %u, LMK %u characters", (unsigned)strlen(CONFIG_ECG_LINK_PMK),
                 (unsigned)strlen(CONFIG_ECG_LINK_LMK));
        abort();
    }
    ESP_ERROR_CHECK(esp_now_set_pmk((const uint8_t *)CONFIG_ECG_LINK_PMK));
#endif

    uint8_t mac[6];
    esp_wifi_get_mac(WIFI_IF_STA, mac);
    printf("EVT,link,mac=%02X:%02X:%02X:%02X:%02X:%02X,channel=%d,target=%s,encrypt=%s\n",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], ch, CONFIG_IDF_TARGET, LINK_ENCRYPT ? "on" : "off");
    return ch;
}

esp_err_t link_add_peer(const uint8_t mac[6])
{
    if (esp_now_is_peer_exist(mac)) return ESP_OK;
    esp_now_peer_info_t p = {0};
    memcpy(p.peer_addr, mac, 6);
    p.channel = 0;  // 0 = the current channel
    p.ifidx = WIFI_IF_STA;
#if LINK_ENCRYPT
    if (!memcmp(mac, BCAST, 6)) {
        ESP_LOGE(TAG, "encryption needs the other board's real MAC, not FF:FF:FF:FF:FF:FF");
        return ESP_ERR_INVALID_ARG;
    }
    p.encrypt = true;
    memcpy(p.lmk, CONFIG_ECG_LINK_LMK, ESP_NOW_KEY_LEN);
#else
    p.encrypt = false;
#endif
    esp_err_t r = esp_now_add_peer(&p);
    if (r == ESP_OK && LINK_ENCRYPT)
        printf("EVT,peer_encrypted,%02X:%02X:%02X:%02X:%02X:%02X\n", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    return r;
}

esp_err_t link_add_configured_peer(void)
{
#if LINK_ENCRYPT
    uint8_t mac[6];
    if (link_parse_mac(CONFIG_ECG_LINK_PEER_MAC, mac) != 0) {
        printf("EVT,link_error,set the node's MAC in menuconfig: ECG ESP-NOW link security -> Hub only: MAC of the node\n");
        return ESP_ERR_INVALID_ARG;
    }
    return link_add_peer(mac);
#else
    return ESP_OK;
#endif
}

bool link_peer_allowed(const uint8_t mac[6])
{
#if LINK_ENCRYPT
    esp_now_peer_info_t p;
    if (esp_now_get_peer(mac, &p) == ESP_OK && p.encrypt) return true;
    s_rejected++;
    return false;
#else
    (void)mac;
    return true;
#endif
}

int link_parse_mac(const char *s, uint8_t mac[6])
{
    unsigned v[6];
    if (sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return -1;
    for (int i = 0; i < 6; i++) {
        if (v[i] > 0xFF) return -1;
        mac[i] = (uint8_t)v[i];
    }
    return 0;
}
