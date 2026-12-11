// Wi-Fi + ESP-NOW setup shared by the node (ESP32-C5, or a classic ESP32) and the hub test (ESP32-S3).
// Dual-band chips are locked to 2.4 GHz, the only band ESP-NOW supports.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "esp_now.h"
#include "esp_idf_version.h"
#include "ecg_packet.h"

// Small reply the hub sends back for each beat, so the node can measure round-trip latency.
#define LINK_ACK_MAGIC 0xEC6A
typedef struct __attribute__((packed)) {
    uint16_t magic;  // LINK_ACK_MAGIC
    uint8_t  ver;    // 1
    uint8_t  type;   // 1 = beat ack
    uint32_t seq;    // seq of the beat being acknowledged
} link_ack_t;
_Static_assert(sizeof(link_ack_t) == 8, "link_ack_t must be 8 bytes");

// Start Wi-Fi (station mode, not connected) and ESP-NOW.
// ESP-NOW peers must share one radio channel. If `ssid` is not empty, the channel of that access
// point is found by a scan, so the node follows whatever channel the hub's router uses.
// Otherwise `channel` (1-13) is used. Returns the channel in use.
int link_init(const char *ssid, int channel);

// Hub with a Wi-Fi hotspot (section 3, feature 5): as link_init without a router, plus a soft access point
// `ap_ssid` (WPA2, `ap_pass` of 8+ characters; empty = open) on the same channel, so phones and PCs can join it
// while ESP-NOW keeps running. Returns the channel.
int link_init_ap(int channel, const char *ap_ssid, const char *ap_pass, int max_clients);

// Adds a peer on the current channel. With encryption on (menuconfig: ECG ESP-NOW link security) the
// peer is encrypted with the configured LMK, and the broadcast address is refused.
esp_err_t link_add_peer(const uint8_t mac[6]);

// true when ECG_LINK_ENCRYPT is on.
bool link_encrypted(void);

// Hub side: with encryption on, registers ECG_LINK_PEER_MAC (the node) as an encrypted peer, so its
// first frame can be decrypted. ESP_OK and nothing done when encryption is off.
esp_err_t link_add_configured_peer(void);

// Hub side, from a task (not the Wi-Fi callback): with encryption on, true only for a registered
// encrypted peer; other senders are counted in link_rejected(). Always true when encryption is off.
bool link_peer_allowed(const uint8_t mac[6]);
uint32_t link_rejected(void);

// "AA:BB:CC:DD:EE:FF" -> bytes. Returns 0 on success.
int link_parse_mac(const char *s, uint8_t mac[6]);

// The send-callback signature changed in ESP-IDF 5.5.
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0)
#define LINK_SEND_CB_ARGS const esp_now_send_info_t *tx_info, esp_now_send_status_t status
#else
#define LINK_SEND_CB_ARGS const uint8_t *mac_addr, esp_now_send_status_t status
#endif
