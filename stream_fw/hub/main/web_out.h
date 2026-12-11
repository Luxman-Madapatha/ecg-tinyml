// Section 3, feature 5 (hotspot option): the hub runs a Wi-Fi access point and a small web server.
//   http://192.168.4.1/     the monitor page (stream_fw/tools/ecg_monitor.html, built into the firmware)
//   http://192.168.4.1/poll?s=N  plain HTTP, the page asks once a second: u32 frame count, then the frames since N
//   ws://192.168.4.1/ws     WebSocket (optional, page ?ws): binary frames = one type byte ('S' status, 'A' alert, 'B' beat) + the
//                           ble_proto.h packet. A new client first gets the last status, alerts and beats.
// Built when menuconfig "Status output" is the Wi-Fi hotspot; otherwise no-ops.
#pragma once
#include <stdint.h>

void web_out_start(void);               // after link_init_ap
void web_out_status(const uint8_t *p);  // BP_STATUS_LEN bytes
void web_out_alert(const uint8_t *p);   // BP_ALERT_LEN bytes
void web_out_beat(const uint8_t *p);    // BP_BEAT_LEN bytes
void web_out_models(const uint8_t *p);  // BP_MODELS_LEN bytes (hotspot page only)
void web_out_counts(uint32_t *sent, uint32_t *failed, int *clients);
