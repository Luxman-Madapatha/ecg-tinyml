// Section 3, feature 5: the hub's status over Bluetooth LE (NimBLE peripheral). Packets: ecg_stream/ble_proto.h.
// Built when menuconfig "Status output" is Bluetooth LE (needs Bluetooth + NimBLE: sdkconfig.ble); otherwise no-ops.
#pragma once
#include <stdbool.h>
#include <stdint.h>

void ble_out_start(const char *name);
bool ble_out_connected(void);
void ble_out_status(const uint8_t *p);  // BP_STATUS_LEN bytes
void ble_out_alert(const uint8_t *p);   // BP_ALERT_LEN bytes
void ble_out_beat(const uint8_t *p);    // BP_BEAT_LEN bytes
// counters for the BLESTAT line: notifications sent, failed (no buffer / link busy)
void ble_out_counts(uint32_t *sent, uint32_t *failed, int *subscribed);
