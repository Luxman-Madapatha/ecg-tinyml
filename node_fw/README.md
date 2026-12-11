> **Earlier stage (Part 2B, Mode B: pre-cut beats over ESP-NOW).** Kept for the record. The final system is in [`../stream_fw/`](../stream_fw/README.md); it still reuses `components/ecg_common` (ESP-NOW link set-up) and `tools/serial_log.py` from here.

# Part 2.4 — Mode B: ESP32-C5 virtual sensor node

An ESP32-C5 holds a few thousand labelled beats in flash and sends them to the ESP32-S3 hub
over ESP-NOW (2.4 GHz). It uses the same 204-byte packet as Mode A and the same RR timing. A button
switches between presets (normal, PVC-rich, brady, tachy, noisy).

```
 PC (once)                           ESP32-C5 node                             ESP32-S3 hub
 export_node.py ── beats.bin ──►  "beats" flash partition                   hub_rx_test (now)
                    (USB flash)    │  mapped, CRC checked at boot              rx_task of hub_fw (Part 1)
                                   ▼                                              ▲
                                  tx_task: wait for t0 + Σrr/speed ── ESP-NOW ──┘   204 B beat
                                   ▲        build packet, send       ◄── 8 B ack ──  (for latency)
                                  BOOT button / serial key: change preset
```

## What's here

| Path | What it is |
|---|---|
| `../generator/export_node.py` | Builds `beats.bin` (all presets) and `manifest.csv` (one row per stored beat) |
| `main/node_main.c` | Node firmware: pacing, packet build, ESP-NOW send, button, serial commands, logging |
| `components/ecg_common/beat_image.[ch]` | Reads and checks `beats.bin`; builds a packet from a stored beat. Plain C, also builds on a PC |
| `components/ecg_common/espnow_link.[ch]` | Wi-Fi/ESP-NOW start-up shared by node and hub; channel from a router SSID; ack format |
| `hub_rx_test/` | ESP32-S3 receive-test firmware: checks packets, tracks gaps, sends acks, prints one line per beat |
| `tools/serial_log.py` | Records both boards' serial output to `node_log.txt` / `hub_log.txt` |
| `tools/mode_b_check.py` | The pass check: seq gaps, content vs stored beats, vs Mode A; latency and loss |
| `test/host_test.c` | PC test of `beat_image.c` (no hardware) |
| `partitions.csv` | 1.5 MB app + 2 MB `beats` partition at 0x190000 (4 MB flash) |

The packet layout comes from `generator/ecg_packet.h`, the same file Python's `packet.py`
mirrors, so the node, the hub and Mode A can't drift apart.

## What you need

- ESP-IDF **v5.5 or newer** (the first release with full ESP32-C5 support), used from the
  *ESP-IDF PowerShell* (or CMD) shortcut the installer adds.
- An **ESP32-C5-DevKitC-1** (the node), an **ESP32-S3-DevKitC** (the hub), two USB-C data cables.
  On the C5 board use the port labelled **UART** (USB-to-UART bridge): the serial keys need UART0.
- Internet on the first node build: `idf.py` downloads the `led_strip` component for the RGB LED.
- In your generator venv: `pip install pyserial` (plus `wfdb` for MIT-BIH presets).

The steps use **COM5 = node** and **COM7 = hub**. Check yours in Device Manager → Ports.

## Step 1: export the beats (PC, generator venv)

```powershell
cd ecg-tinyml\generator
python export_node.py
```

This writes `node_image\beats.bin`, `node_image\manifest.csv` and `node_image\presets.txt`.
`presets.txt` lists which button press gives which preset, its class counts, and the flash
command. Default presets, in button order:

| # | Preset | Beats from | Notes |
|---|---|---|---|
| 0 | `normal` | MIT-BIH 100 | mostly N |
| 1 | `pvc` | MIT-BIH 208 + 119 | many V beats (the plan's choice) |
| 2 | `brady` | synthetic 45 bpm | rate alarm test |
| 3 | `tachy` | synthetic 150 bpm | rate alarm test |
| 4 | `noisy` | MIT-BIH 100 + baseline wander + muscle noise at 6 dB | noise test |

Options:
- `--presets normal,pvc_ds2,brady,tachy,noisy,afib` chooses presets and their order. Available:
  `normal pvc pvc_ds2 brady tachy noisy afib`.
- `--max-beats 1500` sets the beats per preset (default 1000). 1000 × 5 presets is about 1 MB of
  the 2 MB partition; the script stops if the image would not fit.
- `--presets brady,tachy,afib` needs no `wfdb` or internet, which is useful for a first hardware test.

> **Records 208 and 119 are in DS1, the inter-patient training set.** Use `pvc` for demos. For
> any accuracy figure measured through Mode B, use `pvc_ds2` (DS2 test records 200 and 233)
> instead, or the result is not inter-patient.

## Step 2: flash the hub test firmware (ESP32-S3)

In the ESP-IDF PowerShell:

```powershell
cd ecg-tinyml\node_fw\hub_rx_test
idf.py set-target esp32s3
idf.py -p COM7 build flash monitor
```

Look for this line and **copy the MAC**:

```
EVT,link,mac=34:85:18:AA:BB:CC,channel=1
```

Leave the monitor open; press `Ctrl+]` to leave it later.

## Step 3: configure, build and flash the node (ESP32-C5)

Open a second ESP-IDF PowerShell:

```powershell
cd ecg-tinyml\node_fw
idf.py set-target esp32c5
idf.py menuconfig
```

In **ECG virtual sensor node (Mode B)**:

| Setting | Set to |
|---|---|
| Hub MAC address | the MAC from step 2. Leaving it as `FF:FF:FF:FF:FF:FF` broadcasts, which works, but then the node can't see losses itself |
| Router SSID to follow | empty for now (see "Using it with the Part 1 hub") |
| Wi-Fi channel | 1, the same as the hub test |
| Replay speed x10 | 10 = real time, 100 = 10× |
| Preset button GPIO | 28, the BOOT button (already the default for the C5) |
| Beat LED | *Addressable RGB LED*, GPIO 27 (already the default for the C5) |

Save with `S`, quit with `Q`. Then build and flash the firmware, **then** the beats:

```powershell
idf.py -p COM5 build flash
parttool.py --port COM5 write_partition --partition-name beats --input ..\generator\node_image\beats.bin
```

If `parttool.py` is not found, use the equivalent esptool command:

```powershell
esptool.py --chip esp32c5 --port COM5 write_flash 0x190000 ..\generator\node_image\beats.bin
```

The order matters only the first time: `idf.py flash` writes the partition table that defines
where `beats` lives. Later, `idf.py flash` leaves the beats untouched (it doesn't erase that
partition), so firmware changes don't need a re-flash of `beats.bin`. `idf.py erase-flash` wipes
everything, beats included. After re-exporting, flash only the new `beats.bin`.

## Step 4: watch it run

```powershell
idf.py -p COM5 monitor
```

At boot the node checks the image and prints the preset table:

```
EVT,image,beats=5000,presets=5,bytes=980224,crc=0x1A2B3C4D
EVT,preset_table,0,normal,first=0,count=1000
...
EVT,link,mac=24:0A:C4:11:22:33,channel=1
EVT,preset,0,normal,beats=1000
TX,0,0,0,100,0,N,795,2051234,8,ok,1890
ACK,0,3412,-47
TX,1,0,1,100,1,N,806,2847012,5,ok,1902
```

At the same moment the hub prints `RX,0,100,0,N,795,...,ok`, `RX,1,...`.

What the node's lines mean:

| Line | Fields |
|---|---|
| `TX` | seq, preset, position in preset, record, beat, label, rr_ms, send time (µs), how late vs schedule (µs), status, MAC time (µs) |
| `ACK` | seq, round-trip time node → hub → node (µs), RSSI of the ack (dBm) |
| `STAT` | every 10 s: time, sent, ok, fail, err, acks, average RTT, maximum RTT |
| `EVT` | preset change, loop, pause, speed, image and link info |

`status` values:
- `ok`: the hub's radio acknowledged the packet.
- `fail`: no acknowledgement after all retries, so the packet was lost on air.
- `nomem` / `err`: the send queue was full.
- `timeout`: no send result within 100 ms.

`MAC time` is the time from send to that result: air time plus any retries.

**Changing presets:**
- **Button:** press BOOT to go to the next preset; the board prints `EVT,preset,...`.
- **LED:** the RGB LED flashes once per beat in the beat's class colour: **N green, S amber,
  V red, F purple, Q blue**. With the `pvc` preset you see the red V beats among the green ones.
- **Keys** in the monitor or any serial terminal:

| Key | Action |
|---|---|
| `0`–`9` | Go to that preset |
| `n` | Next preset |
| `p` | Pause / resume |
| `f` | Switch between 1× and 10× |
| `r` | Restart the current preset |
| `s` | Print stats now |

`seq` never resets while the node is powered: changing preset, looping or pausing all continue
the count, so any gap the hub sees is a real loss.

## Step 5: the pass check

Plan: *hub receives the same seq stream as Mode A; ESP-NOW latency and loss logged.*

Close both `idf.py monitor` windows (a port can be open in one program only). Then, from
`node_fw\tools` in the generator venv:

```powershell
python serial_log.py --node COM5 --hub COM7 --duration 600 --select 0
python mode_b_check.py --hub hub_log.txt --node node_log.txt --manifest ..\..\generator\node_image\manifest.csv --figs figs
```

- `serial_log.py` resets both boards so seq starts at 0, selects preset 0 on the node, and
  records 10 minutes. It prints `STAT` lines as it goes.
- `mode_b_check.py` prints and saves (`mode_b_summary.txt`) a report like this:

```
hub received       : 742 packets, seq 0..741
missing (gaps)     : 0  (0.00% loss at the hub)
duplicates         : 0   out-of-order: 0
content checked    : 742 beats, 0 differ from the stored beats
node sent          : 742  status {'ok': 742}  (0.00% not delivered at MAC level)
MAC time per send  : p50 ... ms  p99 ... ms
pacing lateness    : p50 ... ms  p99 ... ms
round trip (ack)   : p50 ... ms  p99 ... ms  -> one-way about ... ms
RSSI at hub        : median ... dBm
result             : PASS
```

PASS needs no gaps, no duplicates, and every beat identical to the stored one (record, beat,
label, rr_ms and a CRC of all 187 samples). Latency, loss and RSSI are logged for the report.
`--figs figs` also saves `figs\7_mode_b.png`: seq vs time with gaps marked, RSSI, an RTT
histogram, and pacing lateness.

**"Same stream as Mode A".** Run Mode A on the same beats so it writes a `tx_log.csv`, then add
`--mode-a` and `--preset`:

```powershell
cd ..\..\generator
python ecg_gen.py --record 100 --max-beats 1000 --speed 0 --log tx_normal.csv --dst 127.0.0.1:5999
cd ..\node_fw\tools
python mode_b_check.py --hub hub_log.txt --node node_log.txt --manifest ..\..\generator\node_image\manifest.csv --mode-a ..\..\generator\tx_normal.csv --preset normal
```

`--speed 0` sends instantly; nothing needs to be listening on port 5999, since only the log is
needed. The Mode A command for each preset:

| Preset | Mode A command (add `--speed 0 --log tx_<preset>.csv --dst 127.0.0.1:5999`) |
|---|---|
| `normal` | `python ecg_gen.py --record 100 --max-beats 1000` |
| `pvc` | `python ecg_gen.py --record 208,119` |
| `pvc_ds2` | `python ecg_gen.py --record 200,233` |
| `brady` | `python ecg_gen.py --mode synthetic --hr 45 --hrv 0.03 --beats 1000` |
| `tachy` | `python ecg_gen.py --mode synthetic --hr 150 --hrv 0.02 --beats 1000` |
| `noisy` | `python ecg_gen.py --record 100 --max-beats 1000 --noise bw,emg --snr 6` |
| `afib` | `python ecg_gen.py --mode synthetic --hr 95 --rhythm afib --beats 1000` |

The comparison works record by record, because a preset holds the first beats of each of its
records. It skips the rr_ms of each record's first beat: that beat has no previous beat, and each
mode fills it with a median RR over the beats it holds.

**Losses worth measuring for the report** (run each and keep its `mode_b_summary.txt`):
- Distance: boards 1 m, 5 m and 10 m apart, or in another room.
- Speed: press `f` for 10×.
- Broadcast vs unicast: set the hub MAC to `FF:FF:FF:FF:FF:FF`. Broadcast has no MAC retries,
  so its loss is higher.

## Using it with the Part 1 hub

- **Receive code.** `hub_rx_test/main/hub_rx_main.c` is the receive half of Part 1's `rx_task`.
  The callback copies the packet into a queue, and a task checks it, tracks seq and acks it.
  Keep that structure, and pass each checked packet to `infer_task` instead of printing it.
  The ack is optional in Part 1. Keep it while measuring latency.
- **Channel.** In Part 1 the hub joins your router (for the phone app), so its radio channel is
  whatever the router uses. ESP-NOW only works if the node is on the same channel. Put the
  router's SSID in the node's *Router SSID to follow*: the node then finds the router's channel
  by scanning at boot. If the router changes channel later, reboot the node.
- **Power save.** Both test firmwares turn Wi-Fi power saving off for the lowest latency. A hub
  joined to a router uses modem sleep by default, which can delay or drop ESP-NOW packets; call
  `esp_wifi_set_ps(WIFI_PS_NONE)` there too, and record it for the power measurements.

## PC test without hardware

`beat_image.c` is plain C, so the image reader and packet builder can be checked on a PC with gcc
(MSYS2 or WSL on Windows):

```bash
cd node_fw/test
gcc -std=c11 -O2 -I../components/ecg_common -I../../generator host_test.c ../components/ecg_common/beat_image.c -o host_test
./host_test ../../generator/node_image/beats.bin packets.bin node_log.txt hub_log.txt
python ../tools/mode_b_check.py --hub hub_log.txt --node node_log.txt --manifest ../../generator/node_image/manifest.csv
```

It opens `beats.bin` exactly as the node does (CRC included), builds every packet and writes
simulated logs for the checker. Latency figures in those logs are made up.

## If something goes wrong

| Symptom | Cause and fix |
|---|---|
| Node prints `no 'beats' partition` | The old partition table is still in use. Run `idf.py fullclean`, delete `sdkconfig`, then `set-target esp32c5`, set menuconfig again, and build and flash |
| `beat image invalid: bad magic 0xFFFFFFFF` | Beats not flashed yet, or flashed at the wrong address. Repeat the `parttool.py` / `esptool.py` step |
| `beat image invalid: CRC ...` | Flashing was interrupted, or `beats.bin` changed during flashing. Flash it again |
| Node shows `TX ... ok` but the hub prints no `RX` | Different channels, or the wrong hub MAC. Compare the `channel=` in both boards' `EVT,link` lines, and the MAC |
| Node shows `TX ... fail` | Packets reached no hub: the hub is off or out of range, or the MAC is wrong |
| Many `nomem` | The send queue is full, only possible at very high speeds; use 10× or less |
| `serial_log.py`: access denied / port busy | An `idf.py monitor` is still open on that port. Close it |
| Hub `RX` lines show `gap:N` | N packets lost on air. Expected at a distance; this is the loss to log |
| `esptool.py` / `parttool.py` not found | Use the ESP-IDF PowerShell shortcut, not a plain PowerShell |
| `set-target esp32c5` says the target is unknown | ESP-IDF is older than 5.5. Install 5.5 or newer |
| C5 flashing stuck at "Connecting...." | Hold BOOT (GPIO28), tap RESET, release BOOT, then flash again |
| Node's `EVT,link` shows the right channel but the hub hears nothing, and a router is involved | The router's SSID may be 5 GHz only. ESP-NOW and the S3 hub need 2.4 GHz: use the router's 2.4 GHz SSID |
| LED never lights | `led_strip` didn't download (no internet at first build), or *Beat LED* is set to *No LED*. Check the build log; the node still sends beats without it |

## Why an ESP32-C5 node, and why the hub stays an ESP32-S3

| | ESP32-C5 (node) | ESP32-S3 (hub) |
|---|---|---|
| CPU | 1 × RISC-V, 240 MHz | 2 × Xtensa LX7, 240 MHz, vector instructions |
| SRAM | 384 KB | 512 KB |
| Wi-Fi | Wi-Fi 6, 2.4 + 5 GHz (one band at a time) | Wi-Fi 4, 2.4 GHz |
| ESP-NOW | 2.4 GHz only | 2.4 GHz |
| ESP-NN (TinyML kernels) | generic C only | vector-optimised |

- **Node.** It only reads flash and sends one 204-byte packet per beat, which is light work for
  any ESP32. The C5 is the current-generation part. Its on-board RGB LED shows each beat's class
  colour, which is useful in a live demo. The firmware locks it to 2.4 GHz
  (`esp_wifi_set_band_mode(WIFI_BAND_MODE_2G_ONLY)`), because ESP-NOW and the S3 hub only work there.
- **Hub.** It runs the model. Espressif's ESP-NN library has assembly kernels that use the S3's
  vector instructions; other chips get generic C. The second core also leaves Wi-Fi, the phone
  server and inference room to run side by side. Swapping the hub would change the latency and
  power results the plan is built around.

**Using a classic ESP32 as the node instead.** The firmware still supports it:
1. Run `idf.py set-target esp32`.
2. In menuconfig, set the button to 0 and *Beat LED* to *Plain LED on a GPIO* with pin 2.
3. Flash with `--chip esp32`.

The band lock compiles out on single-band chips.

## Design notes for the report

- **Raw partition, not SPIFFS.** Beats are read straight from memory-mapped flash: no file
  system, no copying, no RAM used for the beat bank, and a CRC check at every boot. The plan
  allowed "a flash partition or SPIFFS".
- **Pacing.** Send times are absolute (`t0 + Σ rr_ms / speed`), the same as Mode A, so timing
  errors don't build up. With 1 ms ticks plus a final short busy-wait, packets leave within
  microseconds of their time. `late_us` in every `TX` line records it.
- **Two independent views of loss.** The node sees MAC-level failures (unicast only). The hub
  sees seq gaps. They should agree; if they don't, look at the hub's receive queue (`STAT`
  shows `dropped_queue`).
- **Latency.** The node timestamps each send and the ack coming back. Half the round trip
  approximates the one-way delay without needing synchronised clocks. It includes the hub's
  receive-to-ack time, so it slightly overstates the air delay.

## Encrypting the link (optional)

ESP-NOW's built-in encryption (CCMP, AES-128) is a menuconfig option, off by default, shared with Mode D.
In both `node_fw` (C5) and `node_fw/hub_rx_test` (S3): `idf.py menuconfig` → **Component config → ECG ESP-NOW
link security** → turn on **Encrypt ESP-NOW frames**, enter the same 16-character PMK and LMK on both boards,
and on the hub only, **MAC of the node allowed to send** = the C5's MAC (its `EVT,link,mac=...`). The node's
`NODE_HUB_MAC` must be the hub's real MAC. Both boards then print `EVT,link,...,encrypt=on`; the hub adds a
`SEC,t,encrypt=on,rejected=N` line to each `STAT`. Keys are stored in plain text in `sdkconfig` and the firmware.
