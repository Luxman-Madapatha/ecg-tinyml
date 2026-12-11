# Mode D (option A): raw ECG stream, C5 → S3, all processing on the S3

The ESP32-C5 replays a continuous MIT-BIH record (the Mode C image) and sends the **raw 360 Hz samples**
over ESP-NOW, 90 samples (250 ms) per 212-byte frame. The ESP32-S3 puts the frames back in order, asks for
missing ones again, then filters, detects R-peaks, cuts 187-sample beats and classifies them (TinyML).

Full instructions: the **Part 2D hands-on setup guide** doc. This README is the short version.

## Layout

| Path | What it is |
| --- | --- |
| `components/ecg_stream/` | plain C shared by both boards and the PC test: frame format (`ecg_stream.h`), frame builder (`stream_tx`), receiver with jitter buffer, resend requests and gap handling (`stream_rx`), filter + detection + beats + classifier hook (`stream_proc`, `ecg_filter`, `classifier`) |
| `node/` | C5 firmware: 360 Hz replay, frames, resend ring (8 s), fault injection keys |
| `hub/` | S3 firmware: receive, order, process, classify; keys for every setting |
| `hub/optional/tflm_classifier/` | TensorFlow Lite Micro classifier, built with `-DWITH_TFLM=1` |
| `test/host_stream.c` | PC closed-loop test: node + lossy radio + the hub's real receive and processing code |
| `tools/mode_d_check.py` | scores a hub log: detection Se / +P, link and gap stats, classification |
| `tools/tflite_to_c.py` | Part 1 `.tflite` model → `model_data.cc` |

Reused: `analog_fw/components/ecg_dsp` (Pan-Tompkins, beat cutter, record image), `node_fw/components/ecg_common`
(ESP-NOW link setup), `generator/export_analog.py` (record image), `node_fw/tools/serial_log.py` (logging).

## Hardware run (Windows, C5 = COM9, S3 = COM7, both on their UART ports)

```powershell
# 1. record image (skip if the C5 still has it from Mode C)
cd generator
python export_analog.py --record 100

# 2. S3 hub first, to read its MAC (EVT,link,mac=...)
cd ..\stream_fw\hub
idf.py set-target esp32s3
idf.py -p COM7 build flash monitor

# 3. C5 node: put the hub MAC in "Mode D raw-stream node" -> Hub MAC address
cd ..\node
idf.py set-target esp32c5
idf.py menuconfig
idf.py -p COM9 build flash
parttool.py --port COM9 write_partition --partition-name ecgdata --input ..\..\generator\analog_image\ecg_record.bin
idf.py -p COM9 monitor

# 4. pass check: 30 min of record 100, then score
cd ..\tools
python ..\..\node_fw\tools\serial_log.py --hub COM7 --node COM9 --duration 1830 --prefix pass_
python mode_d_check.py --log pass_hub_log.txt --figs figs
```

## Keys

| C5 node | | S3 hub | |
| --- | --- | --- | --- |
| h | help | h | help + current settings |
| p | pause / resume | s | STAT now |
| r | restart record | r | reset detector |
| s | STAT now | b | B lines (beat hex) on/off |
| v | TX lines on/off | c | C lines (classes) on/off |
| l | injected loss 0 → 1 → 5 → 10 → 20 % | w | A lines (raw + filtered samples) on/off |
| b | drop the next 1 s (4 frames) | v | F lines (each frame's status) on/off |
| o | drop the next 3 s (12 frames) | n | resend requests on/off |
| x | send the next two frames swapped | j | jitter depth 1 → 2 → 3 → 4 → 6 frames |
| d | duplicates 0 → 5 → 20 % | i | interpolation limit 0 → 90 → 180 → 360 samples |
| k | answer resend requests on/off | | |
| f e z c | 10 s of flat line, electrode off, noise, clipping | | |
| i | list the records in flash | | |
| n / m | next / previous record (library) | | |
| 0-9 | record by index (library) | | |
| button (GPIO 28) | next record with a library, else drop the next 1 s | | |

## Record library (several records on the C5)

The C5 has 8 MB of flash; its `ecgdata` partition (6.4 MB) holds a library of records, packed losslessly
(about 0.7 MB per 30-minute record, so about 9 full records). Switch between them while streaming.

```
cd generator
python export_library.py                                  # 100 119 201 208 219 221 232 233, full length
python export_library.py --records 100 233 --minutes 10   # or your own choice
cd ..\stream_fw\node
del sdkconfig                                             # once: 8 MB flash and the new partition table
idf.py build
idf.py -p COM9 flash
parttool.py --port COM9 write_partition --partition-name ecgdata --input ..\..\generator\library_image\ecg_library.bin
idf.py -p COM9 monitor                                    # EVT,library,... lists the records; key i again
```

At each switch the node restarts at the new record's first sample (the stream index keeps counting) and
the hub forgets the last patient (detector, RR history, rhythm, signal-quality references): its output on
the new record equals a fresh start (host test: 216 / 216 lines identical). A single `ecg_record.bin` from
`export_analog.py` still works (one record). Score a log that spans several records per record:

```
python tools\split_log.py hub_log.txt                    # hub_log_rec100.txt, hub_log_rec233.txt, ...
python tools\mode_d_check.py --log hub_log_rec233.txt
```

Host test of the same: `host_stream --image ecg_library.bin --record 233`, or
`--playlist 0,3,7 --switch-s 120` to play records in turn.

## PC test (no hardware)

```bash
cd stream_fw/test
gcc -std=c11 -O2 -I../components/ecg_stream -I../../analog_fw/components/ecg_dsp -I../../generator \
    host_stream.c ../components/ecg_stream/*.c ../../analog_fw/components/ecg_dsp/pan_tompkins.c \
    ../../analog_fw/components/ecg_dsp/beat_seg.c ../../analog_fw/components/ecg_dsp/analog_image.c -lm -o host_stream
./host_stream --image ../../generator/analog_image/ecg_record.bin --loss 0.10 --burst-every 60 --burst-ms 2000 > sim_log.txt
python ../tools/mode_d_check.py --log sim_log.txt --figs figs
```

Results on the 10-minute synthetic record (721 scored beats), with and without resend requests:

| Link faults | Signal lost (resends on / off) | Se (on / off) |
| --- | --- | --- |
| none | 0 / 0 % | 100 / 100 % |
| 5 % frame loss | 0.00 / 4.53 % | 100 / 99.36 % |
| 10 % frame loss | 0.08 / 9.05 % | 100 / 99.05 % |
| 20 % frame loss | 1.24 / 18.14 % | 100 / **97.04 % (FAIL)** |
| 2 s outage every minute + 2 % loss | 0.33 / 5.16 % | 100 / 99.84 % |
| 5 % loss + 5 % duplicates + 5 % reordered | 0.00 / 4.57 % | 100 / 99.36 % |

## Status

PC-tested end to end (receiver, gap handling and processing are the firmware's own C code); firmware
compiles against stand-in headers. **Not yet run on the boards.** The TinyML path is written for
esp-tflite-micro but untested until the Part 1 model exists; without it, beats are detected and cut
but not classified (C lines show `-`).

## Encrypting the link (optional)

ESP-NOW's built-in encryption (CCMP, AES-128) is a menuconfig option on both boards, off by default.
`idf.py menuconfig` → **Component config → ECG ESP-NOW link security**:

| Setting | Hub (S3) | Node (C5) |
| --- | --- | --- |
| Encrypt ESP-NOW frames | on | on |
| Primary master key (PMK), 16 characters | your key | the same key |
| Local master key (LMK), 16 characters | your key | the same key |
| Hub only: MAC of the node | the C5's MAC (its `EVT,link,mac=...`) | leave empty |

The node's **Hub MAC address** must be the hub's real MAC (encryption cannot broadcast). With it on, both
boards print `EVT,link,...,encrypt=on` and `EVT,peer_encrypted,<other board>`, and the hub prints
`SEC,t,encrypt=on,rejected=N` every 10 s (frames ignored from other boards). Use `menuconfig`, not
`set-target`, to change it: `set-target` resets every setting. The keys are stored in `sdkconfig` and the
firmware in plain text: keep real keys out of public repositories.
