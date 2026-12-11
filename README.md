# TinyML ECG monitor: heartbeat classification on an ESP32

**EN5905 Design Project** · PG Dip / MSc in Electronic and Automation Engineering, University of Moratuwa
Madapatha L.I. (259099E) · Supervisor: Dr. P. Kulasingham

An ESP32-C5 sensor node streams an ECG over encrypted ESP-NOW to an ESP32-S3 hub. The hub filters the
signal, finds every R-peak, cuts each heartbeat and classifies it with a **17 kB INT8 1D-CNN** running in
TensorFlow Lite Micro. A random forest checks each call, a learned model watches the rhythm for possible
atrial fibrillation, and the hub turns the result into alerts that any phone can see through the hub's own
Wi-Fi hotspot. No app, no router, no cloud.

```mermaid
flowchart LR
  subgraph NODE["ESP32-C5 sensor node"]
    LIB["Record library<br/>8 MIT-BIH records in flash"] --> TX["Replay at 360 Hz<br/>numbered 90-sample frames"]
  end
  subgraph HUB["ESP32-S3 hub, 240 MHz"]
    RX["Receive<br/>reorder, request lost frames"] --> DSP["Filter 0.5-40 Hz, 125 Hz<br/>R-peaks, beat + 4 RR features"]
    DSP --> ML["CNN decides<br/>forest checks<br/>rhythm model watches"]
    ML --> MON["Pattern alerts<br/>signal-quality gate"]
    MON --> WEB["Hotspot ECG-hub<br/>web server"]
  end
  PHONE["Phone or PC browser<br/>http://192.168.4.1/"]
  TX -- "encrypted ESP-NOW" --> RX
  RX -. "resend request" .-> TX
  PHONE -- "HTTP poll, once a second" --> WEB
```

## Headline results

All accuracy numbers are on **new patients** (MIT-BIH DS2, inter-patient split), scored once, after every
choice was made on the training patients.

| What | Result |
|---|---|
| Model | 5 037 weights, 17 240 B INT8, 2.1 ms a beat on the S3, 9.1 kB of working memory |
| Classification (DS2) | macro-F1 0.562 (N, S, V, F), mean F1 0.688 (N, S, V); V F1 0.85 |
| Board vs PC | bit-exact: 40 / 40 golden beats at 0 LSB; 4 937 / 4 937 live beats identical |
| Cost of live processing | −1.7 points of macro-F1 (0.562 → 0.545), almost all in F |
| False alarms | 309 an hour (single beats) → **4.4 an hour** (pattern alerts) |
| Second opinion (random forest) | V alarms it confirms are right 87 % of the time, against 30 % for the rest |
| Possible-AF screen | F1 0.48 (rule) → 0.70 (learned model) on DS2; 0.90 on the MIT-BIH AF Database |
| Bad signal | alerts in bad signal −84 %, 0.2 % of clean time lost |
| Phone | every beat and alert delivered, median delay 0.5 s |

![False alarms per hour and AF F1](docs/img/alarms_and_af.png)

## Repository map

| Folder | What it holds | README |
|---|---|---|
| [`training/`](training/) | The ML pipeline and every check: scripts 01–19 (data, training, sweep, INT8, export, host-test scoring, monitor features, multi-model, noise and AF Database tests) | [training/README.md](training/README.md) |
| [`stream_fw/`](stream_fw/) | **The final system.** `hub/` (ESP32-S3), `node/` (ESP32-C5), `components/ecg_stream/` (shared C: link, signal chain, classifier glue, forest, rhythm, signal quality, packets), `test/` (PC host test), `tools/` (monitor page, scorers, loggers) | [stream_fw/README.md](stream_fw/README.md) |
| [`generator/`](generator/) | MIT-BIH loading, beat cutting, record images and the record library for the node | [generator/README.md](generator/README.md) |
| [`analog_fw/`](analog_fw/) | Earlier stage (Mode C, analog chain); its `components/ecg_dsp` (Pan-Tompkins, beat cutter, record image) is reused by the final system | [analog_fw/README.md](analog_fw/README.md) |
| [`node_fw/`](node_fw/) | Earlier stage (Mode B, pre-cut beats); its ESP-NOW link component and serial logger are reused | [node_fw/README.md](node_fw/README.md) |
| [`docs/`](docs/) | The project documents as PDF | see below |

### How the folders depend on each other

```mermaid
flowchart LR
  TR["training/<br/>scripts 01-19"] -- "model_data.cc, golden.h<br/>rf_model.h, rhythm_ml_model.h" --> SF["stream_fw/<br/>hub + node firmware"]
  GEN["generator/<br/>export_library.py"] -- "ecg_library.bin<br/>(node flash)" --> SF
  AF["analog_fw/components/ecg_dsp<br/>Pan-Tompkins, beat cutter"] --> SF
  NF["node_fw/components/ecg_common<br/>ESP-NOW link"] --> SF
  SF -- "host_stream X lines<br/>(exact model inputs)" --> TR
  GEN -- "sources.py<br/>beat cutting" --> TR
```

## Documents

| Document | Contents |
|---|---|
| [Full report](docs/1_report.pdf) | The complete design project report |
| [Summary](docs/2_summary.pdf) | A short version, about two pages a section |
| [Engineering design and decisions](docs/3_design_and_decisions.pdf) | Requirements traceability, 17 decisions with alternatives and trade-offs, risks |
| [Results book](docs/4_results_book.pdf) | Every measured result and every version tried |
| [Build plan](docs/5_build_plan.pdf) | What was built when, and the work left |

## Quick start

### 1. Python environment (PC tools and training)

Python 3.10–3.12 (TensorFlow has no 3.13 build). CPU only.

```powershell
cd D:\ecg-tinyml
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Try it without hardware (host test)

The hub's processing is plain C, so it builds on a PC and runs a record end to end:

```bash
cd generator && python export_library.py --records 100 233 --minutes 5
cd ../stream_fw/test
gcc -std=c11 -O2 -I../components/ecg_stream -I../../analog_fw/components/ecg_dsp -I../../generator \
    host_stream.c ../components/ecg_stream/*.c ../../analog_fw/components/ecg_dsp/*.c -lm -o host_stream
./host_stream --image ../../generator/library_image/ecg_library.bin --record 233 > sim_log.txt
python ../tools/mode_d_check.py --log sim_log.txt
```

This scores R-peak detection and the link. TFLM does not run inside the PC build: to score classification,
`training/10_s3_check.py` takes the exact beats host_stream cuts (`--x`) and runs the INT8 model on them;
`--demo-classifier` gives stand-in classes for a quick look. See [stream_fw/README.md](stream_fw/README.md).

### 3. Build and flash the boards (ESP-IDF 5.5)

```powershell
# hub: ESP32-S3 (16 MB flash, 8 MB PSRAM), COM8
cd stream_fw\hub
idf.py set-target esp32s3
idf.py -DWITH_TFLM=1 build
idf.py -p COM8 flash monitor          # note the hub MAC in EVT,link,mac=...

# node: ESP32-C5 (8 MB flash), COM9; set the hub MAC in menuconfig first
cd ..\node
idf.py set-target esp32c5
idf.py menuconfig
idf.py build
idf.py -p COM9 flash
parttool.py --port COM9 write_partition --partition-name ecgdata --input ..\..\generator\library_image\ecg_library.bin
idf.py -p COM9 monitor
```

Build from a short path such as `D:\ecg-tinyml`: TFLM's object paths exceed CMake's Windows limit otherwise.
Then join the phone to the Wi-Fi network **ECG-hub** and open **http://192.168.4.1/**.

### 4. Retrain the model (optional)

```powershell
cd training
python 01_extract.py; python 02_split.py; python 03_baseline.py
python 05_sweep.py; python 05_sweep.py --top 3
python 07_quantize.py models\<chosen>.keras
python 08_export.py models\model_int8.tflite
python 06_evaluate.py models\model_int8.tflite --set ds2 --final     # the test-set number: run once
```

The deployed model (`training/models/model_int8.tflite`, `model_card.json`) and its C files
(`stream_fw/hub/optional/tflm_classifier/model_data.cc`, `golden.h`, plus `rf_model.h` and
`rhythm_ml_model.h` in `stream_fw/components/ecg_stream/`) are committed, so the firmware builds without
retraining. Full details: [training/README.md](training/README.md).

## How the work was kept honest

- **Inter-patient split:** train on DS1 (17 patients, 5 more for validation), test on DS2 (22 other patients).
- **DS2 never informs a choice:** every threshold and model is chosen on DS1 or validation; DS2 is scored once
  per version, and every version is reported, including the ones that failed.
- **C equals Python:** each monitor feature, the forest and the rhythm model are checked decision for
  decision between the hub's C code and the scoring script.
- **The board runs the scored model:** model SHA-256 and a golden test at every boot.

## Validation ladder

Each step adds one real-world piece, so a loss points at its cause.

```mermaid
flowchart TD
  S1["1. Model on the S3<br/>40 / 40 golden beats, 0 LSB"] --> S2["2. Hub's C processing on the PC<br/>macro-F1 0.545 vs 0.562"]
  S2 --> S3["3. Real boards and radio<br/>4 937 / 4 937 beats identical"]
  S3 --> S4["4. Lossy link, PC<br/>detection over 99 % at 20 % loss"]
  S4 --> S5["5. Live vs training beats<br/>gap mostly in F"]
  S5 --> S6["6. Distance<br/>open"]
  S6 --> S7["7. Link faults on the boards<br/>open"]
  S7 --> S8["8. Noise, NSTDB<br/>gate recovers much of the loss"]
  S8 --> S9["9. Resources<br/>memory and timing done, power open"]
  classDef done fill:#e5f4e4,stroke:#2e7d32,color:#13233A
  classDef open fill:#f9eeda,stroke:#b26a00,color:#13233A
  class S1,S2,S3,S4,S5,S8 done
  class S6,S7,S9 open
```

## Photos and screenshots

| The monitor page (demo data) | The boards | Hub boot log |
|---|---|---|
| ![Monitor page](docs/img/monitor_page_demo.png) | <!-- add docs/img/boards.jpg --> *photo to add: `docs/img/boards.jpg`* | <!-- add docs/img/boot_log.png --> *screenshot to add: `docs/img/boot_log.png`* |

## Hardware

| Part | Board | Notes |
|---|---|---|
| Hub | ESP32-S3 DevKit, 16 MB flash, 8 MB PSRAM | 3 MB app partition; hotspot ECG-hub on channel 1 |
| Node | ESP32-C5 DevKit, 8 MB flash | 6.4 MB `ecgdata` partition for the record library; button on GPIO 28 |
| Phone or PC | any browser | no app |

## Status and limits

- Done: model, deployment, live classification, monitor features, three models, phone page, noise and AF tests.
- Open: bench steps for distance, link faults on the boards and power measurement.
- The ECG is replayed from MIT-BIH records; noise is real (NSTDB) but added offline. Not tested on a person.
- Research prototype, **not a medical device**. Basic security only (encrypted ESP-NOW, WPA2 hotspot, plain HTTP).
- The ESP-NOW keys and hotspot password in `sdkconfig.defaults` / `Kconfig.projbuild` are development
  values: change them before any public release.

## Acknowledgements

Data: MIT-BIH Arrhythmia Database, MIT-BIH Noise Stress Test Database and MIT-BIH Atrial Fibrillation
Database (PhysioNet). Libraries: TensorFlow / TensorFlow Lite Micro, Espressif ESP-IDF and esp-nn,
scikit-learn, wfdb.
