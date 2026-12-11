# training/: the ML pipeline and every check

Turns the MIT-BIH recordings into the INT8 model the hub runs, then checks that model on the hub's own C
code and tunes the monitor around it. Every script writes a file the next one reads, so any step can be
rerun on its own.

**The one rule:** the test patients (DS2) never inform a choice. Settings are chosen on DS1 (training) or on
the five validation records; DS2 is scored once per version, with `--final` or the script's default scoring.

```mermaid
flowchart TD
  DB[("MIT-BIH Arrhythmia<br/>44 records")] --> E1["01_extract<br/>filter, 125 Hz, 187-sample beats"]
  E1 --> F1["data/beats.npz"] --> E2["02_split<br/>4 RR features, split by patient"]
  E2 --> F2["data/dataset.npz"]
  F2 --> E3["03_baseline<br/>random forest yardstick"]
  F2 --> E4["04_train + 05_sweep<br/>54 shapes x 3 seeds, chosen on validation"]
  E4 --> F3["best .keras model"] --> E7["07_quantize<br/>INT8, 800 calibration beats"]
  E7 --> F4["models/model_int8.tflite"] --> E8["08_export"]
  E8 --> F5["model_data.cc, golden.h<br/>model_card.json"] --> HUB["hub firmware"]
  F4 --> E6["06_evaluate --set ds2 --final<br/>scored once"]
  F4 --> CHK["10-19 checks<br/>on the hub's own C code"]
  HUB -. "host_stream on the PC" .-> CHK
  CHK --> F6["rf_model.h<br/>rhythm_ml_model.h"] --> HUB
```

## Setup

```powershell
cd D:\ecg-tinyml
.venv\Scripts\Activate.ps1          # see the top-level README; Python 3.10-3.12
pip install -r requirements.txt     # numpy, scipy, matplotlib, wfdb, pyserial, tensorflow, scikit-learn
cd training
```

Data downloads itself on first use into `data/` (not committed): MIT-BIH Arrhythmia (about 100 MB, by
`01_extract.py`), the Noise Stress Test Database (about 12 MB, by `15_sqi_check.py`) and the AF Database
annotations (by `19_afdb_check.py`). Training runs on a CPU; `ml_bench.py` times your PC if in doubt.

Most checks from step 10 on also need gcc (to build `stream_fw/test/host_stream.c`); on Windows use
MSYS2 / MinGW and make sure `gcc` is on the PATH.

## Part 1: making the model (scripts 01–09)

```mermaid
flowchart LR
  ALL["MIT-BIH: 44 records<br/>(4 paced records left out)"] --> DS1["DS1: 22 patients"]
  ALL --> DS2["DS2: 22 other patients<br/>49 181 beats<br/>scored once, at the end"]
  DS1 --> TRN["Train: 17 patients"]
  DS1 --> VAL["Validation: 118, 201, 205, 207, 223<br/>every choice is made here"]
  classDef test fill:#fdecea,stroke:#D9483B,color:#13233A
  class DS2 test
```

| Step | Script | In plain words | Output |
|---|---|---|---|
| 1 | `01_extract.py` | Load the 44 records (MLII lead), band-pass 0.5–40 Hz, resample 360 → 125 Hz, cut 187 samples around every annotated R-peak, map labels to the AAMI classes. Also cuts a second copy of every beat with the hub's causal filter. | `data/beats.npz` |
| 2 | `02_split.py` | Add 4 RR features per beat (pre-RR, post-RR, both over the recent mean) and split **by patient**: DS1 train, 5 DS1 validation records, DS2 test. | `data/dataset.npz`, `results/class_counts.csv` |
| 3 | `03_baseline.py` | A random forest on the RR features + every 6th beat sample: the yardstick every CNN must beat. | `results/baseline.json` |
| 4 | `04_train.py` | Train one model: Adam 1e-3, batch 256, class-weighted loss, on-the-fly noise / wander / shifts / causal copies, early stopping on validation. | `models/<tag>.keras`, a row in `results/runs.csv` |
| 5 | `05_sweep.py` | 54 CNN shapes (base 4/8/16 × layers 2/3/4 × kernel 3/5/7 × plain/separable), then seeds and an RR-off ablation for the best. Resumable. | `results/runs.csv`, `results/sweep_f1_vs_size.png` |
| 6 | `06_evaluate.py` | AAMI scoring: F1 per class, macro-F1, Se, +P, confusion matrix. Validation by default; DS2 with `--set ds2 --final`. | `results/eval_*.json` |
| 7 | `07_quantize.py` | Full-integer INT8 post-training quantisation (800 calibration beats), checked against the float model. `--qat` only if the drop is over 1 point (it was not). | `models/model_int8.tflite`, `results/quant.json` |
| 8 | `08_export.py` | The files the firmware needs: the model as a C array, the model card (class order, scales, size, SHA-256) and golden test beats. | `model_data.cc`, `model_card.json`, `golden.h` |
| 9 | `09_edge_impulse_export.py` | Optional: the beats in Edge Impulse's CSV format, keeping the patient split. | `edge_impulse/` |

```powershell
python 01_extract.py
python 02_split.py
python 03_baseline.py
python 05_sweep.py                 # or --quick for 12 shapes
python 05_sweep.py --top 3         # seeds 1, 2 and RR-off for the 3 best
python 05_sweep.py --plot
python 07_quantize.py models\cnn_b4_l4_k7_s0_F5_Q0.22.keras
python 08_export.py models\model_int8.tflite
python 06_evaluate.py models\model_int8.tflite --set ds2 --final
```

**The chosen model:** `cnn_b4_l4_k7_s0_F5_Q0.22`: 4 convolution layers (4, 8, 16, 32 filters, kernel 7) plus
an RR branch; 5 037 weights, 17 240 B INT8, SHA-256 `37558782b23bb2cb…`. Validation mean F1 (N, S, V)
0.704 float, 0.709 INT8. DS2 macro-F1 0.562, mean F1 0.688.

```mermaid
flowchart LR
  B["Beat<br/>187 x 1"] --> C["Conv1D x 4<br/>4, 8, 16, 32 filters<br/>kernel 7, max-pooling"]
  C --> G["Global average pool<br/>32"]
  R["RR features<br/>4"] --> N["Normalization<br/>(inside the model)"] --> D["Dense 8, ReLU"]
  G --> J["Concatenate<br/>40"]
  D --> J --> DO["Dropout 0.25"] --> O["Dense 5, softmax<br/>N S V F Q"]
```

![Sweep: F1 against model size](results/sweep_f1_vs_size.png)

*Validation F1 against model size for the 54 shapes (`05_sweep.py --plot`).*

<!-- Confusion matrix: 06_evaluate.py writes a PNG next to results/eval_<model>_ds2.json; copy it to
     ../docs/img/confusion_ds2.png and uncomment: ![DS2 confusion matrix](../docs/img/confusion_ds2.png) -->

Settings live in `config.json`: validation records `[118, 201, 205, 207, 223]`, epochs 60, batch 256,
learning rate 0.001, patience 10, class weights (F × 5, Q 0.22), augmentation probabilities and ranges,
seeds `[0, 1, 2]`.

## Part 2: checks on the hub's own code (scripts 10–19)

These run the hub's C processing on the PC (`stream_fw/test/host_stream.c`), feed the exact beats it cuts to
the INT8 model, and score the result on all of DS2. Each monitor feature is tuned on DS1 or validation,
scored once on DS2, and checked with `--verify <record>`: the C code gives the same decisions as the script.

| Script | Question | Result (DS2) |
|---|---|---|
| `10_s3_check.py --records ds2` | What does live beat cutting cost? | macro-F1 0.545 vs 0.562 (−1.7 points, mostly F) |
| `11_golden_check.py` | Why might the board's golden test differ? | XNNPACK rounds differently; reference kernels match 40 / 40 |
| `12_rhythm_check.py` | Can RR intervals flag possible AF (rule)? | all 5 AF patients, 1 false alert in 11 h |
| `13_conf_check.py` | Should low-confidence S / V calls alarm? | floor 0.50: false alarms −10 % (−38 % with the AF flag) |
| `14_alert_check.py` | Alarms on patterns instead of beats? | false alarms 309 → 4.4 an hour |
| `15_sqi_check.py` | Can the hub tell when the signal is bad? | alerts in bad signal −84 %, clean time lost 0.2 % |
| `16_snr_check.py` | How does noise affect classification? | muscle noise mild to 12 dB; electrode motion hardest |
| `17_rf_shadow.py` | Does a second model show which alarms to trust? | V alarms right 87 % when confirmed vs 30 % |
| `18_rhythm_ml.py` | Can a learned model beat the AF rule? | AF F1 0.48 → 0.70 |
| `19_afdb_check.py` | Does the AF screen hold on another database? | AF F1 0.90 (learned) vs 0.83 (rule) |

Typical use:

```powershell
python 10_s3_check.py --records ds2          # builds host_stream, runs all 22 DS2 records (5-10 min)
python 12_rhythm_check.py --tune             # choose on DS1, score DS2 once
python 12_rhythm_check.py --verify 221       # C == Python on record 221
python 15_sqi_check.py --tune                # builds and caches the noisy records
python 16_snr_check.py                       # reuses them
python 17_rf_shadow.py                       # writes ../stream_fw/components/ecg_stream/rf_model.h
python 18_rhythm_ml.py                       # writes rhythm_ml_model.h; --verify 221; --adopt
python 19_afdb_check.py
```

## Noise stress test (15 and 16), in short

Real noise from the MIT-BIH Noise Stress Test Database (electrode motion, muscle, baseline wander) is mixed
into MIT-BIH records offline: 5 min clean, then 60 s corrupted / 60 s clean in turn, cycling through 12
kinds in a rotated order (em and ma at 18, 12, 6 and 0 dB; baseline wander; flat line, lead-off, clipping).
SNR as in the NSTDB: signal power = (median QRS peak-to-peak)² / 8. DS1 records take noise from the first half
of each noise recording, DS2 records from the second, so tuning and testing never share noise. The model
never saw this noise in training (training adds Gaussian noise only).

![Noise test timeline](../docs/img/noise_test_timeline.png)

![Accuracy against noise](results/snr_check.png)

*Mean F1 and detection against SNR for electrode motion and muscle noise (`16_snr_check.py`).*

## Multi-model files (17 and 18)

- `17_rf_shadow.py` trains a 60-tree forest (36 inputs: 4 RR features + every 6th beat sample, scaled
  `(q + 128) / 255`), writes it as flat C tables (thresholds rounded down to float32, leaf probabilities as
  16-bit integers) and checks C against Python on the validation beats (3 000 / 3 000).
- `18_rhythm_ml.py` fits a logistic regression on 7 RR-window features, chooses the threshold and enter / exit
  counts by leave-one-record-out on DS1, and writes `rhythm_ml_model.h` (weights, means, spreads, threshold
  as a logit). Version 1 (p > 0.9, 16 / 24) is the default; a wider search (v2) failed on DS2 and was dropped.

## Files

| Path | Committed | Contents |
|---|---|---|
| `common.py` | yes | shared loading, features, augmentation, metrics |
| `config.json` | yes | training settings |
| `models/model_int8.tflite`, `models/model_card.json` | yes | the deployed model |
| `results/*.json`, `*.csv`, `*.png` | yes | results behind the documents |
| `data/` | no | downloads and caches (re-created by the scripts) |
| `models/*.keras`, `*_preds.npz` | no | intermediate models |
