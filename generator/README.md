> **Still used by the final system:** `export_library.py` builds the node's record library (see [`../stream_fw/README.md`](../stream_fw/README.md)), and `sources.py` cuts beats for `training/01_extract.py`. The UDP streamer below (Part 2A) and `export_node.py` (Mode B) are earlier stages, kept for the record.

# Part 2A — Python UDP beat streamer

| File | What it does |
|---|---|
| `packet.py` | Wire format v1 (pack / unpack / int8 quantize). Single source of truth. |
| `ecg_packet.h` | Same format as a packed C struct for the ESP32 hub, with size checks at compile time. |
| `sources.py` | Beat sources: MIT-BIH via `wfdb`, a `.npz` from section 2.1, or synthetic ECG. Filtering, resampling, segmenting, noise. |
| `ecg_gen.py` | The streamer: RR-paced UDP sender with noise, fault injection and a CSV log of every packet. |
| `rx_check.py` | PC receiver: validates packets, counts gaps / duplicates / out-of-order, jitter, PASS/FAIL. |
| `export_node.py` | Mode B: packs preset beat banks into `node_image/beats.bin` for the ESP32-C5 node (see `node_fw/README.md`). |
| `viz.py` | Chart functions for every component (used by the options below, not run directly). |
| `report.py` | Charts of a finished run from `tx_log.csv` and `rx_log.csv`. |
| `test_generator.py` | Self-test (about 20 s, needs no data or network). |

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install numpy scipy wfdb matplotlib
python test_generator.py                            # should print "ok" five times
```

## Quick start

Two terminals:

```bash
# terminal 1 — the receiver standing in for the ESP32
python rx_check.py --port 5005

# terminal 2 — stream record 208 (PVC-rich) in real time
python ecg_gen.py --record 208 --dst 127.0.0.1:5005
```

The first run downloads the record from PhysioNet. For offline use, download the database once
(`wfdb.dl_database("mitdb", "data/mitdb")`) and add `--data-dir ../data/mitdb`.

Plan pass check (10 min at 1×, zero seq gaps):

```bash
python rx_check.py --port 5005 --min-duration 600 --idle-exit 5
python ecg_gen.py --record 100,208 --loop --duration 610 --dst 127.0.0.1:5005
```

Common runs:

```bash
python ecg_gen.py --record 100,119,208 --speed 10                       # fast bulk test
python ecg_gen.py --record 208 --noise bw,emg --snr 6                   # noisy
python ecg_gen.py --mode synthetic --hr 40  --beats 120                 # bradycardia
python ecg_gen.py --mode synthetic --hr 150 --beats 300                 # tachycardia
python ecg_gen.py --mode synthetic --rhythm afib --hr 90                # irregular RR
python ecg_gen.py --record 208 --loss 0.05 --burst-prob 0.01 --dup 0.02 --reorder 0.02
python ecg_gen.py --record 208 --dst 192.168.1.50:5005                  # to the ESP32 hub
```

`tx_log.csv` has one row per scheduled packet (`seq, t_wall, t_stream_s, record, beat, label, rr_ms, event, late_ms`),
so the hub's JSON results can be joined back by `seq`. `t_wall` is also the start point for
packet-to-phone latency.

## Charts: seeing what each component does

All chart code is in `viz.py`. You don't run `viz.py` itself. You add chart options to the
programs you already use, or run `report.py` after a run. Every chart is a PNG, so it can go
straight into the report.

### Before you start (once)

In PowerShell, from the `generator` folder with the venv active:

```powershell
pip install matplotlib
```

Charts of real MIT-BIH records (`--record 208`) also need `wfdb` and internet on the first run.
Charts of synthetic beats (`--mode synthetic`) need neither, so they're a good first test.

### Step 1: charts of the signal and packet (no streaming)

```powershell
python ecg_gen.py --record 208 --figs figs --charts-only
```

- `--figs figs` saves PNGs into a folder called `figs` (created if missing).
- `--charts-only` stops after the charts, so nothing is sent over the network.
- The terminal prints each file it saved, for example `[gen] chart saved: figs\1_pipeline.png`.

This makes three files:

| File | Component | What to look for |
|---|---|---|
| `figs\1_pipeline.png` | `sources.py` | Six panels in pipeline order: (1) raw ECG with the cardiologists' labels; (2) frequencies before and after filtering; (3) the band-pass filter's response; (4) the filtered 125 Hz signal with a coloured bar under each beat's 187-sample window; (5) one beat as sent, with its zero padding shaded; (6) the RR interval of every beat, coloured by class. |
| `figs\2_beats_per_class.png` | `sources.py` | One panel per class (N, S, V, F, Q) with 30 random beats and their average in black, plus a count bar. This is the section 2.1 pass check: each class should have its textbook shape. |
| `figs\3_packet.png` | `packet.py` | The 17-byte header field by field with this beat's values, then the beat before and after conversion to int8, and the rounding error per sample (always within ±0.5 step). |

To add the noise chart, put `--noise-sweep` on the same command:

```powershell
python ecg_gen.py --record 208 --figs figs --noise-sweep --charts-only
python ecg_gen.py --record 208 --figs figs --noise-sweep --noise emg --charts-only   # muscle noise only
```

| File | Component | What to look for |
|---|---|---|
| `figs\4_noise_sweep.png` | `sources.py` | One row each for 24, 12, 6 and 0 dB. Left: raw ECG, clean (blue) and noisy (gray). Right: the beat that would be sent, clean against noisy. Lower dB means more noise. |

Other ways to run Step 1:

```powershell
python ecg_gen.py --mode synthetic --figs figs --charts-only       # no download needed
python ecg_gen.py --mode synthetic --rhythm afib --figs figs --charts-only
python ecg_gen.py --record 208 --show                               # open on screen, then stream
```

`--show` opens the charts in windows instead of saving them. Streaming starts once you close
all the windows. Add `--charts-only` if you only want to look.

### Step 2: live view while streaming

Open **two** PowerShell windows. In each, go to the `generator` folder and activate the venv
(`.venv\Scripts\activate`).

Window 1 (the receiver, started first):

```powershell
python rx_check.py --live
```

Window 2 (the generator):

```powershell
python ecg_gen.py --record 208 --speed 5
```

A chart window opens beside window 1 and updates four times a second:

| Panel | Shows |
|---|---|
| Latest beat | The newest beat in bold, coloured by class, with the previous 7 faint behind it; the title gives its seq, record, beat number, label and RR |
| Beats received per class | Running count of N, S, V, F, Q |
| Heart rate | bpm from `rr_ms` for the last 120 beats; the shaded band is normal (60–100 bpm) |
| Stream health | Received, missing, duplicates, out of order, bad packets, beats per second; problems turn red |

To end the run, press **Ctrl+C** in window 1. The summary prints and the window stays open
until you close it (the prompt returns when you do). Add `--live-save figs\live.png` to also save the final view as a picture.

### Step 3: charts of a finished run

Every run writes two logs in the folder it was started from:
- `tx_log.csv`, from `ecg_gen.py`: one row per beat, with send time, label, RR, fault event and lateness.
- `rx_log.csv`, from `rx_check.py`: one row per packet received.

Start both programs from the same folder so the logs sit together. After the run:

```powershell
python report.py --tx tx_log.csv --rx rx_log.csv --speed 5 --out figs
```

Set `--speed` to the same value the generator used, or the jitter chart will be wrong.

| File | Component | What to look for |
|---|---|---|
| `figs\6_tx_log.png` | `ecg_gen.py` | (1) heart rate of every beat sent, coloured by class; (2) how late each packet left vs its schedule (should stay around 1 ms); (3) one row per fault type showing which seq numbers were dropped, duplicated or reordered; (4) the class mix of the stream. |
| `figs\5_rx_check.png` | `rx_check.py` | (1) seq number against arrival time: a straight line means no problems, red circles are missing packets, orange marks are duplicates or out-of-order; (2) jitter histogram; (3) packet status counts; (4) send-to-receive delay per packet (only when `--tx` is given). |

You can also let the receiver save its chart at the end of a run, with no extra command:

```powershell
python rx_check.py --live --figs figs --tx-log tx_log.csv
```

### A full worked example (about 2 minutes)

Shows every chart, including faults, using synthetic beats so nothing needs downloading.

```powershell
# window 1
python rx_check.py --live --idle-exit 3 --speed 8 --figs figs --tx-log tx_log.csv

# window 2
python ecg_gen.py --mode synthetic --rhythm afib --beats 300 --speed 8 --loss 0.03 --dup 0.02 --reorder 0.02 --figs figs --noise-sweep
python report.py --tx tx_log.csv --rx rx_log.csv --speed 8 --out figs
```

- `--idle-exit 3` makes the receiver stop by itself 3 s after the last packet, so no Ctrl+C is needed. Close the live window to get the prompt back.
- The receiver will print **FAIL**. That's expected: faults were turned on, and the charts show where each one happened.
- Afterwards `figs` holds all six PNGs, `1_pipeline.png` to `6_tx_log.png`.

### Chart options at a glance

| Program | Option | Does |
|---|---|---|
| `ecg_gen.py` | `--figs DIR` | Save pipeline, beats-per-class and packet charts to `DIR` |
| | `--noise-sweep` | Also save the noise chart (uses `--noise` kinds, default `bw,emg`) |
| | `--show` | Open the charts on screen; streaming starts when you close them |
| | `--charts-only` | Make the charts and exit without streaming |
| `rx_check.py` | `--live` | Live chart window while packets arrive |
| | `--live-save FILE` | Save the final live view to a PNG |
| | `--figs DIR` | Save the arrivals/jitter chart at the end of the run |
| | `--tx-log FILE` | Generator's `tx_log.csv`, adds latency to that chart |
| `report.py` | `--tx FILE` / `--rx FILE` | Logs to chart (either or both) |
| | `--speed N` | Generator speed used for the run |
| | `--out DIR` | Folder for the PNGs (default `figs`) |
| | `--show` | Open on screen instead of saving |

### If something goes wrong

- **`ModuleNotFoundError: No module named 'matplotlib'`**: run `pip install matplotlib` with the venv active.
- **The live window doesn't appear**: check `--live` is on `rx_check.py`, not `ecg_gen.py`. If a window
  opens but stays blank, it fills in once the first packet arrives.
- **`1_pipeline.png` is missing when using `--npz`**: expected. `.npz` beats were already cut, so there's
  no raw signal to show. The beats-per-class and packet charts are still made.
- **`report.py` says a file is not found**: run it from the folder where both programs were started,
  or give full paths to the CSVs.
- **Windows asks to allow Python on the network**: click Allow. Until you do, the receiver gets no packets.

## Wire format v1 (little-endian, packed)

| Field | Type | Notes |
|---|---|---|
| magic | u16 | `0xEC67` |
| ver | u8 | 1 |
| seq | u32 | +1 per scheduled beat, including beats dropped by fault injection |
| record | u16 | MIT-BIH record, 0 = synthetic |
| beat | u32 | beat index in the record |
| label | u8 | 0..4 = N, S, V, F, Q (AAMI) |
| rr_ms | u16 | RR to the previous beat, 0 = unknown |
| fmt | u8 | 0 = int8, 1 = float32 |
| samples | 187 × int8 / f32 | int8: `q = round(x/scale) + zp`, default scale 1/255, zp −128 |

Size: 17 + 187 = **204 B** (int8) or 17 + 748 = **765 B** (float32; the plan's "748 B" leaves out the header).

## Improvements built in, beyond the plan

1. **Windows that match the Kaggle beats.** `--window kaggle` (default) starts each beat at the
   R-peak, takes 1.2 × local median RR and zero-pads to 187, as in Kachuee et al. The plan's
   "segment around each R-peak" would produce windows centred on the R-peak, which don't match
   the Kaggle training data. `--window centered` is available for models trained on your own windows.
2. **int8 scale and zero-point are parameters** (`--q-scale`, `--q-zp`). They need to equal the
   `.tflite` input tensor's values so the hub can copy the bytes straight into the model input.
3. **Pacing uses an absolute clock** (`t0 + Σrr / speed`), so timing errors don't build up over a
   1-hour soak. `max_late` is reported. `--speed 0` sends as fast as possible.
4. **Fault injection is already in** (loss, bursts, duplicates, reordering), with each event logged
   per `seq`. That covers section 2.3 item 4 early. Seeded with `--seed`, so runs repeat exactly.
5. **Noise is added before the band-pass by default** (`--noise-stage pre`), like a noisy electrode
   going through the node's front-end filter. `post` adds it after filtering, as a harsher test.
6. **The receiver detects a generator restart** (seq jumps back) and starts a new session instead of
   counting millions of gaps. It also measures arrival jitter and can `--save` the received beats as
   `.npz` for the "overlay of 20 beats per class" check.
7. **A C header with `_Static_assert` on the sizes**, so the Python and firmware layouts can't
   drift apart without the build failing.

## Further improvements to consider

- **The 50 Hz notch has no effect on MIT-BIH.** The records were made in Boston, so any mains
  interference in them is at 60 Hz. The band-pass already reduces 60 Hz by about 25 dB and 50 Hz
  by about 15 dB (a large reduction, not removal); add `--notch 60` if hum is still visible. The
  50 Hz notch matters in mode C, on signals captured through the AD8232 in Sri Lanka. It is off
  by default here (`--notch 50` turns it on).
- **Make rr_ms causal and add a second RR.** The model's RR features (pre/post RR) need `rr_next`,
  which a real device only knows about 1 RR later. Either put `rr_prev` and `rr_next` in a v2 header
  (+2 B) and document the one-beat delay, or train only on `rr_prev` plus a running average kept on
  the hub. Decide before training (W4), because it changes the model input.
- **Add a stream/session ID and a send timestamp in v2.** A u16 `session` lets the hub tell apart
  a restarted generator from loss. A u32 `t_ms` lets the hub measure one-way delay and jitter itself.
  Together that is 23 + 187 = 210 B, still far below one ESP-NOW frame (250 B).
- **Refine R-peaks.** MIT-BIH annotations can be a few samples off the true peak. A ±50 ms search
  for the absolute maximum before cutting makes the windows line up more tightly. This is optional
  and should be reported if used.
- **Kaggle normalizes per 10 s window, not per beat.** Per-beat min-max (used here and in the plan)
  is close but not identical. If a model trained on Kaggle loses accuracy on streamed beats, check
  this first.
- **Presets.** Section 2.3 asks for named presets. A `presets.yaml` that maps names to the CLI
  options above (for example `pvc_rich: {record: "208,119"}`) plus `--preset NAME` is a small next step.
- **Synthetic ECG.** `sources.synthetic` is a dependency-free Gaussian-wave model so testing can
  start now. Switch to `neurokit2.ecg_simulate` (ECGSYN) in 2.3 for a citable model.

