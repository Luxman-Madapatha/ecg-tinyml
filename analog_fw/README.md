> **Earlier stage (Part 2C, Mode C: analog chain).** Kept for the record. The final system is in [`../stream_fw/`](../stream_fw/README.md); it reuses `components/ecg_dsp` (Pan-Tompkins detector, beat cutter, record-image reader) from here.

# Mode C: analog ECG chain (ESP32-C5 player -> AD8232 -> ESP32-S3)

Plan section 2.5 (optional, W13-W14). A recorded ECG is played as a real voltage,
passes through an AD8232 front end, and the S3 samples it, finds R-peaks and cuts beats.

**Pass criterion:** R-peak sensitivity > 99 % on a clean record (record 100).

The full hands-on guide (wiring, voltages to measure, troubleshooting) is the
"Part 2C hands-on setup guide" doc. This README is the short version.

## Layout

| Path | What it is |
| --- | --- |
| `player/` | C5 firmware: plays `ecgdata` at 360 Hz on PWM GPIO4 (or MCP4725), SYNC GPIO23, R-MARK GPIO24 |
| `sampler/` | S3 firmware: ADC GPIO4 at 360 Hz, Pan-Tompkins, beat cutting; SYNC in GPIO5, R-MARK in GPIO6, LO+/LO- GPIO7/15 |
| `components/ecg_dsp/` | plain C shared by both + the PC test: `pan_tompkins`, `beat_seg`, `analog_image` |
| `tools/mode_c_check.py` | scores a S3 log: Se, +P, per class, charts, `analog_beats.npz` |
| `tools/simulate_chain.py` | PC model of the whole analog chain (writes `adc.bin`, `truth_log.txt`) |
| `test/host_test.c` | runs the S3 detector + beat cutter on `adc.bin` |

Also used: `../generator/export_analog.py` and `../node_fw/tools/serial_log.py`.

## Hardware run (Windows, C5 = COM9, S3 = COM7)

```powershell
# 1. export the record (venv)
cd generator
python export_analog.py --record 100            # -> analog_image\ecg_record.bin, annotations.csv

# 2. C5 player (ESP-IDF terminal)
cd ..\analog_fw\player
idf.py set-target esp32c5
idf.py menuconfig                                # optional: Mode C player -> output PWM / MCP4725
idf.py -p COM9 build flash
parttool.py --port COM9 write_partition --partition-name ecgdata --input ..\..\generator\analog_image\ecg_record.bin

# 3. S3 sampler
cd ..\sampler
idf.py set-target esp32s3
idf.py -p COM7 build flash monitor               # keys: w raw on/off, b beats on/off, r reset stats, s status

# 4. pass check (venv, both monitors closed)
cd ..\tools
python ..\..\node_fw\tools\serial_log.py --hub COM7 --node COM9 --duration 1830 --prefix pass_
python mode_c_check.py --log pass_hub_log.txt --annotations ..\..\generator\analog_image\annotations.csv --record 100 --figs figs
```

## Analog chain (values)

C5 PWM -> 1.6 kOhm / 1 uF -> 16 kOhm / 100 nF (two ~99.5 Hz low-pass stages)
-> 10 uF coupling -> 100 kOhm / 120 Ohm divider (1/834) -> AD8232 LA.
RA and RL go to a 1.65 V bias (2 x 100 kOhm + 10 uF). AD8232 OUTPUT -> S3 GPIO4.
Export scale 600 codes per mV: 1 mV in the record = 0.58 mV at the electrodes,
which keeps the AD8232 output inside about 1.1-2.3 V. Share GND across all three boards.

## No hardware? Simulate the chain

```bash
cd generator
python export_analog.py --synthetic --pvc 0.1 --minutes 10 --out analog_sim
cd ../analog_fw/tools
python simulate_chain.py --image ../../generator/analog_sim/ecg_record.bin --out sim
cd ../test
gcc -std=c11 -O2 -I../components/ecg_dsp -I../../generator host_test.c \
    ../components/ecg_dsp/pan_tompkins.c ../components/ecg_dsp/beat_seg.c -lm -o host_test
./host_test ../tools/sim/adc.bin > ../tools/sim/host_log.txt
cd ../tools
cat sim/truth_log.txt sim/host_log.txt > sim/full_log.txt
python mode_c_check.py --log sim/full_log.txt --annotations ../../generator/analog_sim/annotations.csv --figs sim/figs
```

On the 10-minute synthetic record (672 N + 60 V) this gives Se = +P = 100 %, with
R-peak timing within about 8 ms (p95).

## Status

Simulated end to end and compiled (player in PWM and MCP4725 modes, sampler).
**Not yet run on real hardware**: expect to tune wiring and possibly `--codes-per-mv`.
