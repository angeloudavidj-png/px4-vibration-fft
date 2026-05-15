# Drone Vibration FFT Analysis

A frequency domain diagnostic pipeline for multirotor IMU data. Built as a portfolio piece demonstrating end-to-end PX4 vibration analysis, from raw `.ulg` log through PSD, peak classification, and diagnostic verdict.

## What this does

Takes raw 3-axis accelerometer time series, either from a PX4 ULog `.ulg` file or from a controlled synthetic capture, and produces:

1. PSD with annotated motor 1P, blade-pass NP, and harmonic peaks
2. Time-frequency spectrogram
3. Peak classification: synchronous (rotor) versus non-synchronous (bearing / structural)
4. Diagnostic verdict with recommended actions

## Headline results

| Scenario                                    | Recovered 1P | Recovered blade-pass | Broadband RMS | Verdict                                    |
|---------------------------------------------|-------------:|---------------------:|--------------:|--------------------------------------------|
| Synthetic nominal hover (Alta X class)      | 74.22 Hz     | 150.15 Hz            | 1.35 m/s²     | Clean                                      |
| Synthetic fault hover (Alta X class)        | 74.22 Hz     | 150.15 Hz            | 1.45 m/s²     | Rotor imbalance + bearing race defect      |
| Real PX4 log, Capsule Quad 200 mm           | 99.12 Hz     | 195.31 Hz            | 9.98 m/s²     | Clean rotor signature, no fault flagged    |

The synthetic fault case correctly recovers:
- A doubled 1P amplitude (rotor imbalance signature)
- A new non-synchronous 212 Hz peak (bearing race defect)
- Amplitude-modulation sidebands at 138 and 286 Hz (212 ± shaft frequency)

The real-log row uses `sensor_accel_fifo` from a public PX4 flight ([review.px4.io log 416d124c](https://review.px4.io/plot_app?log=416d124c-59c5-4d29-983a-b0c5cdf95b3a), 320.9 s, 4 kHz native rate). The classifier recovers motor 1P, blade-pass 2P, and a 4P harmonic at 396 Hz with a 2P / 1P ratio of 1.97 (within 1.5% of the theoretical 2.0). See `report/report.md` Section 4.5 for the full real-data validation, including the loader changes and pipeline gotchas surfaced.

## Quick start

```bash
pip install pyulog numpy scipy matplotlib pandas
cd src
python3 main.py
```

Outputs land in `figures/` and `report/`.

## Reproducing the real-log scenario

The 148 MB PX4 ULog used in the real-log validation is not stored in this repo. Pull it once into `data/` before running:

```bash
mkdir -p data
curl -fSL -o data/capsule_quad_416d124c.ulg \
  https://cdn.logs.px4.io/416d124c-59c5-4d29-983a-b0c5cdf95b3a.ulg
```

The expected SHA256 is `sha256sum data/capsule_quad_416d124c.ulg` after download (matches the file on `cdn.logs.px4.io` as of 2026-05-15). The log's review page is at [review.px4.io/plot_app?log=416d124c](https://review.px4.io/plot_app?log=416d124c-59c5-4d29-983a-b0c5cdf95b3a).

If you skip this step, `python3 main.py` will still run scenarios 1 and 2 (the synthetic ones); scenario 3 raises `FileNotFoundError`.

## Project structure

```
drone_fft/
├── README.md                    you are here
├── src/
│   ├── log_loader.py            ULog parser + synthetic flight generator
│   ├── fft_analysis.py          PSD, STFT, peak detection, classification
│   ├── plots.py                 publication-quality figure generation
│   └── main.py                  end-to-end driver
├── figures/
│   ├── 01_timeseries.png        windowed body-frame acceleration
│   ├── 02_psd_nominal.png       nominal PSD with peak classifications
│   ├── 03_spectrogram_z_nominal.png
│   ├── 04_psd_fault.png         fault PSD with bearing defect and sidebands
│   ├── 05_spectrogram_x_fault.png
│   └── 06_psd_comparison.png    side-by-side nominal vs. fault
└── report/
    ├── report.md                full technical writeup
    ├── talking_points.md        recruiter conversation prep
    ├── peak_table_nominal.txt
    ├── peak_table_fault.txt
    └── analysis_summary.json
```

## How to run on a real PX4 log

In `src/main.py`, swap the synthetic call for the loader:

```python
from log_loader import load_ulg
fd = load_ulg("path/to/your_flight.ulg")
```

The rest of the pipeline is unchanged.

## Honest caveats

This is a portfolio demonstration, not flight-cleared software. The synthetic flight is modeled on a Freefly Alta X octorotor at hover, with parameters that are realistic order-of-magnitude estimates, not measurements. The synthetic path exists because it lets us inject known fault signatures and verify the classifier recovers them; the real PX4 log path validates that the same chain works on flight data with real sensor noise and FIFO gaps. Section 4.5 of the report documents what surfaced from real data, including the fact that the default PX4 logging profile is not vibration-grade.

See `report/report.md` Section 7 for the full list of limitations and the natural follow-on extensions.
