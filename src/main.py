"""
main.py
=======
End to end vibration analysis driver.

Generates three scenarios:
    1. Nominal hover (one mild prop imbalance, no bearing defect)
    2. Fault hover (same imbalance + injected bearing defect on motor 5)
    3. Real PX4 flight log (Capsule Quad 200mm, high rate sensor_accel_fifo)

Produces:
    figures/01_timeseries.png
    figures/02_psd_nominal.png
    figures/03_spectrogram_z_nominal.png
    figures/04_psd_fault.png
    figures/05_spectrogram_x_fault.png
    figures/06_psd_comparison.png
    figures/07_timeseries_real.png
    figures/08_psd_real.png
    figures/09_spectrogram_real.png
    report/peak_table_nominal.txt
    report/peak_table_fault.txt
    report/peak_table_real.txt
    report/analysis_summary.json
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from log_loader import synthesize_flight, load_ulg, FlightData
from fft_analysis import (compute_psd, compute_spectrogram,
                           find_dominant_peaks, classify_peaks,
                           summarize_peaks)
from plots import (plot_time_series, plot_psd, plot_spectrogram,
                    plot_comparison_psd)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures")
REPORT_DIR = os.path.join(ROOT, "report")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

REAL_LOG_FILENAME = "capsule_quad_416d124c.ulg"
REAL_LOG_REVIEW_URL = ("https://review.px4.io/plot_app"
                       "?log=416d124c-59c5-4d29-983a-b0c5cdf95b3a")


def analyze(fd: FlightData, label: str,
            expected_rotor_hz_range: tuple[float, float] = (50.0, 100.0),
            tolerance_pct: float = 3.5) -> tuple:
    """
    Run the full pipeline on a single flight capture.

    Parameters
    ----------
    fd : FlightData
        Capture to analyze (synthetic or real).
    label : str
        Short identifier for the scenario, written into the summary JSON.
    expected_rotor_hz_range : tuple of float
        Lower and upper bound on the motor 1P fundamental in Hz. Picks up
        airframe specific RPM bands (50 to 100 Hz for large multirotors at
        hover, 80 to 130 Hz for the Capsule Quad 200 mm).
    tolerance_pct : float
        Harmonic match tolerance forwarded to classify_peaks.

    Returns
    -------
    tuple
        (summary_dict, Spectrum, Spectrogram, peaks)
    """
    spec = compute_psd(fd.accel, fd.fs, nperseg=8192)
    sgram = compute_spectrogram(fd.accel, fd.fs, nperseg=2048)
    peaks = find_dominant_peaks(spec, f_min=5.0, f_max=800.0,
                                 prominence_db=8.0)
    peaks = classify_peaks(
        peaks,
        expected_rotor_hz_range=expected_rotor_hz_range,
        n_blades=fd.meta.get("n_blades", 2),
        tolerance_pct=tolerance_pct,
    )

    # Prefer ground truth RPM if the capture carries it (synthetic). On real
    # logs that field is absent, so fall back to the classifier output.
    rpm_per_motor = fd.meta.get("rpm_per_motor")
    if rpm_per_motor is not None:
        mean_motor_hz = float(np.mean(rpm_per_motor) / 60.0)
        expected_bp_hz = float(fd.meta.get("blade_pass_order", 2)
                               * mean_motor_hz)
    else:
        one_p_freqs = [p.freq_hz for p in peaks
                       if p.classification.startswith("Motor 1P")]
        bp_freqs = [p.freq_hz for p in peaks
                    if p.classification.startswith("Blade-pass")]
        mean_motor_hz = float(np.median(one_p_freqs)) if one_p_freqs else None
        expected_bp_hz = float(np.median(bp_freqs)) if bp_freqs else None

    summary = {
        "label": label,
        "fs_hz": fd.fs,
        "duration_s": float(fd.t[-1]),
        "broadband_rms_m_s2": spec.rms_band,
        "mean_motor_hz": mean_motor_hz,
        "expected_blade_pass_hz": expected_bp_hz,
        "top_peaks": [
            {
                "freq_hz": round(p.freq_hz, 2),
                "amp_m_s2": round(p.amplitude, 4),
                "axis": ["x", "y", "z"][p.axis],
                "classification": p.classification,
                "notes": p.notes,
            }
            for p in sorted(peaks, key=lambda x: x.amplitude,
                            reverse=True)[:12]
        ],
        "meta": {k: v for k, v in fd.meta.items()
                 if k not in ("rpm_per_motor",)},
    }
    return summary, spec, sgram, peaks


def main():
    # -------- Scenario 1: Nominal --------
    fd_nom = synthesize_flight(
        duration_s=20.0,
        fs=2000.0,
        n_motors=8,
        n_blades=2,
        hover_rpm=4500.0,
        rpm_jitter_pct=1.2,
        prop_imbalance_motor=3,
        prop_imbalance_strength=1.6,   # mild, within normal trim band
        bearing_defect_motor=None,
        seed=7,
    )
    summary_nom, spec_nom, sgram_nom, peaks_nom = analyze(fd_nom, "nominal")

    plot_time_series(fd_nom.t, fd_nom.accel,
                     os.path.join(FIG_DIR, "01_timeseries.png"),
                     t_window=(0.0, 0.6),
                     title="Nominal hover, 600 ms window, DC removed")
    plot_psd(spec_nom, peaks_nom,
             os.path.join(FIG_DIR, "02_psd_nominal.png"),
             f_min=5.0, f_max=400.0,
             title="Nominal hover, PSD (Welch, Hann, 4 s segments)")
    plot_spectrogram(sgram_nom, axis=2,
                     out_path=os.path.join(FIG_DIR,
                                            "03_spectrogram_z_nominal.png"),
                     f_max=400.0,
                     title="Nominal hover spectrogram, $a_z$")

    with open(os.path.join(REPORT_DIR, "peak_table_nominal.txt"), "w") as f:
        f.write("NOMINAL SCENARIO, top peaks\n")
        f.write("=" * 60 + "\n")
        f.write(summarize_peaks(peaks_nom, top_n=12))
        f.write("\n")

    # -------- Scenario 2: Fault (bearing defect + heavier imbalance) --------
    fd_fault = synthesize_flight(
        duration_s=20.0,
        fs=2000.0,
        n_motors=8,
        n_blades=2,
        hover_rpm=4500.0,
        rpm_jitter_pct=1.2,
        prop_imbalance_motor=3,
        prop_imbalance_strength=3.2,   # elevated, suggests prop nick
        bearing_defect_motor=5,
        bearing_defect_hz=212.0,       # arbitrary non synchronous
        seed=7,
    )
    summary_fault, spec_fault, sgram_fault, peaks_fault = analyze(
        fd_fault, "fault")

    plot_psd(spec_fault, peaks_fault,
             os.path.join(FIG_DIR, "04_psd_fault.png"),
             f_min=5.0, f_max=400.0,
             title="Fault scenario, PSD with prop imbalance and bearing defect")
    plot_spectrogram(sgram_fault, axis=0,
                     out_path=os.path.join(FIG_DIR,
                                            "05_spectrogram_x_fault.png"),
                     f_max=400.0,
                     title="Fault scenario spectrogram, $a_x$")
    plot_comparison_psd(spec_nom, spec_fault,
                         os.path.join(FIG_DIR, "06_psd_comparison.png"),
                         f_min=5.0, f_max=400.0,
                         title="PSD overlay, nominal (blue) vs. fault (red)")

    with open(os.path.join(REPORT_DIR, "peak_table_fault.txt"), "w") as f:
        f.write("FAULT SCENARIO, top peaks\n")
        f.write("=" * 60 + "\n")
        f.write(summarize_peaks(peaks_fault, top_n=12))
        f.write("\n")

    # -------- Scenario 3: Real PX4 log (Capsule Quad 200 mm) --------
    real_path = os.path.join(DATA_DIR, REAL_LOG_FILENAME)
    fd_real = load_ulg(real_path)
    fd_real.meta["n_blades"] = 2  # 2 blade props on this 200 mm airframe
    fd_real.meta["airframe"] = "Capsule Quad 200 mm (PX4 review log)"
    fd_real.meta["log_review_url"] = REAL_LOG_REVIEW_URL

    # 200 mm quad with small props sits at higher RPM than the synthetic
    # octorotor, so widen the rotor 1P search band accordingly. 5000 to
    # 7800 RPM hover lands the fundamental at roughly 80 to 130 Hz.
    summary_real, spec_real, sgram_real, peaks_real = analyze(
        fd_real, "real_capsule_quad_200mm",
        expected_rotor_hz_range=(80.0, 130.0),
    )

    # Pick the loudest axis for the spectrogram (often x or y for a quad,
    # since blade pass projects onto z but motor 1P imbalance dominates the
    # in plane axes).
    df_real = spec_real.f[1] - spec_real.f[0]
    axis_power = (spec_real.psd.sum(axis=0) * df_real)
    loudest_axis = int(np.argmax(axis_power))
    axis_label = ["x", "y", "z"][loudest_axis]

    # Time series window: centred 600 ms inside the log to mirror the
    # synthetic 600 ms snapshot.
    t_mid = float(fd_real.t[-1]) / 2.0
    t_window = (t_mid, t_mid + 0.6)

    plot_time_series(fd_real.t, fd_real.accel,
                     os.path.join(FIG_DIR, "07_timeseries_real.png"),
                     t_window=t_window,
                     title=("Capsule Quad 200 mm real flight, 600 ms window, "
                            "DC removed"))
    plot_psd(spec_real, peaks_real,
             os.path.join(FIG_DIR, "08_psd_real.png"),
             f_min=5.0, f_max=600.0,
             title=("Capsule Quad 200 mm real flight, PSD "
                    "(Welch, Hann, 4 s segments)"))
    plot_spectrogram(sgram_real, axis=loudest_axis,
                     out_path=os.path.join(FIG_DIR,
                                            "09_spectrogram_real.png"),
                     f_max=600.0,
                     title=(f"Capsule Quad 200 mm real flight spectrogram, "
                            f"$a_{axis_label}$"))

    with open(os.path.join(REPORT_DIR, "peak_table_real.txt"), "w") as f:
        f.write("REAL PX4 LOG (CAPSULE QUAD 200 mm), top peaks\n")
        f.write("Source: " + REAL_LOG_REVIEW_URL + "\n")
        f.write("=" * 60 + "\n")
        f.write(summarize_peaks(peaks_real, top_n=12))
        f.write("\n")

    # -------- JSON summary --------
    out_json = {
        "nominal": summary_nom,
        "fault": summary_fault,
        "real": summary_real,
    }
    with open(os.path.join(REPORT_DIR, "analysis_summary.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    # -------- Console summary --------
    print("=" * 72)
    print("Drone Vibration FFT Analysis, complete")
    print("=" * 72)
    print(f"\nNominal scenario:")
    print(f"  fs = {summary_nom['fs_hz']:.0f} Hz, duration = "
          f"{summary_nom['duration_s']:.1f} s")
    print(f"  Mean motor 1P     : {summary_nom['mean_motor_hz']:.2f} Hz")
    print(f"  Expected blade-pass: {summary_nom['expected_blade_pass_hz']:.2f} Hz")
    print(f"  Broadband RMS     : {summary_nom['broadband_rms_m_s2']:.3f} m/s^2")
    print("\n  Top 6 peaks:")
    for p in summary_nom["top_peaks"][:6]:
        print(f"    {p['freq_hz']:>7.2f} Hz  {p['amp_m_s2']:.3f} m/s^2  "
              f"({p['axis']})  {p['classification']}")

    print(f"\nFault scenario:")
    print(f"  Broadband RMS     : {summary_fault['broadband_rms_m_s2']:.3f} "
          f"m/s^2")
    print(f"  RMS increase vs nominal: "
          f"{100*(summary_fault['broadband_rms_m_s2']/summary_nom['broadband_rms_m_s2']-1):+.1f} %")
    print("\n  Top 6 peaks:")
    for p in summary_fault["top_peaks"][:6]:
        print(f"    {p['freq_hz']:>7.2f} Hz  {p['amp_m_s2']:.3f} m/s^2  "
              f"({p['axis']})  {p['classification']}")

    print(f"\nReal PX4 log scenario ({fd_real.meta.get('airframe')}):")
    print(f"  fs = {summary_real['fs_hz']:.0f} Hz, duration = "
          f"{summary_real['duration_s']:.1f} s")
    mh = summary_real['mean_motor_hz']
    bh = summary_real['expected_blade_pass_hz']
    print(f"  Recovered motor 1P : "
          f"{mh:.2f} Hz" if mh is not None else "  Recovered motor 1P : n/a")
    print(f"  Recovered blade-pass: "
          f"{bh:.2f} Hz" if bh is not None else "  Recovered blade-pass: n/a")
    print(f"  Broadband RMS     : {summary_real['broadband_rms_m_s2']:.3f} m/s^2")
    print(f"  Loudest axis      : {axis_label}")
    print("\n  Top 6 peaks:")
    for p in summary_real["top_peaks"][:6]:
        print(f"    {p['freq_hz']:>7.2f} Hz  {p['amp_m_s2']:.3f} m/s^2  "
              f"({p['axis']})  {p['classification']}")

    print(f"\nFigures written to: {FIG_DIR}")
    print(f"Tables / JSON written to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
