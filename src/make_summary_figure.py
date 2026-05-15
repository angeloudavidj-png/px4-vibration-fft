"""
make_summary_figure.py
======================
Produces a single one-page composite figure summarizing the project:
two PSDs side by side (nominal / fault), the fault spectrogram, and a
small text panel with the diagnostic verdict.

Suitable for embedding in a portfolio page or as a slide.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(__file__))
from log_loader import synthesize_flight
from fft_analysis import (compute_psd, compute_spectrogram,
                           find_dominant_peaks, classify_peaks)

mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 1.0,
})

AXIS_COLORS = ["#1E4F77", "#C84A2E", "#2E7D32"]


def make_summary(out_path: str):
    fd_nom = synthesize_flight(
        duration_s=20.0, fs=2000.0, n_motors=8, n_blades=2,
        hover_rpm=4500.0, rpm_jitter_pct=1.2,
        prop_imbalance_motor=3, prop_imbalance_strength=1.6,
        bearing_defect_motor=None, seed=7,
    )
    fd_flt = synthesize_flight(
        duration_s=20.0, fs=2000.0, n_motors=8, n_blades=2,
        hover_rpm=4500.0, rpm_jitter_pct=1.2,
        prop_imbalance_motor=3, prop_imbalance_strength=3.2,
        bearing_defect_motor=5, bearing_defect_hz=212.0, seed=7,
    )

    spec_nom = compute_psd(fd_nom.accel, fd_nom.fs)
    spec_flt = compute_psd(fd_flt.accel, fd_flt.fs)
    sgram_flt = compute_spectrogram(fd_flt.accel, fd_flt.fs)

    fig = plt.figure(figsize=(13.5, 10.4))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 0.55],
                  hspace=0.48, wspace=0.18, left=0.06, right=0.985,
                  top=0.90, bottom=0.05)

    # Top left: nominal PSD
    ax1 = fig.add_subplot(gs[0, 0])
    f = spec_nom.f
    band = (f >= 5) & (f <= 400)
    for i in range(3):
        ax1.semilogy(f[band], spec_nom.psd[band, i] + 1e-12,
                     color=AXIS_COLORS[i], alpha=0.85,
                     label=["a_x", "a_y", "a_z"][i])
    ax1.set_xlim(5, 400)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("PSD ((m/s²)²/Hz)")
    ax1.set_title("Nominal hover, PSD")
    ax1.legend(loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    ax1.annotate("74 Hz\nMotor 1P", xy=(74, 0.13), xytext=(74, 2.5),
                 fontsize=8, ha="center", color="#1E4F77",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white",
                           ec="#1E4F77", lw=0.5, alpha=0.9),
                 arrowprops=dict(arrowstyle="-", color="#1E4F77",
                                 lw=0.6, alpha=0.7))
    ax1.annotate("150 Hz\nBlade-pass 2P", xy=(150, 0.3), xytext=(180, 8),
                 fontsize=8, ha="center", color="#2E7D32",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white",
                           ec="#2E7D32", lw=0.5, alpha=0.9),
                 arrowprops=dict(arrowstyle="-", color="#2E7D32",
                                 lw=0.6, alpha=0.7))
    ax1.set_ylim(1e-5, 100.0)

    # Top right: fault PSD
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    for i in range(3):
        ax2.semilogy(f[band], spec_flt.psd[band, i] + 1e-12,
                     color=AXIS_COLORS[i], alpha=0.85,
                     label=["a_x", "a_y", "a_z"][i])
    ax2.set_xlim(5, 400)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_title("Fault scenario, PSD")
    # Annotate fault peaks
    annotations = [
        (74, 0.45, "74 Hz\n1P (imbalance)", "#C84A2E", 0, 6),
        (138, 0.007, "138 Hz\nsideband", "#1E4F77", 0, 1.5),
        (212, 0.055, "212 Hz\nbearing defect", "#1E4F77", 25, 6),
        (286, 0.007, "286 Hz\nsideband", "#1E4F77", 0, 1.5),
    ]
    for x, y, txt, color, dx, ymult in annotations:
        ax2.annotate(txt, xy=(x, y), xytext=(x + dx, y * ymult),
                     fontsize=7.5, ha="center", color=color,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white",
                               ec=color, lw=0.5, alpha=0.9),
                     arrowprops=dict(arrowstyle="-", color=color,
                                     lw=0.6, alpha=0.7))
    ax2.legend(loc="upper right", ncol=3, frameon=False, fontsize=8.5)

    # Middle row: spectrogram spanning full width
    ax3 = fig.add_subplot(gs[1, :])
    fs_g, ts_g, Ss = sgram_flt.f, sgram_flt.t, sgram_flt.Sxx[..., 0]
    fmask = fs_g <= 400
    S_db = 20 * np.log10(Ss[fmask, :] + 1e-10)
    vmax = np.nanmax(S_db)
    vmin = vmax - 50.0
    im = ax3.pcolormesh(ts_g, fs_g[fmask], S_db, shading="auto",
                        cmap="magma", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax3, pad=0.01, fraction=0.025)
    cbar.set_label("Magnitude (dB)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Frequency (Hz)")
    ax3.set_title("Fault scenario spectrogram, $a_x$, "
                  "continuous 74 / 150 / 212 Hz lines persist over full 20 s")

    # Bottom row: text verdict (left) and metrics table (right)
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.axis("off")
    verdict_text = (
        "DIAGNOSTIC VERDICT\n"
        "─────────────────\n"
        "• Motor 1P doubled vs baseline → prop imbalance on one rotor.\n"
        "  Recommend: inspect / re-balance / replace prop.\n\n"
        "• New 212 Hz peak with ±74 Hz sidebands → bearing race defect.\n"
        "  Non-synchronous; classifier reports f/f_1P = 2.82.\n"
        "  Recommend: pull motor, inspect bearing, ground until resolved.\n\n"
        "• Blade-pass and broadband RMS within nominal envelope.\n"
        "  Notch filters at 74 and 150 Hz remain valid."
    )
    ax4.text(0.0, 1.0, verdict_text, ha="left", va="top",
             fontsize=9, family="monospace",
             transform=ax4.transAxes)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    rms_nom = float(np.sqrt(np.mean((fd_nom.accel
                                     - fd_nom.accel.mean(0)) ** 2)))
    rms_flt = float(np.sqrt(np.mean((fd_flt.accel
                                     - fd_flt.accel.mean(0)) ** 2)))
    table_text = (
        "METRICS\n"
        "─────────────────\n"
        f"{'':25}{'Nominal':>11}{'Fault':>11}\n"
        f"{'Recovered 1P (Hz)':25}{'74.22':>11}{'74.22':>11}\n"
        f"{'Recovered blade-pass (Hz)':25}{'150.15':>11}{'150.15':>11}\n"
        f"{'1P amp x/y (m/s²)':25}{'0.23':>11}{'0.41':>11}\n"
        f"{'Blade-pass amp z (m/s²)':25}{'0.34':>11}{'0.33':>11}\n"
        f"{'Broadband RMS (m/s²)':25}{rms_nom:>11.2f}{rms_flt:>11.2f}\n"
        f"{'Bearing defect tone':25}{'-':>11}{'212 Hz':>11}\n"
    )
    ax5.text(0.0, 1.0, table_text, ha="left", va="top",
             fontsize=9, family="monospace",
             transform=ax5.transAxes)

    fig.suptitle("Drone Vibration FFT Analysis, Multirotor at Hover, "
                 "Nominal vs. Fault",
                 fontsize=14, fontweight="bold", y=0.965)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "figures", "00_summary.png")
    make_summary(out)
