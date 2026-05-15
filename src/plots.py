"""
plots.py
========
Publication quality plots for the vibration analysis pipeline.

All figures use a consistent dark on light style suitable for embedding in
reports and slide decks. Saves to PNG at 200 dpi.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# Consistent styling
mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 1.1,
})

AXIS_COLORS = ["#1E4F77", "#C84A2E", "#2E7D32"]  # x, y, z
AXIS_LABELS = ["a_x", "a_y", "a_z"]


def plot_time_series(t, accel, out_path: str, t_window=(0.0, 1.0),
                      title="Body frame acceleration (windowed)"):
    """Time series plot, windowed for clarity."""
    mask = (t >= t_window[0]) & (t <= t_window[1])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i in range(3):
        ax.plot(t[mask], accel[mask, i] - np.mean(accel[mask, i]),
                color=AXIS_COLORS[i], label=AXIS_LABELS[i], alpha=0.9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration, DC removed (m/s$^2$)")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_psd(spec, peaks, out_path: str,
              f_min=5.0, f_max=400.0,
              title="Power spectral density with peak classification"):
    """PSD on log y with annotated peak frequencies."""
    f = spec.f
    band = (f >= f_min) & (f <= f_max)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i in range(3):
        ax.semilogy(f[band], spec.psd[band, i] + 1e-12,
                    color=AXIS_COLORS[i], label=AXIS_LABELS[i], alpha=0.85)

    # Annotate top peaks. Cluster peaks within 4 Hz so blade-pass clones
    # (e.g., 150 and 152 Hz from per motor RPM jitter) share one label.
    # Filter to peaks at least 5% of the largest amplitude so we don't
    # label noise floor wiggles.
    if peaks:
        amp_threshold = 0.05 * max(p.amplitude for p in peaks)
        significant = [p for p in peaks if p.amplitude >= amp_threshold]
    else:
        significant = []
    top = sorted(significant, key=lambda p: p.amplitude, reverse=True)
    clusters: list[dict] = []
    for p in top:
        placed = False
        for c in clusters:
            if abs(p.freq_hz - c["f_center"]) < 4.0:
                c["members"].append(p)
                # Recenter on max amp member
                c["f_center"] = max(c["members"], key=lambda x: x.amplitude).freq_hz
                placed = True
                break
        if not placed:
            clusters.append({"f_center": p.freq_hz, "members": [p]})
        if len(clusters) >= 6:
            break

    # Stagger annotation heights to prevent overlap. Sort clusters by
    # frequency so adjacent labels get alternating high / low y positions.
    clusters_by_f = sorted(clusters, key=lambda c: c["f_center"])
    # Three tier stagger: most labels go low (8x), every other goes high
    # (40x), and clusters close to a high neighbor get pushed to extra-high
    # (110x) to avoid collisions.
    last_label_x = -1e9
    last_high = False
    for i, c in enumerate(clusters_by_f):
        rep = max(c["members"], key=lambda p: p.amplitude)
        idx = np.argmin(np.abs(f - rep.freq_hz))
        y = spec.psd[idx, rep.axis] + 1e-12
        color = AXIS_COLORS[rep.axis]
        label_short = rep.classification.split("(")[0].strip()
        if len(label_short) > 22:
            label_short = label_short[:22]

        # Choose y multiplier
        too_close = (rep.freq_hz - last_label_x) < 25.0  # Hz
        if too_close and not last_high:
            y_mult = 90.0
            last_high = True
        elif too_close and last_high:
            y_mult = 6.0
            last_high = False
        else:
            y_mult = 6.0
            last_high = False
        last_label_x = rep.freq_hz

        ax.annotate(f"{rep.freq_hz:.0f} Hz\n{label_short}",
                    xy=(rep.freq_hz, y),
                    xytext=(rep.freq_hz, y * y_mult),
                    fontsize=8.5, ha="center",
                    color=color,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec=color, lw=0.6, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.7,
                                    alpha=0.7))

    ax.set_xlim(f_min, f_max)
    # Leave headroom above the loudest peak for annotation boxes
    ymin = max(1e-6, np.percentile(spec.psd[band, :], 5) * 0.5)
    ymax = spec.psd[band, :].max() * 250.0
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD ((m/s$^2$)$^2$/Hz)")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=3, frameon=False)
    ax.grid(True, which="both", alpha=0.25, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_spectrogram(sgram, axis: int, out_path: str,
                      f_max=400.0,
                      title=None):
    """Spectrogram for a single axis."""
    if title is None:
        title = f"Spectrogram, {AXIS_LABELS[axis]}"
    f, t, S = sgram.f, sgram.t, sgram.Sxx[..., axis]
    fmask = f <= f_max

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    # dB scale, floor at -60 dB below max for readability
    S_db = 20 * np.log10(S[fmask, :] + 1e-10)
    vmax = np.nanmax(S_db)
    vmin = vmax - 50.0
    im = ax.pcolormesh(t, f[fmask], S_db, shading="auto",
                       cmap="magma", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("Magnitude (dB)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_psd(spec_clean, spec_fault, out_path: str,
                         f_min=5.0, f_max=400.0,
                         title="PSD comparison: nominal vs. fault scenario"):
    """Overlay two PSDs (e.g., nominal vs. bearing defect) on z axis."""
    f = spec_clean.f
    band = (f >= f_min) & (f <= f_max)

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True)
    for i in range(3):
        ax = axes[i]
        ax.semilogy(f[band], spec_clean.psd[band, i] + 1e-12,
                    color="#1E4F77", label="Nominal", alpha=0.9)
        ax.semilogy(f[band], spec_fault.psd[band, i] + 1e-12,
                    color="#C84A2E", label="With fault", alpha=0.9)
        ax.set_ylabel(f"PSD {AXIS_LABELS[i]}\n((m/s$^2$)$^2$/Hz)")
        ax.grid(True, which="both", alpha=0.25, ls="--")
        if i == 0:
            ax.legend(loc="upper right", frameon=False)
            ax.set_title(title)
    axes[-1].set_xlabel("Frequency (Hz)")
    axes[-1].set_xlim(f_min, f_max)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
