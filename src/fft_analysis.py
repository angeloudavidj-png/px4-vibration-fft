"""
fft_analysis.py
===============
Frequency domain analysis for multirotor vibration captures.

Implements:
    * PSD via Welch's method (variance reduced single sided spectrum)
    * STFT spectrogram for time frequency evolution
    * Harmonic aware peak detector that classifies peaks by physical origin

Conventions:
    * All amplitudes are in (m/s^2)^2 / Hz for PSD, m/s^2 RMS for narrowband.
    * DC component is removed before transforming so the gravity bias on z
      does not dominate.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch, stft, find_peaks
from dataclasses import dataclass


@dataclass
class Spectrum:
    f: np.ndarray             # frequency bins, Hz
    psd: np.ndarray           # power spectral density per axis, shape (M, 3)
    rms_band: float           # broadband RMS across analysis band


@dataclass
class Spectrogram:
    f: np.ndarray             # frequency bins
    t: np.ndarray             # time slices
    Sxx: np.ndarray           # magnitude, shape (F, T, 3)


@dataclass
class Peak:
    freq_hz: float
    amplitude: float          # narrowband RMS m/s^2
    axis: int                 # 0=x, 1=y, 2=z
    classification: str       # human readable label
    notes: str                # supporting reasoning


# ---------------------------------------------------------------------------
# Spectral estimation
# ---------------------------------------------------------------------------

def compute_psd(accel: np.ndarray, fs: float,
                nperseg: int = 8192,
                noverlap: int | None = None,
                window: str = "hann",
                detrend: str = "constant") -> Spectrum:
    """
    Welch PSD across all three accel axes.

    Detrending removes the per segment mean which kills the gravity bias on
    z. Hann window plus 50% overlap is the standard low bias choice.
    """
    if noverlap is None:
        noverlap = nperseg // 2

    # Remove the DC (gravity) bias before spectral estimation
    a = accel - np.mean(accel, axis=0, keepdims=True)

    psd_axes = []
    for ax in range(3):
        f, pxx = welch(a[:, ax], fs=fs, window=window,
                       nperseg=min(nperseg, len(a)),
                       noverlap=noverlap, detrend=detrend,
                       scaling="density")
        psd_axes.append(pxx)
    psd = np.column_stack(psd_axes)

    # Broadband RMS via Parseval (integrate PSD over freq)
    df = f[1] - f[0]
    rms_band = float(np.sqrt(np.sum(psd) * df))

    return Spectrum(f=f, psd=psd, rms_band=rms_band)


def compute_spectrogram(accel: np.ndarray, fs: float,
                         nperseg: int = 2048,
                         noverlap: int | None = None) -> Spectrogram:
    """
    Magnitude STFT for time frequency visualization.
    """
    if noverlap is None:
        noverlap = nperseg // 2

    a = accel - np.mean(accel, axis=0, keepdims=True)

    Sxx_list = []
    for ax in range(3):
        f, t, Z = stft(a[:, ax], fs=fs, window="hann",
                       nperseg=nperseg, noverlap=noverlap,
                       detrend="constant", padded=False, boundary=None)
        Sxx_list.append(np.abs(Z))
    Sxx = np.stack(Sxx_list, axis=-1)  # (F, T, 3)
    return Spectrogram(f=f, t=t, Sxx=Sxx)


# ---------------------------------------------------------------------------
# Peak identification
# ---------------------------------------------------------------------------

def _psd_to_narrowband_rms(psd_value: float, df: float) -> float:
    """
    Convert a PSD peak value to a narrowband RMS estimate.
    For a discrete sinusoid, RMS_narrowband ~ sqrt(psd_peak * ENBW * df).
    For a Hann window ENBW ~ 1.5. We fold that constant into the conversion.
    """
    enbw = 1.5
    return float(np.sqrt(max(psd_value, 0.0) * enbw * df))


def find_dominant_peaks(spec: Spectrum, f_min: float = 5.0,
                         f_max: float = 800.0,
                         prominence_db: float = 8.0,
                         max_peaks_per_axis: int = 8) -> list[Peak]:
    """
    Locate the most prominent peaks per axis within the analysis band.
    """
    f = spec.f
    band = (f >= f_min) & (f <= f_max)
    df = f[1] - f[0]

    peaks_out: list[Peak] = []
    for ax in range(3):
        psd = spec.psd[:, ax]
        psd_db = 10.0 * np.log10(psd + 1e-30)
        # Find peaks within band
        idx, props = find_peaks(psd_db[band], prominence=prominence_db,
                                distance=int(2.0 / df))  # 2 Hz min separation
        # Map back to full index range
        idx_full = np.where(band)[0][idx]
        prominences = props["prominences"]
        order = np.argsort(prominences)[::-1][:max_peaks_per_axis]
        for j in order:
            i = idx_full[j]
            peaks_out.append(Peak(
                freq_hz=float(f[i]),
                amplitude=_psd_to_narrowband_rms(psd[i], df),
                axis=ax,
                classification="unclassified",
                notes=f"prominence {prominences[j]:.1f} dB",
            ))
    return peaks_out


def classify_peaks(peaks: list[Peak],
                    expected_rotor_hz_range: tuple[float, float] = (50.0, 100.0),
                    n_blades: int = 2,
                    tolerance_pct: float = 3.0) -> list[Peak]:
    """
    Classify peaks against expected multirotor signatures.

    Strategy:
        1. Find the strongest cluster in the rotor 1P band on z (blade pass
           dominates z, so 2P is usually loudest; we infer 1P from it).
        2. Tag harmonics 1P / NP / 3P / 4P within tolerance.
        3. Anything outside synchronous orders gets flagged for further
           inspection (likely bearing or structural).
    """
    if not peaks:
        return peaks

    # Step 1: identify the blade pass frequency. Look at z axis peaks first,
    # in the expected range scaled by n_blades.
    bp_lo = expected_rotor_hz_range[0] * n_blades
    bp_hi = expected_rotor_hz_range[1] * n_blades
    z_peaks = [p for p in peaks if p.axis == 2]
    bp_candidates = [p for p in z_peaks if bp_lo <= p.freq_hz <= bp_hi]
    if bp_candidates:
        bp = max(bp_candidates, key=lambda p: p.amplitude)
        f_blade_pass = bp.freq_hz
        f_1P = f_blade_pass / n_blades
    else:
        # Fallback: pick the loudest peak in the rotor band on any axis
        rotor_candidates = [p for p in peaks
                            if expected_rotor_hz_range[0] <= p.freq_hz
                            <= expected_rotor_hz_range[1]]
        if rotor_candidates:
            f_1P = max(rotor_candidates, key=lambda p: p.amplitude).freq_hz
            f_blade_pass = f_1P * n_blades
        else:
            return peaks

    tol = tolerance_pct / 100.0

    def near(f, target):
        return abs(f - target) / target < tol

    for p in peaks:
        if near(p.freq_hz, f_1P):
            p.classification = "Motor 1P (rotor imbalance / once-per-rev)"
            p.notes = f"shaft fundamental, expected from rotor unbalance"
        elif near(p.freq_hz, f_blade_pass):
            p.classification = f"Blade-pass {n_blades}P"
            p.notes = "aerodynamic loading at blade-pass order"
        elif near(p.freq_hz, 3 * f_1P):
            p.classification = "Motor 3P harmonic"
            p.notes = "non-sinusoidal aero loading"
        elif near(p.freq_hz, 4 * f_1P):
            p.classification = "Motor 4P harmonic"
            p.notes = "higher order rotor harmonic"
        elif near(p.freq_hz, 0.5 * f_1P):
            p.classification = "Sub-synchronous 0.5P"
            p.notes = "possible oil whirl or coupling looseness"
        elif near(p.freq_hz, 2 * f_blade_pass):
            p.classification = f"Blade-pass harmonic {2*n_blades}P"
            p.notes = "second harmonic of blade pass"
        else:
            # Check if it falls between synchronous orders (potential bearing)
            ratio = p.freq_hz / f_1P
            nearest_int = round(ratio)
            if abs(ratio - nearest_int) > 0.15 and nearest_int >= 1:
                p.classification = "Non-synchronous (suspect bearing / structural)"
                p.notes = (f"f/f_1P = {ratio:.2f}, off integer orders, "
                           f"investigate bearing race or airframe resonance")
            else:
                p.classification = f"Harmonic ~{nearest_int}P"
                p.notes = f"near integer order {nearest_int}"

    return peaks


def summarize_peaks(peaks: list[Peak], top_n: int = 12) -> str:
    """Format the top peaks as a readable table."""
    sorted_peaks = sorted(peaks, key=lambda p: p.amplitude, reverse=True)[:top_n]
    axis_name = {0: "x", 1: "y", 2: "z"}
    lines = [
        f"{'Freq (Hz)':>10}  {'Amp (m/s^2)':>12}  {'Axis':>4}  {'Classification':<48}  Notes",
        "-" * 130,
    ]
    for p in sorted_peaks:
        lines.append(
            f"{p.freq_hz:>10.2f}  {p.amplitude:>12.3f}  {axis_name[p.axis]:>4}  "
            f"{p.classification:<48}  {p.notes}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from log_loader import synthesize_flight

    fd = synthesize_flight()
    spec = compute_psd(fd.accel, fd.fs)
    print(f"Frequency resolution: {spec.f[1] - spec.f[0]:.3f} Hz")
    print(f"Broadband RMS (sum over axes): {spec.rms_band:.3f} m/s^2")

    peaks = find_dominant_peaks(spec)
    peaks = classify_peaks(peaks, expected_rotor_hz_range=(50, 100), n_blades=2)
    print("\nTop peaks:")
    print(summarize_peaks(peaks))
