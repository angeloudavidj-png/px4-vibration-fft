"""
log_loader.py
=============
Loads vibration time series from either a real PX4 ULog (.ulg) file or a
physics based synthetic flight modeled on a multirotor with known mechanical
signatures.

The synthetic path lets us validate the FFT pipeline against ground truth,
which is essential before trusting peak identification on noisy real data.

Real ULog parsing relies on pyulog and pulls the high rate IMU stream
(sensor_accel) which on PX4 typically logs at 1 to 8 kHz depending on
the airframe configuration.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class FlightData:
    """Container for a single vibration capture."""
    t: np.ndarray            # time vector, seconds
    accel: np.ndarray        # shape (N, 3), m/s^2, body frame x, y, z
    fs: float                # sample rate, Hz
    rpm: np.ndarray | None   # shape (N, n_motors), instantaneous motor RPM, optional
    meta: dict               # platform metadata (n_motors, n_blades, mass, etc.)


# ---------------------------------------------------------------------------
# Real PX4 ULog loader
# ---------------------------------------------------------------------------

def load_ulg(path: str, prefer_fifo: bool = True) -> FlightData:
    """
    Parse a PX4 .ulg log and return uniformly sampled accelerometer data.

    Parameters
    ----------
    path : str
        Path to a .ulg file.
    prefer_fifo : bool
        If True (default), use `sensor_accel_fifo` when present. PX4's default
        SDLOG_PROFILE only logs `sensor_accel` at roughly 1 Hz, which is far
        too slow for vibration analysis; the FIFO topic carries the native
        IMU sample rate (1 to 8 kHz). Set False to force the legacy
        single sample `sensor_accel` path.

    Returns
    -------
    FlightData

    Notes
    -----
    PX4 logs the raw IMU on `sensor_accel` (downsampled summary, one sample
    per message) and on `sensor_accel_fifo` (native rate, samples carried as
    arrays per message). Motor outputs land on `actuator_outputs` or
    `esc_status`. ESC telemetry RPM is only available if the airframe runs
    DShot or a similar bidirectional protocol; if absent, rpm will be None
    and we fall back to inferring rotor speeds from the FFT itself.
    """
    from pyulog import ULog

    ulog = ULog(path, message_name_filter_list=[
        "sensor_accel", "sensor_accel_fifo", "esc_status", "actuator_outputs",
    ])

    fifo = None
    accel_single = None
    for d in ulog.data_list:
        if d.name == "sensor_accel_fifo" and fifo is None:
            fifo = d
        elif d.name == "sensor_accel" and accel_single is None:
            accel_single = d

    if prefer_fifo and fifo is not None and len(fifo.data["timestamp"]) > 1:
        t, accel, fs, topic = _decode_fifo_topic(fifo)
    elif accel_single is not None:
        t, accel, fs, topic = _decode_single_accel_topic(accel_single)
    else:
        raise ValueError("Neither sensor_accel_fifo nor sensor_accel found")

    # Attempt RPM extraction
    rpm = None
    for d in ulog.data_list:
        if d.name == "esc_status":
            try:
                rpm_keys = sorted(k for k in d.data
                                  if k.startswith("esc[") and "rpm" in k)
                if rpm_keys:
                    rpm = np.column_stack([d.data[k] for k in rpm_keys])
            except Exception:
                pass
            break

    return FlightData(t=t, accel=accel, fs=fs, rpm=rpm, meta={
        "source": path,
        "topic": topic,
        "sys_hw": ulog.msg_info_dict.get("ver_hw"),
        "sys_name": ulog.msg_info_dict.get("sys_name"),
        "ver_sw_release_int": ulog.msg_info_dict.get("ver_sw_release"),
    })


def _decode_single_accel_topic(accel_data) -> tuple:
    """
    Decode the low rate `sensor_accel` topic (one sample per message).

    Parameters
    ----------
    accel_data : pyulog.ULog.Data
        ULog data object for the `sensor_accel` topic.

    Returns
    -------
    tuple
        (t, accel, fs, topic_name)
    """
    t_us = np.asarray(accel_data.data["timestamp"], dtype=np.float64)
    t = (t_us - t_us[0]) * 1e-6
    ax = np.asarray(accel_data.data["x"], dtype=np.float64)
    ay = np.asarray(accel_data.data["y"], dtype=np.float64)
    az = np.asarray(accel_data.data["z"], dtype=np.float64)
    accel = np.column_stack([ax, ay, az])
    dt = np.median(np.diff(t))
    fs = 1.0 / dt if dt > 0 else 1000.0
    return t, accel, fs, "sensor_accel"


def _decode_fifo_topic(fifo) -> tuple:
    """
    Decode the high rate `sensor_accel_fifo` topic and resample to a uniform
    grid using the true per sample timestamps.

    Each FIFO message contains up to N samples in arrays x[0..N-1],
    y[0..N-1], z[0..N-1]. The `samples` field says how many slots are valid;
    `dt` is the per sample spacing in microseconds. Sample i of message j
    sits at `timestamp_sample[j] + i * dt[j]`. Raw values are int counts and
    must be multiplied by `scale` to recover m/s^2.

    The native rate is uniform inside a message, but the FIFO occasionally
    drops messages when the CPU is busy. We resample with linear interpolation
    onto a uniform grid at the median native rate, which preserves spectral
    peak locations and frequency resolution.

    Parameters
    ----------
    fifo : pyulog.ULog.Data
        ULog data object for the `sensor_accel_fifo` topic.

    Returns
    -------
    tuple
        (t, accel, fs, topic_name)
    """
    samples = np.asarray(fifo.data["samples"], dtype=np.int32)
    n_valid = int(samples[0])
    if not np.all(samples == n_valid):
        n_valid = int(samples.min())

    scale = np.asarray(fifo.data["scale"], dtype=np.float64)
    dt_us = np.asarray(fifo.data["dt"], dtype=np.float64)
    ts_msg = np.asarray(fifo.data["timestamp_sample"], dtype=np.int64)

    x_arr = np.column_stack([np.asarray(fifo.data[f"x[{i}]"], dtype=np.int32)
                             for i in range(n_valid)])
    y_arr = np.column_stack([np.asarray(fifo.data[f"y[{i}]"], dtype=np.int32)
                             for i in range(n_valid)])
    z_arr = np.column_stack([np.asarray(fifo.data[f"z[{i}]"], dtype=np.int32)
                             for i in range(n_valid)])
    x_si = (x_arr * scale[:, None]).reshape(-1)
    y_si = (y_arr * scale[:, None]).reshape(-1)
    z_si = (z_arr * scale[:, None]).reshape(-1)

    i_arr = np.arange(n_valid, dtype=np.int64)[None, :]
    t_us = (ts_msg[:, None] + i_arr * dt_us[:, None].astype(np.int64))
    t_us = t_us.reshape(-1).astype(np.float64)

    fs = 1e6 / float(np.median(dt_us))
    t0 = t_us[0]
    t_end = t_us[-1]
    n_uniform = int((t_end - t0) * 1e-6 * fs) + 1
    t_uniform_us = t0 + np.arange(n_uniform, dtype=np.float64) * (1e6 / fs)
    accel = np.column_stack([
        np.interp(t_uniform_us, t_us, x_si),
        np.interp(t_uniform_us, t_us, y_si),
        np.interp(t_uniform_us, t_us, z_si),
    ])
    t = (t_uniform_us - t0) * 1e-6
    return t, accel, fs, "sensor_accel_fifo"


# ---------------------------------------------------------------------------
# Physics based synthetic generator
# ---------------------------------------------------------------------------

def synthesize_flight(
    duration_s: float = 20.0,
    fs: float = 2000.0,
    n_motors: int = 8,
    n_blades: int = 2,
    hover_rpm: float = 4500.0,
    rpm_jitter_pct: float = 1.2,
    prop_imbalance_motor: int | None = 3,
    prop_imbalance_strength: float = 4.0,
    bearing_defect_motor: int | None = None,
    bearing_defect_hz: float = 47.0,
    seed: int = 7,
) -> FlightData:
    """
    Generate a synthetic vibration time series for a multirotor.

    The signal model follows the standard rotor borne vibration decomposition:

        a(t) = g + sum_k [ A_1P,k sin(2 pi f_k t + phi_k)        # rotor imbalance
                         + A_2P,k sin(2 pi 2 f_k t + ...)        # blade pass
                         + A_3P,k sin(2 pi 3 f_k t + ...)        # 3rd harmonic
                         + A_4P,k sin(2 pi 4 f_k t + ...) ]      # 4th harmonic
                + structural noise (pink + white)
                + optional fault injections

    Each motor runs at hover_rpm with small per motor jitter (mass / KV /
    setpoint variation). Default parameters model a Freefly Alta X class
    octorotor at hover, which is the same platform used by VTI Aerospace
    for the payload integration work.

    Parameters
    ----------
    duration_s : float
        Capture length.
    fs : float
        Sample rate in Hz. 2 kHz mirrors PX4 high rate IMU logging.
    n_motors : int
        Number of rotors. 8 for octorotor (Alta X), 4 for quad, 6 for hex.
    n_blades : int
        Blades per rotor. Sets blade pass harmonic order.
    hover_rpm : float
        Nominal hover RPM for each motor.
    rpm_jitter_pct : float
        Per motor RPM deviation as a percent, simulating thrust trim.
    prop_imbalance_motor : int | None
        If set, this motor index gets an elevated 1P amplitude.
    prop_imbalance_strength : float
        Multiplier on the 1P amplitude for the imbalanced motor.
    bearing_defect_motor : int | None
        If set, inject a non synchronous tone (bearing outer race style).
    bearing_defect_hz : float
        Defect frequency for the injected bearing fault.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    FlightData
    """
    rng = np.random.default_rng(seed)

    n = int(duration_s * fs)
    t = np.arange(n) / fs

    # Per motor RPM with jitter (held constant for this hover capture)
    rpm_per_motor = hover_rpm * (1.0 + rpm_jitter_pct / 100.0
                                 * rng.standard_normal(n_motors))
    f_per_motor = rpm_per_motor / 60.0  # 1P fundamental in Hz

    # Amplitude scaling, m/s^2
    # Real multirotor accel RMS at the autopilot is typically 0.5 to 3 m/s^2
    # at hover. We pick amplitudes so total RMS lands near 1.5 m/s^2 per axis.
    A1P_base = 0.18    # rotor imbalance baseline
    A2P_base = 0.42    # blade pass dominates on clean rotors
    A3P_base = 0.09    # 3rd harmonic from non sinusoidal aero loading
    A4P_base = 0.05    # 4th harmonic
    blade_pass_order = n_blades  # 2 blades -> 2P is the blade pass

    accel = np.zeros((n, 3))

    # Phase noise (slow drift) per harmonic per motor to avoid coherent
    # cancellation, which would be unphysical
    def slow_phase(rate_hz: float) -> np.ndarray:
        # Brownian phase walk
        steps = rng.standard_normal(n) * np.sqrt(1.0 / fs) * rate_hz
        return np.cumsum(steps)

    for k in range(n_motors):
        fk = f_per_motor[k]

        # Imbalance scaling
        A1P = A1P_base * (prop_imbalance_strength
                          if k == prop_imbalance_motor else 1.0)

        # 1P (imbalance), spreads onto x and y as a rotating force
        ph_1P = slow_phase(0.5)
        accel[:, 0] += A1P * np.sin(2 * np.pi * fk * t + ph_1P + k * 0.7)
        accel[:, 1] += A1P * np.cos(2 * np.pi * fk * t + ph_1P + k * 0.7)
        # 1P also couples weakly to z via gimbal/arm flex
        accel[:, 2] += 0.25 * A1P * np.sin(2 * np.pi * fk * t + ph_1P)

        # Blade pass (NP) dominates z thrust modulation
        fbp = blade_pass_order * fk
        ph_BP = slow_phase(0.5)
        accel[:, 2] += A2P_base * np.sin(2 * np.pi * fbp * t + ph_BP + k * 0.4)
        # Weaker projection onto x, y
        accel[:, 0] += 0.4 * A2P_base * np.sin(2 * np.pi * fbp * t + ph_BP)
        accel[:, 1] += 0.4 * A2P_base * np.cos(2 * np.pi * fbp * t + ph_BP)

        # 3P
        f3 = 3 * fk
        ph_3 = slow_phase(0.5)
        accel[:, 2] += A3P_base * np.sin(2 * np.pi * f3 * t + ph_3)

        # 4P
        f4 = 4 * fk
        ph_4 = slow_phase(0.5)
        accel[:, 2] += A4P_base * np.sin(2 * np.pi * f4 * t + ph_4)

    # Bearing defect injection (non synchronous, narrow band)
    if bearing_defect_motor is not None:
        Abd = 0.22
        ph_bd = slow_phase(0.3)
        accel[:, 0] += Abd * np.sin(2 * np.pi * bearing_defect_hz * t + ph_bd)
        accel[:, 1] += 0.7 * Abd * np.cos(2 * np.pi * bearing_defect_hz * t + ph_bd)
        # Sidebands at +/- shaft freq (classic modulation signature)
        f_shaft = f_per_motor[bearing_defect_motor]
        accel[:, 0] += 0.35 * Abd * np.sin(
            2 * np.pi * (bearing_defect_hz - f_shaft) * t + ph_bd)
        accel[:, 0] += 0.35 * Abd * np.sin(
            2 * np.pi * (bearing_defect_hz + f_shaft) * t + ph_bd)

    # Pink noise (structural broadband) + white sensor noise
    # Pink generated by 1/f filtering of white noise in freq domain
    white = rng.standard_normal((n, 3))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    scale[0] = 0.0  # remove DC
    pink = np.zeros((n, 3))
    for ax in range(3):
        spec = np.fft.rfft(white[:, ax]) * scale
        pink[:, ax] = np.fft.irfft(spec, n=n)
        pink[:, ax] *= 0.45 / np.std(pink[:, ax])  # normalize

    accel += pink
    accel += 0.08 * rng.standard_normal((n, 3))  # white sensor floor

    # Add 1 g gravity bias on z (body frame, level hover)
    accel[:, 2] += 9.81

    # Build a per motor RPM track for the duration
    rpm_track = np.tile(rpm_per_motor, (n, 1))

    meta = {
        "source": "synthetic",
        "platform": "Alta X class octorotor (modeled)",
        "n_motors": n_motors,
        "n_blades": n_blades,
        "hover_rpm_nominal": hover_rpm,
        "rpm_per_motor": rpm_per_motor.tolist(),
        "blade_pass_order": blade_pass_order,
        "prop_imbalance_motor": prop_imbalance_motor,
        "prop_imbalance_strength": prop_imbalance_strength,
        "bearing_defect_motor": bearing_defect_motor,
        "bearing_defect_hz": bearing_defect_hz,
    }

    return FlightData(t=t, accel=accel, fs=fs, rpm=rpm_track, meta=meta)


if __name__ == "__main__":
    fd = synthesize_flight()
    print(f"Generated {fd.t[-1]:.1f} s at {fd.fs:.0f} Hz, "
          f"{fd.accel.shape[0]} samples")
    print(f"RMS per axis (m/s^2): "
          f"x={np.std(fd.accel[:, 0]):.3f}, "
          f"y={np.std(fd.accel[:, 1]):.3f}, "
          f"z={np.std(fd.accel[:, 2] - 9.81):.3f}")
    print(f"Hover frequency (mean): {np.mean(fd.meta['rpm_per_motor'])/60:.2f} Hz")
    print(f"Blade pass frequency (mean): "
          f"{fd.meta['blade_pass_order'] * np.mean(fd.meta['rpm_per_motor'])/60:.2f} Hz")
