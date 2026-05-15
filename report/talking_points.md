# Recruiter Talking Points: Drone Vibration FFT Analysis

For: eVTOL, multirotor, and aerospace recruiter conversations
Project name: PX4 multirotor vibration FFT diagnostic pipeline

---

## 30-second elevator version

> "I built a Python pipeline that takes raw PX4 IMU logs, runs Welch PSD and STFT spectrograms, and classifies every spectral peak against expected rotor signatures. I validated it two ways. On a synthesized Alta X hover it recovers the 75 Hz motor 1P and 150 Hz blade-pass to within 1% and correctly flags both rotor imbalance and an injected bearing race defect. On a real public PX4 log from a 200 mm quadrotor it pulls a 99 Hz motor 1P and a 195 Hz blade-pass 2P with a 1.97 harmonic ratio out of the native-rate sensor_accel_fifo stream. The same skeleton feeds gyro notch-filter tuning and bearing health surveillance on any production multirotor or tilting-rotor eVTOL."

That's the 30-second pitch. Below are the deeper talking points if the conversation goes there.

---

## 2-minute technical defense

The pipeline has four stages:

1. **Log loader.** Two paths: a real PX4 ULog parser using `pyulog` that prefers the high-rate `sensor_accel_fifo` topic (native IMU rate, 1 to 8 kHz) and falls back to the single-sample `sensor_accel` topic if FIFO is not logged; and a physics-based synthetic generator. The FIFO decoder unrolls per-message sample arrays and resamples onto a uniform grid using the true per-sample timestamps, which was needed because FIFO messages occasionally drop when the autopilot CPU is busy. The synthetic models per-motor 1P, NP blade-pass, and 3P / 4P harmonics with realistic per-motor RPM jitter, pink structural noise, and a 1 g gravity bias on z. Both paths feed the same downstream analysis; the synthetic exists so I can inject controlled faults, and the real path validates the loader and spectral chain on a public PX4 log.

2. **Spectral estimation.** Welch's method with Hann windows and 50% overlap for the PSD, 1-second STFT for the spectrogram. Per-segment DC removal kills the gravity bias before transforming so it doesn't dominate the low frequencies. 4-second Welch segments give 0.25 Hz frequency resolution, which is enough to resolve the per-motor 1P spread from the RPM jitter.

3. **Peak detection and classification.** Prominence-based peak finding with an 8 dB threshold and 2 Hz minimum separation. Then a harmonic-aware classifier: it finds the dominant z-axis peak in the expected blade-pass band, infers the 1P fundamental as blade-pass divided by blade count, and tags every other peak against integer orders of 1P. Anything that lands between integer orders gets flagged non-synchronous, the signature of bearing or structural faults.

4. **Diagnostic verdict.** A table per scenario with the top peaks, classifications, and a recommended action. For the fault case it correctly identifies rotor imbalance and a bearing race defect, including the AM-modulation sidebands at shaft frequency on either side of the bearing tone.

---

## Why this matters for eVTOL and multirotor programs

Two specific connections to any production tilting-rotor or fixed-geometry multirotor program:

**Notch filter tuning.** PX4's gyro notch filters get the rotor 1P and NP frequencies as parameters. A tool that auto-extracts those from flight log data is the front end of an autotuner. On a tilting-rotor eVTOL with many rotors, the harmonic frequencies sweep through the spectrum during transition, and the notch filters have to track. The order-tracking version of this pipeline, with `esc_status` RPM overlaid on the spectrogram, is what makes that tractable.

**Bearing health surveillance.** With 12 rotors and passengers on board, a single bearing failure is unacceptable. The non-synchronous peak detector is the screen that catches early-stage bearing damage well before broadband RMS rises above any threshold. In the fault demo, broadband RMS went up only 7%, but the 212 Hz peak was a clean unambiguous signal. RMS-only monitoring would have missed it.

I am not claiming this is flight-cleared software. It is a portfolio piece that demonstrates the analysis primitives are buildable end-to-end by a single junior engineer in a constrained time window. The production version is the same skeleton with (a) real ESC telemetry RPM, (b) bearing geometry lookup, (c) per-airframe statistical baselines, (d) certification rigor.

---

## Likely questions and prepared answers

**"How did the pipeline behave on a real PX4 log?"**

Clean. I pulled a public 200 mm quadrotor log from review.px4.io with the high-resolution logging profile enabled and ran the same analyze chain on the native-rate `sensor_accel_fifo` stream. The classifier recovered motor 1P at 99 Hz and blade-pass 2P at 195 Hz, with a 2P / 1P ratio of 1.97. The 4P harmonic at 396 Hz fell out cleanly on all three axes. The biggest pipeline surprise was that the first three Holybro candidates I tried all had `sensor_accel` logged at 1 Hz because the default PX4 `SDLOG_PROFILE` is not vibration-grade; the FIFO topic is the canonical high-rate source and the loader now prefers it automatically. That is exactly the kind of integration gotcha I would not have found without real data, and it is the kind of detail that matters if this tool is going on a production vehicle. The synthetic fault scenario stays in the project because injected ground truth is the only way to validate that the classifier correctly tags a bearing race defect; I have not yet found a public log with a known seeded bearing fault.

**"How did you choose the synthetic parameters?"**

Modeled on a Freefly Alta X octorotor at hover. The 4500 RPM nominal is a mid-range estimate; the per-motor 1.2% jitter is typical for hover trim asymmetry; the harmonic amplitudes give a broadband RMS around 1.5 m/s² which matches what real PX4 logs show at the autopilot mount. I'd be the first to disclose the 4500 RPM is an estimate not a measurement; the pipeline doesn't care about the exact number because the classifier infers the fundamental from the dominant peak.

**"What's the failure mode of this approach?"**

Two big ones. First, the harmonic classifier assumes a single rotor speed. On a real multirotor at hover the motors run at slightly different RPMs and you get peak splitting; I handle this by clustering peaks within 4 Hz, but on a tilting eVTOL during transition the per-rotor RPMs diverge substantially and the simple clustering breaks. The fix is per-motor order tracking using `esc_status` RPM. Second, the prominence threshold is static; a real surveillance tool needs a per-airframe historical baseline so the threshold adapts to that airframe's nominal noise floor.

**"Why Welch and not just an FFT of the whole signal?"**

Welch trades frequency resolution for variance reduction. A direct FFT of a 20 s capture gives 0.05 Hz resolution but the PSD estimate has high variance at every bin, so noise wiggles look like peaks. Welch with 4 s segments gives 0.25 Hz resolution but averages 9 segment PSDs together, dropping the variance and making peak detection reliable. For finding narrow tones against broadband noise, that trade is correct.

**"What sample rate do you need?"**

For multirotors, capturing through the 4th harmonic of blade-pass at 600 Hz means you need fs above 1.2 kHz to satisfy Nyquist, and 2 kHz comfortably. The PX4 `sensor_accel` topic in the default logging profile lands at roughly 1 Hz, which is useless for vibration; the high-rate profile streams `sensor_accel_fifo` at the IMU native rate (1 to 8 kHz). The real log I validated against captures at 4 kHz which leaves plenty of headroom above blade-pass for the 4P harmonic at 396 Hz and the faint 6P trace near 585 Hz. The pipeline auto-detects fs from the median per-sample dt inside the FIFO topic.

**"Have you actually flown anything?"**

Yes. At VTI Aerospace I am integrating a sensor payload on the Freefly Alta X, the platform I modeled here. We are flying test flights at MCity. At Belcan I just completed the FRR for the BERGR multirotor program, including U-M wind tunnel testing and full Ansys FEA structural V&V on the landing gear. Real PX4 IMU streams off Alta X is the obvious next target for this pipeline, and I'd ask VTI for a log to validate against on the next sprint.

**"How long did this take?"**

The pipeline itself, a few hours of focused work. Most of the time is in the diagnostic logic and the writeup. The point of the project is to demonstrate the analysis chain, not to show off raw effort.

**"What would you change for production?"**

Five things, in priority order:

1. Real ESC telemetry RPM for proper order tracking, especially through transition.
2. Bearing geometry lookup so non-synchronous peaks get classified against BPFO / BPFI / BSF / FTF instead of just flagged as suspect.
3. Per-airframe statistical baselines instead of a static prominence threshold.
4. MIMO coherence between rotor inputs and IMU outputs for structural mode identification.
5. DO-178 / DO-254 compliance scaffolding if it's going on a flight-cleared system.

---

## What this project says about me

I want a recruiter to walk away with three things:

1. I can build a complete analysis pipeline end-to-end, not just a notebook fragment.
2. I understand the underlying physics: what 1P, NP, sub-synchronous, and non-synchronous mean, and why each one points at a different fault.
3. I'm honest about limitations: one real log is not a fleet, hover-only, no bearing geometry, no per-airframe statistical baseline. I disclose what I haven't done and why.

That third point is the one I think most matters. The real-log validation removes the easy criticism, but it does not turn a one-shot demo into production tooling. Being up-front about the gap between "the pipeline works on a real PX4 log" and "this is fleet-grade surveillance" turns the limitation into a credibility signal.

---

## My ask in the conversation

If the conversation goes well, the question I want to land is some version of:

> "What does your team's vibration analysis stack look like in-house? Is there a role where I can extend this kind of work against real flight data from your platform?"

That gives them an opening to talk about their tooling, and it positions me as someone who's already started building toward their problem, not someone asking for an introduction to the problem.
