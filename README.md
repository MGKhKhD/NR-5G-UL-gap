# NR 5G UL Gap — Transmit-Chain Self-Calibration

A behavioural / DSP simulation of the transmit-chain self-calibration a 5G NR
UE performs during an **FR2 uplink (UL) gap**. It models a nonlinear power
amplifier (PA) with memory and thermal drift, an observation receiver (coupler
+ feedback ADC), **indirect-learning Digital Pre-Distortion (DPD)**, and a
closed-loop **output-power calibration** step.

> These are behavioural models for explanation and experimentation. They are
> **not** a 3GPP-specified algorithm — the standard defines the *gap*, not the
> vendor calibration performed inside it.

## Background

In FR2, a UE periodically gets a short UL gap in which it can transmit a known
reference waveform and observe its own PA output. That window is used to:

1. **Estimate DPD** — fit a memory-polynomial inverse of the PA (indirect
   learning: fit the post-inverse `y → x`, then use it as the pre-distorter)
   so the amplified signal stays linear (low EVM, low out-of-band emission).
2. **Calibrate output power** — measure the actual radiated power through the
   feedback path and correct the commanded gain so it hits the target.

Because the PA drifts (mainly thermally) between gaps, this calibration is
repeated — which is why the simulation emphasises how observation SNR, ADC
headroom, PAPR, and model complexity limit how well each gap can calibrate.

## Repository layout

| File | What it does |
|------|--------------|
| `dpd_analysis_basic.py` | **Start here.** End-to-end UL-gap calibration (`run`) plus experiments: EVM/power-error vs observation SNR (`run_1`) and vs QAM order (`run_2`). Includes the M-QAM constellation builder and plots. |
| `dpd_core.py` | Shared core components (PA, observation receiver, feature builder, DPD estimator, metrics) factored out for reuse. |
| `dpd_analysis.py` | Pluggable analysis add-ons: PSD/ACLR, PAPR sweep, AM/AM & AM/PM curves, a toy beam sweep. |
| `pa_models.py` | Generic PA-model framework (memory polynomial, GMP, Saleh, Rapp) with injected parameters and optional thermal drift. |
| `pa_fitting.py` | Fitting layer for `pa_models` — least-squares (linear-in-parameters) or scipy nonlinear fit, NMSE metric, and model-structure selection by held-out NMSE. |
| `dpd_opendpd_fit.py` | Fits the PA models to the real **OpenDPD** DPA_200MHz measured dataset and ranks them by test NMSE (auto-downloads the data on first run). |
| `pulse_shaping.py` | Pulse-shaping filters (RRC / RC / Gaussian / sinc) with a `draw()` to compare impulse and magnitude responses. |
| `power_amplifier_pulse_shaping.py` | The UL-gap simulation driven by realistic pulse shaping, to see how PAPR affects DPD. |
| `dpd_AGC.py` | Adaptive full-scale (AGC) observation receiver with a finite settling window. |
| `dpd_dynamic_range.py` | ADC dynamic-range / saturation study — the full-scale headroom trade-off. |
| `dpd_power_calibration_test.py` | Compares power-calibration modes (none / sequential / interleaved) across drive level. |
| `rf_frontend.py` | Pluggable FR2 handset RF front-end around the PA (per-element PAs, coupler, antenna). |
| `speedup_demon.py` | Demonstrates vectorised feature construction and feature caching speedups. |

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib` (for the plotting / `run_1`, `run_2`, `draw`, `show_constellation`)
- `scipy` (for the nonlinear PA fits in `pa_fitting.py` / `dpd_opendpd_fit.py`)

```bash
pip install numpy matplotlib scipy
```

## Data / attribution

`dpd_opendpd_fit.py` uses the **OpenDPD** DPA_200MHz measured dataset
(10-carrier LTE, 200 MHz, 64-QAM) from
[lab-emi/OpenDPD](https://github.com/lab-emi/OpenDPD) (Apache-2.0). It is
auto-downloaded into `opendpd_data/` on first run and is **not** committed to
this repository.

## Quick start

```bash
# end-to-end calibration + the SNR and QAM-order experiments
python dpd_analysis_basic.py
```

Or use the pieces individually from a Python session, e.g.:

```python
import dpd_analysis_basic as d
d.run()                                  # single UL-gap calibration, prints a report
d.run_1(save_path="run_1_snr_sweep.png") # EVM & power error vs observation SNR
d.run_2(save_path="run_2_qam_sweep.png") # EVM & power error vs QAM order
d.show_constellation()                   # plot the 4/16/32/64/128/256-QAM constellations
```

## Key metrics

- **EVM (dB)** — error-vector magnitude of the linearised output vs the ideal
  waveform (lower is better); the primary linearity metric.
- **Power error (dB)** — residual difference between achieved and target output
  power after calibration.

Both are ultimately floored by the observation path (finite feedback SNR + ADC
quantisation), which is the recurring theme across the experiments.
