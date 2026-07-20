"""
Adaptive full-scale (AGC) observation receiver with a finite settling period.

Motivation
----------
A real feedback ADC does not know the signal RMS a priori. An automatic gain
control (AGC) loop estimates it from the first few captured symbols and sets
the ADC full-scale accordingly, so the converter neither clips nor wastes bits.
In an FR2 UL gap there are only a handful of UL symbols, so the AGC has just a
short "settling" window (assumed here to be 1-2 symbols) to estimate the level
before the measurement samples that DPD will actually use.

This module models:
  1. an AGC that estimates RMS from a settling window of `n_settle_sym` symbols,
  2. the resulting full-scale set to (estimated RMS) + target headroom,
  3. an estimation error that shrinks as the settling window grows
     (more samples -> better RMS estimate -> full-scale closer to optimal),
  4. the downstream effect on DPD EVM and clipping.

It is pluggable: it reuses dpd_core's PA, features, DPD estimator and metrics,
and simply replaces the fixed-full-scale ADC with an AGC-driven one.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dpd_core as core


# ---------------------------------------------------------------------
# AGC + ADC: estimate RMS from a settling window, then quantise+clip.
# ---------------------------------------------------------------------
def agc_observation_receiver(y, sps, n_settle_sym=1, target_headroom_db=8.0,
                             snr_db=45.0, adc_bits=10, report=False):
    """
    Observation receiver whose full-scale is set by an AGC that estimates the
    signal RMS from the first `n_settle_sym` symbols (i.e. n_settle_sym*sps
    samples). With few settling samples the RMS estimate is noisy, so the
    full-scale is mis-set (too low -> extra clipping; too high -> coarse steps).

    n_settle_sym = 0 models "no AGC / blind" (uses a crude 1-sample guess).
    """
    p_true = (np.abs(y) ** 2).mean()
    rms_true = np.sqrt(p_true)

    # add observation noise first (as before)
    npow = p_true / (10 ** (snr_db / 10))
    noise = np.sqrt(npow / 2) * (core._rng.standard_normal(len(y))
                                 + 1j * core._rng.standard_normal(len(y)))
    yn = y + noise

    # --- AGC: estimate RMS from the settling window ---
    n_settle = max(1, int(n_settle_sym * sps))
    n_settle = min(n_settle, len(yn))
    window = yn[:n_settle]
    rms_est = np.sqrt((np.abs(window) ** 2).mean())
    # guard against degenerate tiny estimates
    rms_est = max(rms_est, 1e-6)

    # full-scale from the ESTIMATED rms + target headroom
    full = rms_est * 10 ** (target_headroom_db / 20)
    step = 2 * full / (2 ** adc_bits)

    def q(v):
        vc = np.clip(v, -full, full)
        codes = np.round(vc / step)
        cmax = 2 ** (adc_bits - 1) - 1
        codes = np.clip(codes, -cmax - 1, cmax)
        return codes * step

    out = q(yn.real) + 1j * q(yn.imag)

    if report:
        clip = np.mean((np.abs(yn.real) > full) | (np.abs(yn.imag) > full))
        # effective headroom actually realised (using TRUE rms)
        eff_headroom_db = 20 * np.log10(full / rms_true)
        rms_err_db = 20 * np.log10(rms_est / rms_true)
        return out, dict(clip=clip, eff_headroom_db=eff_headroom_db,
                         rms_err_db=rms_err_db, n_settle=n_settle)
    return out


# ---------------------------------------------------------------------
# DPD calibration using the AGC receiver.
# ---------------------------------------------------------------------
def calibrate_with_agc(x, sps, n_settle_sym=1, target_headroom_db=8.0,
                       n_iter=5, preheat=0.8, snr_db=45.0, adc_bits=10):
    orders, mem = [1, 3, 5], 2
    pa = core.PowerAmplifier()
    pa.heat(preheat)

    y0 = pa.amplify(x)
    w = None
    diag_last = None
    for _ in range(n_iter):
        x_tx = x.copy() if w is None else core.apply_dpd(x, w, orders, mem)
        x_tx = x_tx * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_tx) ** 2).mean())
        y = pa.amplify(x_tx)
        pa.heat(0.02)
        y_obs, diag = agc_observation_receiver(
            y, sps, n_settle_sym=n_settle_sym,
            target_headroom_db=target_headroom_db,
            snr_db=snr_db, adc_bits=adc_bits, report=True)
        diag_last = diag
        g_lin = np.vdot(y_obs, y_obs) / np.vdot(x_tx, y_obs)
        Phi = core.mp_features(y_obs / g_lin, orders, mem)
        w_new, *_ = np.linalg.lstsq(Phi, x_tx, rcond=None)
        w = w_new if w is None else 0.5 * w + 0.5 * w_new

    x_pd = core.apply_dpd(x, w, orders, mem)
    x_pd = x_pd * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_pd) ** 2).mean())
    y_final = pa.amplify(x_pd)
    return {"evm_after": core.evm_db(x, y_final),
            "evm_before": core.evm_db(x, y0), **diag_last}


# ---------------------------------------------------------------------
# Study: EVM / clipping / RMS-estimate error vs AGC settling length.
# ---------------------------------------------------------------------
def agc_settling_study(shape="rrc", beta=0.22, adc_bits=10, nsym=6000,
                       target_headroom_db=8.0, settles=None, n_trials=8,
                       savefig="fig_agc_settling.png"):
    if settles is None:
        settles = [0, 1, 2, 4, 8, 16, 32]

    papr = None
    evm_mean, evm_std, clip_mean, rmserr_std = [], [], [], []
    for ns in settles:
        evms, clips, rmserrs = [], [], []
        for t in range(n_trials):
            core.set_seed(t)  # different symbols/noise per trial
            x, sps = core.make_waveform(nsym, shape=shape, beta=beta)
            if papr is None:
                papr = core.papr_db(x)
            r = calibrate_with_agc(x, sps, n_settle_sym=ns,
                                   target_headroom_db=target_headroom_db,
                                   adc_bits=adc_bits)
            evms.append(r["evm_after"]); clips.append(r["clip"])
            rmserrs.append(r["rms_err_db"])
        evm_mean.append(np.mean(evms)); evm_std.append(np.std(evms))
        clip_mean.append(np.mean(clips)); rmserr_std.append(np.std(rmserrs))

    evm_mean = np.array(evm_mean); evm_std = np.array(evm_std)
    clip_mean = np.array(clip_mean); rmserr_std = np.array(rmserr_std)
    xs = np.array(settles, dtype=float)
    # ideal (perfect-knowledge) reference: fixed FS at target headroom
    ideal = []
    for t in range(n_trials):
        core.set_seed(t)
        x, sps = core.make_waveform(nsym, shape=shape, beta=beta)
        res = core.calibrate(x, adc_bits=adc_bits, fs_headroom_db=target_headroom_db)
        ideal.append(res["evm_after"])
    ideal_evm = np.mean(ideal)

    fig, ax1 = plt.subplots(figsize=(7.6, 4.6))
    ax1.errorbar(xs, evm_mean, yerr=evm_std, fmt="o-", color="b", capsize=3,
                 label="EVM after DPD (AGC)")
    ax1.axhline(ideal_evm, color="g", ls="--", lw=1,
                label=f"perfect-knowledge FS ({ideal_evm:.1f} dB)")
    ax1.set_xlabel("AGC settling window (symbols)")
    ax1.set_ylabel("EVM after DPD (dB)", color="b")
    ax1.set_xscale("symlog", linthresh=1)
    ax1.tick_params(axis="y", labelcolor="b"); ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(xs, rmserr_std, "s:", color="r", label="RMS-estimate error (std, dB)")
    ax2.set_ylabel("RMS estimate error std (dB)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, fontsize=8, loc="center right")
    plt.title(f"AGC settling: shorter window -> noisier level estimate -> worse DPD\n"
              f"({adc_bits}-bit, {shape.upper()} beta={beta}, "
              f"target headroom {target_headroom_db:.0f} dB, PAPR {papr:.1f} dB)")
    plt.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    return {"settles": settles, "evm_mean": evm_mean, "evm_std": evm_std,
            "clip_mean": clip_mean, "rmserr_std": rmserr_std,
            "ideal_evm": ideal_evm, "papr": papr, "fig": savefig}


if __name__ == "__main__":
    print("=" * 70)
    print("ADAPTIVE FULL-SCALE (AGC) OBSERVATION RECEIVER STUDY")
    print("=" * 70)
    r = agc_settling_study()
    print(f"\nWaveform PAPR: {r['papr']:.2f} dB   "
          f"perfect-knowledge EVM: {r['ideal_evm']:.2f} dB\n")
    print(f"{'settle(sym)':>11}{'EVM(dB)':>10}{'+/-std':>8}"
          f"{'clip%':>8}{'RMSerr std(dB)':>16}")
    print("-" * 55)
    for i, ns in enumerate(r["settles"]):
        print(f"{ns:>11}{r['evm_mean'][i]:>10.2f}{r['evm_std'][i]:>8.2f}"
              f"{100*r['clip_mean'][i]:>8.2f}{r['rmserr_std'][i]:>16.2f}")
    print("=" * 70)
    print(f"figure -> {r['fig']}")