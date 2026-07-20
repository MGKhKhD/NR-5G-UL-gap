"""
Pluggable analysis add-ons for the UL-gap DPD simulation.

Each function is self-contained and operates on the SAME objects produced by
dpd_core (waveforms, the PA, DPD coefficients). They can be called individually.

    1. spectrum_and_aclr(...)   -> PSD + ACLR (out-of-band view of DPD)
    2. papr_sweep(...)          -> EVM-improvement vs PAPR across roll-off
    3. am_curves(...)           -> AM/AM and AM/PM before vs after DPD
    4. beam_sweep(...)          -> toy transmit-beam management model

Running this file executes all four and saves figures + a text summary.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dpd_core as core


# =====================================================================
# 1. Spectrum / ACLR
# =====================================================================
def welch_psd(x, fs=1.0, nfft=1024, overlap=0.5):
    """Averaged periodogram (Welch). Returns (freqs, psd_dB) centered at 0."""
    step = int(nfft * (1 - overlap))
    win = np.hanning(nfft)
    wpow = (win ** 2).sum()
    segs = []
    for start in range(0, len(x) - nfft, step):
        seg = x[start:start + nfft] * win
        X = np.fft.fftshift(np.fft.fft(seg, nfft))
        segs.append((np.abs(X) ** 2) / (wpow * fs))
    psd = np.mean(segs, axis=0)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1 / fs))
    psd_db = 10 * np.log10(psd + 1e-30)
    return freqs, psd_db


def aclr_db(x, fs, occ_bw, guard=0.0):
    """Adjacent Channel Leakage Ratio (dBc): adjacent-channel power relative
    to in-channel power. occ_bw = occupied (main-channel) bandwidth in same
    units as fs. Adjacent channels sit immediately beside the main channel."""
    freqs, psd_db = welch_psd(x, fs=fs, nfft=2048)
    psd = 10 ** (psd_db / 10)
    df = freqs[1] - freqs[0]

    def band_power(f_lo, f_hi):
        m = (freqs >= f_lo) & (freqs < f_hi)
        return psd[m].sum() * df

    half = occ_bw / 2
    main = band_power(-half, half)
    upper = band_power(half + guard, half + guard + occ_bw)
    lower = band_power(-half - guard - occ_bw, -half - guard)
    aclr_u = 10 * np.log10(upper / main + 1e-30)
    aclr_l = 10 * np.log10(lower / main + 1e-30)
    return aclr_l, aclr_u, (freqs, psd_db)


def spectrum_and_aclr(shape="rrc", beta=0.22, sps=8, nsym=6000, preheat=0.8,
                      savefig="fig_spectrum.png"):
    x, sps = core.make_waveform(nsym, shape=shape, sps=sps, beta=beta)
    res = core.calibrate(x, preheat=preheat)

    fs = float(sps)                 # sample rate in units of symbol rate
    occ_bw = 1.0 * (1 + beta)       # ~ occupied bandwidth (symbol rate * (1+beta))

    al0, au0, (f0, p0) = aclr_db(res["y_nodpd"], fs, occ_bw)
    al1, au1, (f1, p1) = aclr_db(res["y_dpd"], fs, occ_bw)
    fx, px = welch_psd(x, fs=fs, nfft=2048)

    # normalize all PSDs to 0 dB in-channel peak for display
    def norm(p):
        return p - p.max()

    plt.figure(figsize=(7.2, 4.4))
    plt.plot(fx, norm(px), color="0.6", lw=1.0, label="ideal input")
    plt.plot(f0, norm(p0), "r", lw=1.1, label=f"PA out, no DPD (ACLR {au0:.1f} dBc)")
    plt.plot(f1, norm(p1), "b", lw=1.1, label=f"PA out, with DPD (ACLR {au1:.1f} dBc)")
    for edge in [occ_bw / 2, -occ_bw / 2, 1.5 * occ_bw, -1.5 * occ_bw]:
        plt.axvline(edge, color="0.8", ls=":", lw=0.8)
    plt.xlim(-3, 3)
    plt.ylim(-70, 5)
    plt.xlabel("frequency / symbol rate")
    plt.ylabel("PSD (dB, normalized)")
    plt.title(f"Spectral regrowth & ACLR  ({shape.upper()} beta={beta})")
    plt.legend(fontsize=8, loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    return {
        "aclr_upper_nodpd": au0, "aclr_lower_nodpd": al0,
        "aclr_upper_dpd": au1, "aclr_lower_dpd": al1,
        "evm_before": res["evm_before"], "evm_after": res["evm_after"],
        "fig": savefig,
    }


# =====================================================================
# 2. PAPR sweep (isolate the PAPR -> DPD-quality trend)
# =====================================================================
def papr_sweep(betas=None, shape="rrc", nsym=5000, preheat=0.8,
               savefig="fig_papr_sweep.png"):
    if betas is None:
        betas = np.linspace(0.05, 0.9, 12)
    paprs, imp, evm_after = [], [], []
    for b in betas:
        core.set_seed(0)  # same symbols each point -> isolate roll-off effect
        x, _ = core.make_waveform(nsym, shape=shape, beta=float(b))
        res = core.calibrate(x, preheat=preheat)
        paprs.append(core.papr_db(x))
        imp.append(res["evm_before"] - res["evm_after"])
        evm_after.append(res["evm_after"])

    paprs, imp, evm_after = map(np.array, (paprs, imp, evm_after))
    order = np.argsort(paprs)

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.plot(paprs[order], imp[order], "o-", color="b", label="EVM improvement")
    ax1.set_xlabel("PAPR (dB)")
    ax1.set_ylabel("EVM improvement (dB)", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(paprs[order], evm_after[order], "s--", color="r", label="EVM after DPD")
    ax2.set_ylabel("EVM after DPD (dB)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    plt.title(f"DPD quality vs PAPR ({shape.upper()}, roll-off swept)")
    fig.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    return {"betas": betas, "papr": paprs, "improvement": imp,
            "evm_after": evm_after, "fig": savefig}


# =====================================================================
# 3. AM/AM and AM/PM curves
# =====================================================================
def am_curves(shape="rrc", beta=0.22, nsym=6000, preheat=0.8,
              savefig="fig_am_curves.png"):
    x, _ = core.make_waveform(nsym, shape=shape, beta=beta)
    res = core.calibrate(x, preheat=preheat)
    pa, w, orders, mem = res["pa"], res["w"], res["orders"], res["mem"]

    # No-DPD path: input x -> PA
    yin = x
    yout_nodpd = res["y_nodpd"]
    # DPD path: the effective system input is still x; output is y_dpd
    yout_dpd = res["y_dpd"]

    # normalize output gain to input for fair curve overlay
    def norm_gain(a, b):
        g = np.vdot(a, b) / np.vdot(a, a)
        return b / g

    yo0 = norm_gain(yin, yout_nodpd)
    yo1 = norm_gain(yin, yout_dpd)

    ain = np.abs(yin)
    # AM/AM: |out| vs |in|; AM/PM: angle(out/in) vs |in|
    ampm0 = np.angle(yo0 * np.conj(yin)) * 180 / np.pi
    ampm1 = np.angle(yo1 * np.conj(yin)) * 180 / np.pi

    fig, (axA, axP) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axA.plot(ain, np.abs(yo0), ".", ms=1.5, color="r", alpha=0.3, label="no DPD")
    axA.plot(ain, np.abs(yo1), ".", ms=1.5, color="b", alpha=0.3, label="with DPD")
    lim = np.percentile(ain, 99.5)
    axA.plot([0, lim], [0, lim], "k--", lw=0.8, label="ideal linear")
    axA.set_xlim(0, lim); axA.set_ylim(0, lim)
    axA.set_xlabel("|input|"); axA.set_ylabel("|output| (gain-normalized)")
    axA.set_title("AM/AM"); axA.legend(fontsize=8, markerscale=6); axA.grid(alpha=0.3)

    axP.plot(ain, ampm0, ".", ms=1.5, color="r", alpha=0.3, label="no DPD")
    axP.plot(ain, ampm1, ".", ms=1.5, color="b", alpha=0.3, label="with DPD")
    axP.axhline(0, color="k", ls="--", lw=0.8, label="ideal (0 deg)")
    axP.set_xlim(0, lim)
    axP.set_xlabel("|input|"); axP.set_ylabel("phase distortion (deg)")
    axP.set_title("AM/PM"); axP.legend(fontsize=8, markerscale=6); axP.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    # quantify residual curvature: std of gain and phase across amplitude
    def gain_spread(yo):
        m = ain > np.percentile(ain, 50)
        g = np.abs(yo)[m] / ain[m]
        return g.std()
    return {
        "amam_spread_nodpd": gain_spread(yo0),
        "amam_spread_dpd": gain_spread(yo1),
        "ampm_std_nodpd": ampm0[ain > np.percentile(ain, 50)].std(),
        "ampm_std_dpd": ampm1[ain > np.percentile(ain, 50)].std(),
        "fig": savefig,
    }


# =====================================================================
# 4. Beam sweep (toy transmit-beam management)
# =====================================================================
def beam_sweep(n_elem=8, n_candidates=24, true_aoa_deg=18.0, snr_db=20.0,
               d_over_lambda=0.5, savefig="fig_beam_sweep.png"):
    """Uniform linear array. Sweep candidate steering angles, pick the one that
    maximizes received (beamformed) power toward an unknown true direction.
    Models the beam-refinement the UE does in the UL gap."""
    core.set_seed(1)
    m = np.arange(n_elem)

    def steer(theta_deg):
        th = np.deg2rad(theta_deg)
        return np.exp(1j * 2 * np.pi * d_over_lambda * m * np.sin(th))

    a_true = steer(true_aoa_deg)          # channel response toward true AoA
    cands = np.linspace(-60, 60, n_candidates)

    # received power per candidate beam = |w^H a_true|^2 + noise
    npow = 10 ** (-snr_db / 10)
    gains = []
    for c in cands:
        w = steer(c) / np.sqrt(n_elem)     # unit-norm steering weight
        sig = np.abs(np.vdot(w, a_true)) ** 2
        noise = npow * core._rng.standard_normal() ** 2
        gains.append(sig + noise)
    gains = np.array(gains)
    best = cands[np.argmax(gains)]
    # array gain of the chosen beam vs ideal (perfect pointing) in dB
    ideal_gain = np.abs(np.vdot(steer(true_aoa_deg) / np.sqrt(n_elem), a_true)) ** 2
    loss_db = 10 * np.log10(gains.max() / ideal_gain)

    plt.figure(figsize=(7.2, 4.2))
    plt.plot(cands, 10 * np.log10(gains / gains.max()), "o-", color="b", ms=3,
             label="measured beam power")
    plt.axvline(true_aoa_deg, color="g", ls="--", label=f"true AoA {true_aoa_deg:.0f} deg")
    plt.axvline(best, color="r", ls=":", label=f"selected {best:.1f} deg")
    plt.xlabel("candidate steering angle (deg)")
    plt.ylabel("beamformed power (dB, norm.)")
    plt.title(f"Transmit-beam sweep ({n_elem}-element ULA, {n_candidates} candidates)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    return {"true_aoa": true_aoa_deg, "selected": best,
            "pointing_error_deg": best - true_aoa_deg,
            "gain_loss_db": loss_db, "n_candidates": n_candidates,
            "fig": savefig}


# =====================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("DPD ANALYSIS ADD-ONS")
    print("=" * 70)

    print("\n[1] Spectrum / ACLR (RRC beta=0.22)")
    s = spectrum_and_aclr()
    print(f"    EVM  : {s['evm_before']:.2f} -> {s['evm_after']:.2f} dB")
    print(f"    ACLR (upper): {s['aclr_upper_nodpd']:.1f} -> {s['aclr_upper_dpd']:.1f} dBc")
    print(f"    ACLR (lower): {s['aclr_lower_nodpd']:.1f} -> {s['aclr_lower_dpd']:.1f} dBc")
    print(f"    fig -> {s['fig']}")

    print("\n[2] PAPR sweep")
    p = papr_sweep()
    print(f"    PAPR range : {p['papr'].min():.2f} .. {p['papr'].max():.2f} dB")
    print(f"    improvement range: {p['improvement'].min():.1f} .. {p['improvement'].max():.1f} dB")
    print(f"    fig -> {p['fig']}")

    print("\n[3] AM/AM - AM/PM (RRC beta=0.22)")
    a = am_curves()
    print(f"    AM/AM gain spread: {a['amam_spread_nodpd']:.4f} -> {a['amam_spread_dpd']:.4f}")
    print(f"    AM/PM phase std  : {a['ampm_std_nodpd']:.2f} -> {a['ampm_std_dpd']:.2f} deg")
    print(f"    fig -> {a['fig']}")

    print("\n[4] Beam sweep (8-element ULA)")
    b = beam_sweep()
    print(f"    true AoA {b['true_aoa']:.0f} deg -> selected {b['selected']:.1f} deg "
          f"(error {b['pointing_error_deg']:+.1f} deg)")
    print(f"    beam gain loss vs ideal: {b['gain_loss_db']:.2f} dB")
    print(f"    fig -> {b['fig']}")
    print("=" * 70)