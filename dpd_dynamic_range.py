"""
ADC dynamic-range / saturation study for the observation receiver.

Demonstrates the headroom (backoff) trade-off:
  - Full-scale set too LOW  -> ADC saturates on signal peaks -> corrupted
    peak observations -> DPD cannot learn compression -> EVM floor rises.
  - Full-scale set too HIGH -> no clipping but quantisation step is coarse
    (effective bits wasted) -> quantisation-noise-limited EVM.
  - There is an OPTIMUM headroom near (PAPR + small margin).

Pluggable: uses dpd_core with the new saturating ADC model.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dpd_core as core


def dynamic_range_sweep(shape="rrc", beta=0.22, adc_bits=10, nsym=6000,
                        headrooms_db=None, savefig="fig_adc_dynrange.png"):
    if headrooms_db is None:
        headrooms_db = np.arange(2, 20.1, 1.0)

    core.set_seed(0)
    x, _ = core.make_waveform(nsym, shape=shape, beta=beta)
    papr = core.papr_db(x)

    evm_after, clip_frac = [], []
    for hr in headrooms_db:
        core.set_seed(0)  # identical waveform + noise draw each point
        x, _ = core.make_waveform(nsym, shape=shape, beta=beta)
        res = core.calibrate(x, adc_bits=adc_bits, fs_headroom_db=float(hr))
        evm_after.append(res["evm_after"])
        clip_frac.append(res["clip_trace"][-1])  # last-iteration clip fraction

    evm_after = np.array(evm_after)
    clip_frac = np.array(clip_frac)
    best_idx = np.argmin(evm_after)

    fig, ax1 = plt.subplots(figsize=(7.4, 4.5))
    ax1.plot(headrooms_db, evm_after, "o-", color="b", label="EVM after DPD")
    ax1.axvline(papr, color="g", ls="--", lw=1, label=f"waveform PAPR = {papr:.1f} dB")
    ax1.axvline(headrooms_db[best_idx], color="0.5", ls=":", lw=1,
                label=f"best headroom = {headrooms_db[best_idx]:.0f} dB")
    ax1.set_xlabel("ADC full-scale headroom above RMS (dB)")
    ax1.set_ylabel("EVM after DPD (dB)", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(headrooms_db, 100 * clip_frac, "s--", color="r", label="clipped samples")
    ax2.set_ylabel("clipped samples (%)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, fontsize=8, loc="upper center")
    plt.title(f"ADC dynamic-range trade-off ({adc_bits}-bit, {shape.upper()} beta={beta})")
    plt.tight_layout()
    plt.savefig(savefig, dpi=130)
    plt.close()

    return {"headrooms_db": headrooms_db, "evm_after": evm_after,
            "clip_frac": clip_frac, "papr": papr,
            "best_headroom_db": float(headrooms_db[best_idx]),
            "best_evm": float(evm_after[best_idx]), "fig": savefig}


if __name__ == "__main__":
    print("=" * 68)
    print("ADC DYNAMIC-RANGE / SATURATION STUDY")
    print("=" * 68)
    for bits in (8, 10, 12):
        r = dynamic_range_sweep(adc_bits=bits,
                                savefig=f"fig_adc_dynrange_{bits}b.png")
        print(f"\n{bits}-bit ADC   (waveform PAPR = {r['papr']:.2f} dB)")
        print(f"  best headroom : {r['best_headroom_db']:.0f} dB "
              f"-> EVM {r['best_evm']:.2f} dB")
        # show the extremes to illustrate both failure modes
        i_lo, i_hi = 0, -1
        print(f"  too low  ({r['headrooms_db'][i_lo]:.0f} dB): "
              f"EVM {r['evm_after'][i_lo]:.2f} dB, "
              f"clip {100*r['clip_frac'][i_lo]:.2f}%")
        print(f"  too high ({r['headrooms_db'][i_hi]:.0f} dB): "
              f"EVM {r['evm_after'][i_hi]:.2f} dB, "
              f"clip {100*r['clip_frac'][i_hi]:.2f}%")
    print("=" * 68)