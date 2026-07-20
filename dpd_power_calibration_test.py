"""
Experiment: impact of power calibration mode on the DPD chain.

Compares three modes over a sweep of drive level (how hard the PA is pushed
into compression, set via preheat which raises gain sag + nonlinearity growth,
and via an input-scale factor):

  1. none         - DPD only, no power calibration (baseline)
  2. sequential   - DPD, then power_calibrate() on the linearised chain
  3. interleaved  - per-iteration scalar power correction inside the DPD loop

Metrics per mode: EVM after (dB), achieved output-power error vs target (dB),
and iterations-to-converge for the power step (sequential mode).

Key expected findings:
  - EVM is set mainly by DPD; power-cal mainly fixes the LEVEL, not the shape.
  - Sequential power-cal converges in ~1 step when the chain is linearised,
    more when the PA is pushed into compression.
  - Without power-cal the output power drifts from target (esp. as the PA sags
    with heat); with power-cal it is driven back onto target.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dpd_core as core


def _out_power_db(pa, drive):
    y = pa.amplify(drive)
    return 10 * np.log10((np.abs(y) ** 2).mean() + 1e-30)


def run_once(preheat, shape="rrc", beta=0.22, nsym=4000, seed=0):
    """Run all three modes on the same waveform/PA state; return metrics."""
    out = {}
    # target = output power of the raw input at unit drive, at this PA state
    core.set_seed(seed)
    x, _ = core.make_waveform(nsym, shape=shape, beta=beta)
    pa_ref = core.PowerAmplifier(); pa_ref.heat(preheat)
    tgt_db = _out_power_db(pa_ref, x)

    for mode in (None, "sequential", "interleaved"):
        core.set_seed(seed)
        xx, _ = core.make_waveform(nsym, shape=shape, beta=beta)
        r = core.calibrate(xx, preheat=preheat, power_cal=mode,
                           target_power_db=tgt_db)
        # final radiated signal + achieved power error
        if mode == "sequential":
            y_final = r["y_powercal"]; drive = r["x_pd_powercal"]
            iters = r["power_cal"]["iters"]
        elif mode == "interleaved":
            y_final = r["y_dpd"]; drive = r["x_pd"]
            iters = None
        else:
            y_final = r["y_dpd"]; drive = r["x_pd"]
            iters = None
        p_err = 10 * np.log10((np.abs(y_final) ** 2).mean() + 1e-30) - tgt_db
        key = mode or "none"
        out[key] = {"evm": r["evm_after"], "p_err_db": p_err, "iters": iters}
    return out, tgt_db


def sweep(preheats=(0.0, 0.4, 0.8, 1.2, 1.6), savefig="fig_powercal_compare.png"):
    rows = []
    for ph in preheats:
        m, tgt = run_once(ph)
        rows.append((ph, m))

    modes = ["none", "sequential", "interleaved"]
    colors = {"none": "#5F5E5A", "sequential": "#185FA5", "interleaved": "#0F6E56"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    phs = [r[0] for r in rows]
    for mode in modes:
        ax1.plot(phs, [r[1][mode]["evm"] for r in rows], "o-",
                 color=colors[mode], label=mode)
        ax2.plot(phs, [r[1][mode]["p_err_db"] for r in rows], "o-",
                 color=colors[mode], label=mode)
    ax1.set_xlabel("preheat (PA drift / compression)")
    ax1.set_ylabel("EVM after (dB)")
    ax1.set_title("EVM: set by DPD, ~unaffected by power-cal mode")
    ax1.grid(alpha=0.3); ax1.legend(fontsize=8)
    ax2.axhline(0, color="k", ls="--", lw=0.8)
    ax2.set_xlabel("preheat (PA drift / compression)")
    ax2.set_ylabel("output power error vs target (dB)")
    ax2.set_title("Power error: power-cal drives it to ~0")
    ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(savefig, dpi=140, bbox_inches="tight")
    plt.close()
    return rows, savefig


if __name__ == "__main__":
    print("=" * 74)
    print("POWER CALIBRATION MODE COMPARISON")
    print("=" * 74)
    rows, fig = sweep()
    print(f"\n{'preheat':>8}{'mode':>13}{'EVM(dB)':>10}{'Perr(dB)':>10}{'iters':>7}")
    print("-" * 50)
    for ph, m in rows:
        for mode in ("none", "sequential", "interleaved"):
            d = m[mode]
            it = "" if d["iters"] is None else d["iters"]
            print(f"{ph:>8.1f}{mode:>13}{d['evm']:>10.2f}"
                  f"{d['p_err_db']:>10.2f}{str(it):>7}")
    print("=" * 74)
    print(f"figure -> {fig}")
    print("\nReading: EVM columns are ~equal across modes (DPD fixes shape);")
    print("Perr shrinks to ~0 with sequential/interleaved (power-cal fixes level);")
    print("'none' shows the uncorrected power error that grows with compression.")

    # ---- scenario where power-cal genuinely matters: an explicit level offset
    print("\n" + "=" * 74)
    print("SCENARIO: a +3 dB target offset the DPD loop does NOT self-correct")
    print("=" * 74)
    core.set_seed(0)
    x, _ = core.make_waveform(4000, shape="rrc", beta=0.22)
    pa_ref = core.PowerAmplifier(); pa_ref.heat(0.8)
    tgt_db = _out_power_db(pa_ref, x) + 3.0   # ask for 3 dB MORE output power
    print(f"{'mode':>13}{'EVM(dB)':>10}{'Perr(dB)':>10}{'iters':>7}")
    print("-" * 42)
    for mode in (None, "sequential", "interleaved"):
        core.set_seed(0)
        xx, _ = core.make_waveform(4000, shape="rrc", beta=0.22)
        r = core.calibrate(xx, preheat=0.8, power_cal=mode, target_power_db=tgt_db)
        if mode == "sequential":
            y = r["y_powercal"]; iters = r["power_cal"]["iters"]
        else:
            y = r["y_dpd"]; iters = ""
        perr = 10 * np.log10((np.abs(y) ** 2).mean() + 1e-30) - tgt_db
        print(f"{(mode or 'none'):>13}{r['evm_after']:>10.2f}{perr:>10.2f}{str(iters):>7}")
    print("=" * 74)
    print("Here 'none' misses the target by ~3 dB; power-cal modes hit it.")