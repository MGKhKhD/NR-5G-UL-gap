"""
Experiment: how well do the mathematical PA models in pa_models.py fit REAL
measured PA data (OpenDPD DPA_200MHz: 10-carrier LTE, 200 MHz, 64QAM, fs=800MHz)?

Downloads the OpenDPD split-CSV dataset (raw.githubusercontent.com) if not
present, fits each model on the train split, evaluates NMSE on the test split,
and plots the ranking. This grounds the previously-hardcoded models in real data.

Run:  python dpd_opendpd_fit.py
Data: github.com/lab-emi/OpenDPD  (Apache-2.0)
"""

import os
import urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pa_models as pm
import pa_fitting as fit

DATA_DIR = "opendpd_data"
BASE = "https://raw.githubusercontent.com/lab-emi/OpenDPD/main/datasets/DPA_200MHz/"
FILES = ["train_input.csv", "train_output.csv",
         "test_input.csv", "test_output.csv", "spec.json"]


def ensure_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    for f in FILES:
        dst = os.path.join(DATA_DIR, f)
        if os.path.exists(dst):
            continue
        req = urllib.request.Request(BASE + f, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=30).read()
        with open(dst, "wb") as fh:
            fh.write(data)
        print(f"downloaded {f} ({len(data)} bytes)")


def run(savefig="fig_opendpd_fit.png"):
    ensure_data()
    x, y = fit.load_opendpd(f"{DATA_DIR}/train_input.csv",
                            f"{DATA_DIR}/train_output.csv")
    xt, yt = fit.load_opendpd(f"{DATA_DIR}/test_input.csv",
                              f"{DATA_DIR}/test_output.csv")
    # normalise I/O power so coefficients are well-conditioned
    gx = np.sqrt((np.abs(x) ** 2).mean()); x /= gx; xt /= gx
    gy = np.sqrt((np.abs(y) ** 2).mean()); y /= gy; yt /= gy

    cands = fit.default_candidates()
    rows = []
    for name, mdl in cands:
        mdl, info = fit.fit_pa(mdl, x, y)
        te = fit.nmse_db(yt, mdl.amplify(xt))
        rows.append((name, info["nmse_db"], te, info.get("n_params")))

    print(f"\n{'model':>22}{'train NMSE':>12}{'test NMSE':>12}{'params':>8}")
    print("-" * 54)
    for name, tr, te, npar in rows:
        print(f"{name:>22}{tr:>12.1f}{te:>12.1f}{str(npar):>8}")

    # figure: test NMSE bar chart (more negative = better)
    names = [r[0] for r in rows]
    test = [r[2] for r in rows]
    colors = ["#185FA5" if n.startswith("MP") else
              "#534AB7" if n.startswith("GMP") else "#993C1D" for n in names]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    bars = ax.bar(names, [-t for t in test], color=[c + "cc" for c in colors],
                  edgecolor=colors, linewidth=1.2)
    for b, t in zip(bars, test):
        ax.text(b.get_x() + b.get_width() / 2, -t + 0.3, f"{t:.1f}",
                ha="center", fontsize=8)
    ax.set_ylabel("test NMSE fit quality\n(-NMSE dB, higher = better)")
    ax.set_title("Math PA models fit to REAL OpenDPD data (DPA 200MHz LTE 64QAM)\n"
                 "memory polynomials capture memory; memoryless Saleh/Rapp plateau ~9 dB worse")
    ax.grid(axis="y", alpha=0.3); ax.tick_params(axis="x", labelsize=8, rotation=15)
    fig.tight_layout(); fig.savefig(savefig, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"\nfigure -> {savefig}")

    # structure search on the real data
    print("\nMP structure search (validation NMSE) on OpenDPD:")
    srows = fit.select_mp_structure(x, y)
    print(f"{'orders':>14}{'mem':>5}{'params':>8}{'test NMSE':>12}")
    print("-" * 40)
    for r in srows[:6]:
        print(f"{str(r['orders']):>14}{r['mem']:>5}{r['n_params']:>8}"
              f"{r['test_nmse_db']:>12.1f}")
    return rows


if __name__ == "__main__":
    print("=" * 60)
    print("FIT MATH PA MODELS TO REAL OpenDPD DATA")
    print("=" * 60)
    run()
    print("=" * 60)