"""
UL-gap DPD + power-calibration simulation, now driven by REALISTIC pulse
shaping (RRC / RC / Gaussian / sinc) so we can see how the pulse shape --
and therefore the PAPR -- affects how hard DPD has to work.

Reuses the same PA / observation-receiver / indirect-learning DPD as before;
only the waveform generator changed (proper upsample + filter).
"""

import numpy as np
from pulse_shaping import get_filter

rng = np.random.default_rng(0)

# ----------------------------------------------------------------------
# Waveform generation with a chosen pulse-shaping filter.
# ----------------------------------------------------------------------
def make_waveform(nsym, shape, sps=8, span=8, **filt_kw):
    syms = (rng.integers(0, 4, nsym) * 2 - 3) + 1j * (rng.integers(0, 4, nsym) * 2 - 3)
    syms = syms / np.sqrt((np.abs(syms) ** 2).mean())      # unit avg power
    up = np.zeros(nsym * sps, dtype=complex)
    up[::sps] = syms                                        # upsample (zero-stuff)
    h = get_filter(shape, sps=sps, span=span, **filt_kw)
    x = np.convolve(up, h, mode="same")
    x = x[span * sps:-span * sps]                           # trim filter edges
    x = x / np.sqrt((np.abs(x) ** 2).mean())               # renormalize avg power
    return x.astype(complex)


# ----------------------------------------------------------------------
# PA: memory polynomial + thermal drift (unchanged from before).
# ----------------------------------------------------------------------
class PowerAmplifier:
    def __init__(self):
        self.orders = [1, 3, 5]
        self.mem = 2
        self.coeff = {
            (1, 0): 1.00, (1, 1): 0.03 - 0.02j, (1, 2): -0.01,
            (3, 0): -0.12 + 0.05j, (3, 1): 0.02, (3, 2): 0.005,
            (5, 0): 0.03 - 0.01j, (5, 1): -0.004, (5, 2): 0.0,
        }
        self.temp = 0.0

    def heat(self, amount):
        self.temp += amount

    def _g_lin(self):
        return 10 ** ((-0.8 * self.temp) / 20)

    def _g_nl(self):
        return 1.0 + 0.30 * self.temp

    def amplify(self, x):
        y = np.zeros_like(x, dtype=complex)
        glin, gnl = self._g_lin(), self._g_nl()
        for k in self.orders:
            for m in range(self.mem + 1):
                a = self.coeff.get((k, m), 0.0)
                if a == 0.0:
                    continue
                xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
                term = a * xm * np.abs(xm) ** (k - 1)
                term = term * (glin if k == 1 else gnl)
                y += term
        return y


def mp_features(x, orders, mem):
    cols = []
    for k in orders:
        for m in range(mem + 1):
            xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
            cols.append(xm * np.abs(xm) ** (k - 1))
    return np.column_stack(cols)


def observation_receiver(y, snr_db=45.0, adc_bits=12):
    p = (np.abs(y) ** 2).mean()
    npow = p / (10 ** (snr_db / 10))
    noise = np.sqrt(npow / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
    yq = y + noise
    full = 4 * np.sqrt(p)
    step = full / (2 ** adc_bits)
    return step * np.round(yq / step)


def apply_dpd(x, w, orders, mem):
    return mp_features(x, orders, mem) @ w


def evm_db(ideal, actual):
    g = np.vdot(ideal, actual) / np.vdot(ideal, ideal)
    err = actual - g * ideal
    return 10 * np.log10((np.abs(err) ** 2).mean() / (np.abs(g * ideal) ** 2).mean())


def papr_db(x):
    return 10 * np.log10((np.abs(x) ** 2).max() / (np.abs(x) ** 2).mean())


# ----------------------------------------------------------------------
# Run the full DPD loop for one waveform and return diagnostics.
# ----------------------------------------------------------------------
def calibrate(x, n_iter=5, preheat=0.8):
    orders, mem = [1, 3, 5], 2
    pa = PowerAmplifier()
    pa.heat(preheat)

    y0 = pa.amplify(x)
    evm_before = evm_db(x, y0)

    w = None
    evm_trace = []
    for _ in range(n_iter):
        x_tx = x.copy() if w is None else apply_dpd(x, w, orders, mem)
        x_tx = x_tx * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_tx) ** 2).mean())
        y = pa.amplify(x_tx)
        pa.heat(0.02)
        y_obs = observation_receiver(y, snr_db=45.0, adc_bits=12)
        g_lin = np.vdot(y_obs, y_obs) / np.vdot(x_tx, y_obs)
        Phi = mp_features(y_obs / g_lin, orders, mem)
        w_new, *_ = np.linalg.lstsq(Phi, x_tx, rcond=None)
        w = w_new if w is None else 0.5 * w + 0.5 * w_new
        evm_trace.append(evm_db(x, y))

    x_pd = apply_dpd(x, w, orders, mem)
    x_pd = x_pd * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_pd) ** 2).mean())
    y_final = pa.amplify(x_pd)
    evm_after = evm_db(x, y_final)
    return evm_before, evm_after, evm_trace


# ----------------------------------------------------------------------
# Compare pulse shapes.
# ----------------------------------------------------------------------
def main():
    nsym = 4000
    configs = [
        ("gaussian BT=0.5", dict(shape="gaussian", bt=0.5)),
        ("gaussian BT=0.3", dict(shape="gaussian", bt=0.3)),
        ("rrc beta=0.35",   dict(shape="rrc", beta=0.35)),
        ("rrc beta=0.22",   dict(shape="rrc", beta=0.22)),
        ("rc  beta=0.22",   dict(shape="rc",  beta=0.22)),
        ("sinc",            dict(shape="sinc")),
    ]

    print("=" * 78)
    print("EFFECT OF PULSE SHAPE ON DPD PERFORMANCE (same PA, same preheat=0.8)")
    print("=" * 78)
    print(f"{'pulse shape':<18}{'PAPR':>7}{'EVM pre':>10}{'EVM post':>10}"
          f"{'improve':>9}{'converged?':>12}")
    print("-" * 78)

    for label, kw in configs:
        x = make_waveform(nsym, **kw)
        pk = papr_db(x)
        before, after, trace = calibrate(x)
        # crude convergence check: last two iters within 1 dB
        converged = "yes" if abs(trace[-1] - trace[-2]) < 1.0 else "no"
        print(f"{label:<18}{pk:>6.2f} {before:>9.2f} {after:>9.2f} "
              f"{before - after:>8.2f} {converged:>12}")

    print("-" * 78)
    print("Note: EVM in dB (more negative = better). 'improve' = pre - post (dB).")
    print("=" * 78)

    # Show a convergence trace for the two extremes
    print("\nConvergence trace (output EVM per iteration):")
    for label, kw in [("gaussian BT=0.3", dict(shape="gaussian", bt=0.3)),
                      ("sinc", dict(shape="sinc"))]:
        x = make_waveform(nsym, **kw)
        _, _, trace = calibrate(x)
        tr = "  ".join(f"{v:6.2f}" for v in trace)
        print(f"  {label:<18}: {tr}")


if __name__ == "__main__":
    main()