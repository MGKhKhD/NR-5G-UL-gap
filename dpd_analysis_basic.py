"""
Simulation of the essential transmit-chain self-calibration a UE performs
during an FR2 UL gap:

    (A) a nonlinear Power Amplifier (PA) with MEMORY and slow THERMAL DRIFT
    (B) an OBSERVATION RECEIVER that captures a noisy, delayed copy of the PA output
    (C) DPD coefficient estimation via the INDIRECT-LEARNING architecture
        (fit the post-inverse y->x with a memory polynomial, copy into pre-distorter)
    (D) a POWER-CALIBRATION step that measures actual output power and corrects
        the commanded gain so radiated power matches the target.

This is a behavioural/DSP model. It is NOT a 3GPP-specified algorithm (the standard
only defines the *gap*, not the vendor calibration inside it). It just illustrates
the mechanism described in the discussion.

Author: example for explanation purposes.
"""

import numpy as np

rng = np.random.default_rng(0)

# ----------------------------------------------------------------------
# Signal generation: a random QAM-like complex baseband waveform.
# This stands in for the "known reference waveform" the UE transmits in the gap.
# ----------------------------------------------------------------------
def make_waveform(n):
    # 16-QAM-ish symbols, oversampled a bit and mildly filtered to get a
    # realistic peaky (high-PAPR) envelope, which is what stresses a PA.
    syms = (rng.integers(0, 4, n) * 2 - 3) + 1j * (rng.integers(0, 4, n) * 2 - 3)
    syms = syms / np.sqrt((np.abs(syms) ** 2).mean())  # unit average power
    # simple pulse shaping via moving average (not a real RRC, just adds memory/PAPR)
    h = np.array([0.15, 0.7, 1.0, 0.7, 0.15])
    h = h / h.sum()
    x = np.convolve(syms, h, mode="same")
    return x.astype(complex)


# ----------------------------------------------------------------------
# General M-QAM constellation + waveform generator.
#   * square QAM  (M = 4, 16, 64, 256, ...): sqrt(M) x sqrt(M) grid
#   * cross  QAM  (M = 32, 128, 512, ...):   grid with the 4 corners removed
# Points sit on odd integers {-(L-1),...,-1,1,...,(L-1)} on each axis.
# ----------------------------------------------------------------------
def qam_constellation(M):
    k = int(round(np.log2(M)))
    if 2 ** k != M:
        raise ValueError(f"M={M} is not a power of two")
    if k % 2 == 0:
        # ---- square QAM ----
        L = int(round(np.sqrt(M)))
        levels = np.arange(-(L - 1), L, 2)
        I, Q = np.meshgrid(levels, levels)
        return (I.ravel() + 1j * Q.ravel()).astype(complex)
    # ---- cross QAM (k odd): start from a square grid, drop 4 corner blocks ----
    # side^2 - 4*c^2 = M, with side = 3*2^((k-3)/2), c = 2^((k-5)/2)
    side = 3 * 2 ** ((k - 3) // 2)
    c = max(1, 2 ** ((k - 5) // 2))
    levels = np.arange(-(side - 1), side, 2)
    I, Q = np.meshgrid(levels, levels)
    I, Q = I.ravel(), Q.ravel()
    thr = side - 2 * c + 1                 # magnitude threshold for a "corner"
    keep = ~((np.abs(I) >= thr) & (np.abs(Q) >= thr))
    return (I[keep] + 1j * Q[keep]).astype(complex)


def show_constellation(M_list=None, save_path=None):
    """Scatter-plot the M-QAM constellations produced by qam_constellation()."""
    import matplotlib.pyplot as plt

    if M_list is None:
        M_list = [4, 16, 32, 64, 128, 256]

    ncols = 3
    nrows = int(np.ceil(len(M_list) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, M in zip(axes, M_list):
        c = qam_constellation(M)
        k = int(round(np.log2(M)))
        shape = "square" if k % 2 == 0 else "cross"
        lim = max(np.abs(c.real).max(), np.abs(c.imag).max()) + 1
        ax.scatter(c.real, c.imag, s=18, color="tab:blue")
        ax.set_title(f"{M}-QAM  ({len(c)} pts, {shape})")
        ax.set_xlabel("In-phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)

    # hide any unused axes
    for ax in axes[len(M_list):]:
        ax.axis("off")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"Saved figure to {save_path}")
    plt.show()


def make_waveform_qam(n, M):
    """Same peaky-envelope waveform as make_waveform(), but for any M-QAM."""
    const = qam_constellation(M)
    syms = const[rng.integers(0, len(const), n)]
    syms = syms / np.sqrt((np.abs(syms) ** 2).mean())  # unit average power
    h = np.array([0.15, 0.7, 1.0, 0.7, 0.15])
    h = h / h.sum()
    x = np.convolve(syms, h, mode="same")
    return x.astype(complex)


# ----------------------------------------------------------------------
# (A) Power Amplifier model: memory polynomial + thermal state.
#
# Memory polynomial:
#     y[n] = sum_{k in K_orders} sum_{m in 0..M} a_{k,m} * x[n-m] * |x[n-m]|^(k-1)
#
# Thermal drift: a slowly varying "temperature" T scales the compression so that
# as the PA heats, gain sags and nonlinearity grows. The UE must re-estimate DPD
# to track this -- exactly why the calibration is repeated across gaps.
# ----------------------------------------------------------------------
class PowerAmplifier:
    def __init__(self):
        # "true" (unknown to the UE) PA coefficients: linear term + odd-order terms.
        # index by (order k, memory tap m).
        self.orders = [1, 3, 5]      # 1st (linear), 3rd, 5th order terms
        self.mem = 2                 # memory depth (taps 0..2)
        # base coefficients
        self.coeff = {
            (1, 0): 1.00, (1, 1): 0.03 - 0.02j, (1, 2): -0.01,
            (3, 0): -0.12 + 0.05j, (3, 1): 0.02, (3, 2): 0.005,
            (5, 0): 0.03 - 0.01j, (5, 1): -0.004, (5, 2): 0.0,
        }
        self.temp = 0.0  # thermal state, 0 = cold

    def heat(self, amount):
        """Advance thermal state (called as the PA keeps transmitting)."""
        self.temp += amount

    def _thermal_factor_linear(self):
        # gain sags as it heats: up to ~ -0.8 dB at temp=1.0
        return 10 ** ((-0.8 * self.temp) / 20)

    def _thermal_factor_nl(self):
        # nonlinearity grows ~30% hotter
        return 1.0 + 0.30 * self.temp

    def amplify(self, x):
        y = np.zeros_like(x, dtype=complex)
        glin = self._thermal_factor_linear()
        gnl = self._thermal_factor_nl()
        for k in self.orders:
            for m in range(self.mem + 1):
                a = self.coeff.get((k, m), 0.0)
                if a == 0.0:
                    continue
                xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
                term = a * xm * np.abs(xm) ** (k - 1)
                if k == 1:
                    term = term * glin
                else:
                    term = term * gnl
                y += term
        return y


# ----------------------------------------------------------------------
# Memory-polynomial feature builder (shared by DPD apply and DPD estimation).
# Produces the regression matrix Phi whose columns are x[n-m]*|x[n-m]|^(k-1).
# ----------------------------------------------------------------------
def mp_features(x, orders, mem):
    cols = []
    for k in orders:
        for m in range(mem + 1):
            xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
            cols.append(xm * np.abs(xm) ** (k - 1))
    return np.column_stack(cols)  # shape (N, num_coeffs)


# ----------------------------------------------------------------------
# (B) Observation receiver: capture PA output with delay + thermal/quantization
# noise + finite SNR. This is the coupler + feedback ADC path.
# ----------------------------------------------------------------------
def observation_receiver(y, snr_db=45.0, adc_bits=12):
    # add AWGN for finite observation SNR
    p = (np.abs(y) ** 2).mean()
    npow = p / (10 ** (snr_db / 10))
    noise = np.sqrt(npow / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
    yq = y + noise
    # simple uniform quantization to emulate the feedback ADC
    full = 4 * np.sqrt(p)
    step = full / (2 ** adc_bits)
    # yq = step * np.round(yq / step)

    clip = full - step / 2
    yq = np.clip(yq.real, -clip, clip) + 1j * np.clip(yq.imag, -clip, clip)
    yq = step * np.round(yq / step)
    return yq


# ----------------------------------------------------------------------
# (C) DPD estimation, indirect-learning:
# Fit coefficients w such that   x ~= Phi(y_norm) @ w   (post-inverse),
# then USE w as the pre-distorter:  x_pd = Phi(x) @ w.
# y is normalized by the estimated linear gain so the inverse is well-scaled.
# ----------------------------------------------------------------------
def estimate_dpd(x_in, y_obs, orders, mem):
    g_lin = np.vdot(x_in, y_obs) / np.vdot(x_in, x_in)  # complex scalar LS gain
    y_norm = y_obs / g_lin
    Phi = mp_features(y_norm, orders, mem)
    # least squares: minimize || x_in - Phi w ||
    w, *_ = np.linalg.lstsq(Phi, x_in, rcond=None)
    return w, g_lin


def apply_dpd(x, w, orders, mem):
    Phi = mp_features(x, orders, mem)
    return Phi @ w


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def evm_db(ideal, actual):
    # align average power, then measure error vector magnitude
    g = np.vdot(ideal, actual) / np.vdot(ideal, ideal)
    err = actual - g * ideal
    return 10 * np.log10((np.abs(err) ** 2).mean() / (np.abs(g * ideal) ** 2).mean())


def power_dbm(x, ref=1.0):
    return 10 * np.log10((np.abs(x) ** 2).mean() / ref + 1e-30)


# ----------------------------------------------------------------------
# The UL-gap calibration loop
# ----------------------------------------------------------------------
def run():
    orders = [1, 3, 5]
    mem = 2
    N = 8000

    pa = PowerAmplifier()
    # simulate that the PA has already heated from prior UL transmission
    pa.heat(0.8)

    x = make_waveform(N)

    # target output power (arbitrary linear ref); UE wants to hit this after cal
    target_pout_db = power_dbm(x) + 0.0  # aim to preserve unit gain nominally

    print("=" * 66)
    print("UL-GAP TRANSMIT-CHAIN SELF-CALIBRATION SIMULATION")
    print("=" * 66)
    print(f"Waveform PAPR: {10*np.log10((np.abs(x)**2).max()/(np.abs(x)**2).mean()):.2f} dB")
    print(f"PA thermal state at gap start: {pa.temp:.2f}\n")

    # ---- Baseline: transmit with NO DPD -------------------------------
    y0 = pa.amplify(x)
    print("Before calibration (no DPD):")
    print(f"  EVM             : {evm_db(x, y0):6.2f} dB")
    print(f"  Output power     : {power_dbm(y0):6.2f} dB (rel)")
    print(f"  Power error vs tgt: {power_dbm(y0)-target_pout_db:+6.2f} dB\n")

    # ---- Iterative DPD estimation over successive gap "captures" ------
    # Each iteration = one pass using more/again UL-slot transmit time.
    # This mirrors 'more UL slots -> better convergence'.
    #
    # Indirect learning done correctly:
    #   1. drive PA with the CURRENT best pre-distorted signal
    #   2. observe the output
    #   3. re-fit the post-inverse from the *actual drive* -> desired output
    #   4. report EVM of the LINEARIZED OUTPUT (the thing we care about)
    w = None
    n_iter = 4
    print("Iterative DPD estimation (each pass = more UL-slot capture time):")
    for it in range(1, n_iter + 1):
        # 1. build current drive signal
        if w is None:
            x_tx = x.copy()
        else:
            x_tx = apply_dpd(x, w, orders, mem)
        # keep drive power equal to reference average power
        x_tx = x_tx * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_tx) ** 2).mean())

        # 2. transmit + observe
        y = pa.amplify(x_tx)
        pa.heat(0.02)  # slight continued heating while we calibrate
        y_obs = observation_receiver(y, snr_db=45.0, adc_bits=12)

        # 3. indirect learning update:
        #    fit mapping (actual drive x_tx) <- (observed output y_obs),
        #    i.e. the post-inverse evaluated at the real operating point.
        g_lin = np.vdot(y_obs, y_obs) / np.vdot(x_tx, y_obs)  # output->input scale
        y_norm = y_obs * (g_lin)  # bring observed output toward input scale
        Phi = mp_features(y_norm / g_lin, orders, mem)
        w_new, *_ = np.linalg.lstsq(Phi, x_tx, rcond=None)
        # relax update (helps stability with observation noise)
        w = w_new if w is None else 0.5 * w + 0.5 * w_new

        # 4. report EVM of the linearized OUTPUT vs ideal input
        print(f"  iter {it}: output EVM = {evm_db(x, y):6.2f} dB   "
              f"(obs g_lin={np.abs(g_lin):.3f})")

    # ---- Final transmit with converged DPD ---------------------------
    x_pd = apply_dpd(x, w, orders, mem)
    x_pd = x_pd * (np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_pd) ** 2).mean()))
    y_final = pa.amplify(x_pd)
    print("\nAfter DPD linearization:")
    print(f"  EVM             : {evm_db(x, y_final):6.2f} dB")

    # ---- (D) Power calibration ---------------------------------------
    # Measure actual output power via observation receiver, compute gain
    # correction so radiated power matches the target, then apply it.
    y_obs_final = observation_receiver(y_final, snr_db=45.0)
    measured = power_dbm(y_obs_final)
    err_db = measured - target_pout_db
    corr_lin = 10 ** (-err_db / 20)
    y_cal = pa.amplify(x_pd * corr_lin)
    print("\nPower calibration:")
    print(f"  Measured output   : {measured:+6.2f} dB (rel)")
    print(f"  Power error before : {err_db:+6.2f} dB")
    print(f"  Applied correction : {20*np.log10(corr_lin):+6.2f} dB")
    print(f"  Power error after  : {power_dbm(y_cal)-target_pout_db:+6.2f} dB")

    print("\nSummary:")
    print(f"  EVM improvement   : {evm_db(x,y0):.2f} dB  ->  {evm_db(x,y_final):.2f} dB")
    print(f"  Power error        : {power_dbm(y0)-target_pout_db:+.2f} dB  ->  "
          f"{power_dbm(y_cal)-target_pout_db:+.2f} dB")
    print("=" * 66)


# ----------------------------------------------------------------------
# Experiment: how does observation-receiver SNR affect calibration quality?
#
# The feedback/observation path (coupler + ADC) has finite SNR. A noisier
# observation means:
#   * the DPD least-squares fit is corrupted  -> less EVM improvement,
#   * the measured output power is corrupted   -> larger residual power error.
# run_1() sweeps the observation SNR and plots both effects.
# ----------------------------------------------------------------------
def _calibrate_at_snr(snr_db, orders, mem, N, n_iter, heat0, M=16):
    """Run the full DPD + power-cal pipeline at a given observation SNR / QAM.

    Returns (evm_before, evm_after, perr_before, perr_after) in dB, where the
    'before' values are the uncalibrated baseline and 'after' values are the
    result of the iterative DPD + power calibration.
    """
    pa = PowerAmplifier()
    pa.heat(heat0)                       # start from the same warm state as run()
    x = make_waveform_qam(N, M)
    target_pout_db = power_dbm(x)        # preserve nominal unit gain

    # ---- baseline: no DPD, no power correction (independent of SNR) ----
    y0 = pa.amplify(x)
    evm_before = evm_db(x, y0)
    perr_before = power_dbm(y0) - target_pout_db

    # ---- iterative indirect-learning DPD (same update as run()) --------
    w = None
    for _ in range(n_iter):
        x_tx = x.copy() if w is None else apply_dpd(x, w, orders, mem)
        x_tx = x_tx * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_tx) ** 2).mean())

        y = pa.amplify(x_tx)
        pa.heat(0.02)                    # slight continued heating during cal
        y_obs = observation_receiver(y, snr_db=snr_db)

        g_lin = np.vdot(y_obs, y_obs) / np.vdot(x_tx, y_obs)
        Phi = mp_features(y_obs / g_lin, orders, mem)
        w_new, *_ = np.linalg.lstsq(Phi, x_tx, rcond=None)
        w = w_new if w is None else 0.5 * w + 0.5 * w_new

    # ---- final transmit with converged DPD -----------------------------
    x_pd = apply_dpd(x, w, orders, mem)
    x_pd = x_pd * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_pd) ** 2).mean())
    y_final = pa.amplify(x_pd)
    evm_after = evm_db(x, y_final)

    # ---- power calibration using the (noisy) observation --------------
    y_obs_final = observation_receiver(y_final, snr_db=snr_db)
    err_db = power_dbm(y_obs_final) - target_pout_db
    corr_lin = 10 ** (-err_db / 20)
    y_cal = pa.amplify(x_pd * corr_lin)
    perr_after = power_dbm(y_cal) - target_pout_db

    return evm_before, evm_after, perr_before, perr_after


def run_1(snr_list=None, n_trials=6, N=4000, n_iter=4, heat0=0.8, save_path=None):
    """Sweep observation SNR and plot EVM improvement and power error vs SNR."""
    import matplotlib.pyplot as plt

    orders = [1, 3, 5]
    mem = 2
    if snr_list is None:
        snr_list = np.arange(10, 56, 5)  # observation SNR sweep, dB
    snr_list = np.asarray(snr_list, dtype=float)

    # accumulate metrics, averaging over Monte-Carlo trials per SNR point
    evm_before = np.zeros(len(snr_list))
    evm_after = np.zeros(len(snr_list))
    perr_before = np.zeros(len(snr_list))
    perr_after = np.zeros(len(snr_list))

    print("=" * 66)
    print("EXPERIMENT run_1: calibration quality vs observation SNR")
    print("=" * 66)
    print(f"{'SNR(dB)':>8} | {'EVM b/a (dB)':>18} | {'|Perr| b/a (dB)':>18}")
    print("-" * 66)

    for i, snr in enumerate(snr_list):
        eb = ea = pb = pa_ = 0.0
        for _ in range(n_trials):
            e0, e1, p0, p1 = _calibrate_at_snr(snr, orders, mem, N, n_iter, heat0)
            eb += e0; ea += e1
            pb += abs(p0); pa_ += abs(p1)
        evm_before[i] = eb / n_trials
        evm_after[i] = ea / n_trials
        perr_before[i] = pb / n_trials
        perr_after[i] = pa_ / n_trials
        print(f"{snr:8.0f} | {evm_before[i]:8.2f} ->{evm_after[i]:7.2f} | "
              f"{perr_before[i]:8.2f} ->{perr_after[i]:7.2f}")

    print("=" * 66)

    # ---- plots ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # (1) EVM before/after DPD; the gap between them is the "improvement"
    ax1.plot(snr_list, evm_before, "o--", color="tab:red", label="before DPD")
    ax1.plot(snr_list, evm_after, "o-", color="tab:green", label="after DPD")
    ax1.fill_between(snr_list, evm_after, evm_before, color="tab:green",
                     alpha=0.12, label="improvement")
    ax1.set_xlabel("Observation SNR (dB)")
    ax1.set_ylabel("EVM (dB)   [lower is better]")
    ax1.set_title("EVM improvement vs observation SNR")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # (2) residual power error, magnitude, before/after calibration
    ax2.plot(snr_list, perr_before, "o--", color="tab:red",
             label="before cal")
    ax2.plot(snr_list, perr_after, "o-", color="tab:blue",
             label="after cal")
    ax2.set_xlabel("Observation SNR (dB)")
    ax2.set_ylabel("|Power error| vs target (dB)")
    ax2.set_title("Power error vs observation SNR")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"Saved figure to {save_path}")
    plt.show()

    return {
        "snr": snr_list,
        "evm_before": evm_before,
        "evm_after": evm_after,
        "perr_before": perr_before,
        "perr_after": perr_after,
    }


# ----------------------------------------------------------------------
# Experiment: how do EVM and power error depend on the QAM order, at a
# few fixed observation-SNR values? Higher-order QAM has a peakier envelope
# (higher PAPR), which stresses the PA harder and makes linearization/power
# measurement more sensitive to observation noise.
# ----------------------------------------------------------------------
def run_2(M_list=None, snr_list=None, n_trials=6, N=4000, n_iter=4,
          heat0=0.8, save_path=None):
    """Sweep QAM order (x-axis) for several fixed SNRs (one curve each)."""
    import matplotlib.pyplot as plt

    orders = [1, 3, 5]
    mem = 2
    if M_list is None:
        M_list = [4, 16, 32, 64, 128, 256]
    if snr_list is None:
        snr_list = [10, 20, 30, 40]

    # evm[s, m] and perr[s, m] = post-calibration metrics
    evm = np.zeros((len(snr_list), len(M_list)))
    perr = np.zeros((len(snr_list), len(M_list)))

    print("=" * 66)
    print("EXPERIMENT run_2: EVM & power error vs QAM order, per SNR")
    print("=" * 66)
    for si, snr in enumerate(snr_list):
        print(f"\nSNR = {snr} dB")
        print(f"{'M-QAM':>7} | {'EVM after (dB)':>15} | {'|Perr| after (dB)':>18}")
        print("-" * 48)
        for mi, M in enumerate(M_list):
            e_acc = p_acc = 0.0
            for _ in range(n_trials):
                _, e1, _, p1 = _calibrate_at_snr(
                    snr, orders, mem, N, n_iter, heat0, M=M)
                e_acc += e1
                p_acc += abs(p1)
            evm[si, mi] = e_acc / n_trials
            perr[si, mi] = p_acc / n_trials
            print(f"{M:7d} | {evm[si, mi]:15.2f} | {perr[si, mi]:18.2f}")
    print("=" * 66)

    # ---- plots: x-axis = QAM order (log2 spacing), one curve per SNR ----
    x_pos = np.log2(M_list)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for si, snr in enumerate(snr_list):
        ax1.plot(x_pos, evm[si], "o-", label=f"SNR {snr} dB")
        ax2.plot(x_pos, perr[si], "o-", label=f"SNR {snr} dB")

    for ax in (ax1, ax2):
        ax.set_xlabel("QAM order M")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(m) for m in M_list])
        ax.grid(True, alpha=0.3)
        ax.legend(title="observation")
    ax1.set_ylabel("EVM after DPD (dB)   [lower is better]")
    ax1.set_title("EVM vs QAM order")
    ax2.set_ylabel("|Power error| after cal (dB)")
    ax2.set_title("Power error vs QAM order")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"Saved figure to {save_path}")
    plt.show()

    return {"M": np.asarray(M_list), "snr": np.asarray(snr_list),
            "evm": evm, "perr": perr}


if __name__ == "__main__":
    #run()
    run_1()
    #run_2()