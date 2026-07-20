"""
Shared core components for the UL-gap DPD simulation, factored out so the
analysis add-ons (ACLR/spectrum, PAPR sweep, AM/AM-AM/PM, beam sweep) can
import and reuse exactly the same PA, observation receiver, feature builder,
DPD estimator, and metrics.
"""

import numpy as np
from pulse_shaping import get_filter

_rng = np.random.default_rng(0)


def set_seed(seed):
    global _rng
    _rng = np.random.default_rng(seed)


# ---------------- waveform ----------------
def make_waveform(nsym, shape, sps=8, span=8, **filt_kw):
    syms = (_rng.integers(0, 4, nsym) * 2 - 3) + 1j * (_rng.integers(0, 4, nsym) * 2 - 3)
    syms = syms / np.sqrt((np.abs(syms) ** 2).mean())
    up = np.zeros(nsym * sps, dtype=complex)
    up[::sps] = syms
    h = get_filter(shape, sps=sps, span=span, **filt_kw)
    x = np.convolve(up, h, mode="same")
    x = x[span * sps:-span * sps]
    x = x / np.sqrt((np.abs(x) ** 2).mean())
    return x.astype(complex), sps


# ---------------- PA ----------------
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
                y += term * (glin if k == 1 else gnl)
        return y


# ---------------- features / DPD ----------------
def mp_features(x, orders, mem):
    cols = []
    for k in orders:
        for m in range(mem + 1):
            xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
            cols.append(xm * np.abs(xm) ** (k - 1))
    return np.column_stack(cols)


def observation_receiver(y, snr_db=45.0, adc_bits=12, fs_headroom_db=12.0,
                         report_clip=False):
    """Observation-receiver model: AWGN + finite-dynamic-range ADC.

    The ADC has a finite full-scale (FS) set `fs_headroom_db` above the signal
    RMS. Samples beyond +/-FS SATURATE (clip) to the rail -- a real ADC cannot
    output codes outside its range. This models the dynamic-range / backoff
    trade-off:
      - small headroom  -> finer quantisation (more effective bits) but peaks clip
      - large headroom   -> no clipping but coarser quantisation (wasted range)

    Parameters
    ----------
    snr_db        : thermal/observation SNR (AWGN).
    adc_bits      : ADC resolution in bits.
    fs_headroom_db: full-scale set this many dB above signal RMS
                    (a.k.a. ADC backoff). Typical loading ~ PAPR + margin.
    report_clip   : if True, also return the fraction of clipped samples.
    """
    p = (np.abs(y) ** 2).mean()
    rms = np.sqrt(p)
    npow = p / (10 ** (snr_db / 10))
    noise = np.sqrt(npow / 2) * (_rng.standard_normal(len(y)) + 1j * _rng.standard_normal(len(y)))
    yq = y + noise

    # full-scale amplitude per I/Q rail, set fs_headroom_db above RMS
    full = rms * 10 ** (fs_headroom_db / 20)
    step = 2 * full / (2 ** adc_bits)          # step spans [-full, +full]

    def quantise_clip(v):
        # SATURATE first (hard clip to the rails), then quantise
        v_clip = np.clip(v, -full, full)
        codes = np.round(v_clip / step)
        # clamp codes to valid ADC code range as well
        cmax = 2 ** (adc_bits - 1) - 1
        codes = np.clip(codes, -cmax - 1, cmax)
        return codes * step, v_clip

    i_q, i_clip = quantise_clip(yq.real)
    q_q, q_clip = quantise_clip(yq.imag)
    out = i_q + 1j * q_q

    if report_clip:
        clipped = np.mean((np.abs(yq.real) > full) | (np.abs(yq.imag) > full))
        return out, clipped
    return out


def apply_dpd(x, w, orders, mem):
    return mp_features(x, orders, mem) @ w


# ---------------- power calibration ----------------
def measure_power_db(pa, drive, snr_db=45.0, adc_bits=12, fs_headroom_db=12.0):
    """Average output power (dB, arbitrary ref) measured THROUGH the observation
    receiver -- so ADC/noise effects are included, as a real UE would see it."""
    y = pa.amplify(drive)
    y_obs = observation_receiver(y, snr_db=snr_db, adc_bits=adc_bits,
                                 fs_headroom_db=fs_headroom_db)
    return 10 * np.log10((np.abs(y_obs) ** 2).mean() + 1e-30)


def power_calibrate(pa, drive, target_power_db=None, snr_db=45.0, adc_bits=12,
                    fs_headroom_db=12.0, max_iter=10, tol_db=0.1,
                    max_boost_db=12.0):
    """Iteratively scale the drive so the PA OUTPUT power hits a target.

    Fixed-point step: measure output power P_meas, error e = P_meas - P_tgt,
    apply scale *= 10^(-e/20). This is EXACT in one shot only when the chain
    gain is flat (linear / already-DPD-linearised); on a compressing PA the
    loop gain is < 1 near saturation, so it iterates to convergence. A boost
    clamp prevents chasing a physically-unreachable target into saturation.

    Parameters
    ----------
    pa              : a PA with .amplify(); UNCHANGED except its thermal state
                      is not advanced here (measurement only).
    drive           : the (already pre-distorted, if any) complex drive signal.
    target_power_db : desired output power (dB, same ref as measure_power_db).
                      Default None -> match the drive's own average power level
                      measured through the chain at unit scale.
    max_iter        : max fixed-point iterations.
    tol_db          : stop when |error| < tol_db.
    max_boost_db    : clamp on cumulative drive scaling (+/-), saturation guard.

    Returns dict: scale (applied to drive), p_meas_db (achieved), iters,
    converged (bool), saturated (bool), trace (list of measured power).
    """
    # default target: output power at unit drive scale
    if target_power_db is None:
        target_power_db = measure_power_db(pa, drive, snr_db, adc_bits,
                                           fs_headroom_db)

    scale = 1.0
    trace = []
    converged = False
    for _ in range(max_iter):
        p_meas = measure_power_db(pa, scale * drive, snr_db, adc_bits,
                                  fs_headroom_db)
        trace.append(p_meas)
        e = p_meas - target_power_db
        if abs(e) < tol_db:
            converged = True
            break
        # fixed-point update; clamp cumulative scale to +/- max_boost_db
        scale *= 10 ** (-e / 20)
        scale = float(np.clip(scale, 10 ** (-max_boost_db / 20),
                              10 ** (max_boost_db / 20)))
    saturated = (not converged) and (
        scale >= 10 ** (max_boost_db / 20) - 1e-9)
    return {"scale": scale, "p_meas_db": trace[-1] if trace else None,
            "target_db": target_power_db, "iters": len(trace),
            "converged": converged, "saturated": saturated, "trace": trace}


def calibrate(x, n_iter=5, preheat=0.8, snr_db=45.0, adc_bits=12,
              fs_headroom_db=12.0, power_cal=None, target_power_db=None):
    """Run the indirect-learning DPD loop. Returns dict of results.

    power_cal : None (default, OFF -> bit-identical to the original loop),
                "sequential" (run power_calibrate AFTER the DPD loop, on the
                DPD-linearised chain), or "interleaved" (apply a per-iteration
                scalar power correction inside the DPD loop).
    target_power_db : desired output power for calibration; None -> match the
                input signal's average output power at unit drive (per the
                chosen default in power_calibrate / measure_power_db).
    """
    orders, mem = [1, 3, 5], 2
    pa = PowerAmplifier()
    pa.heat(preheat)

    y0 = pa.amplify(x)
    w = None
    evm_trace = []
    clip_trace = []
    # target output power: default = output power of the raw input at unit drive
    if target_power_db is None:
        tgt_db = 10 * np.log10((np.abs(y0) ** 2).mean() + 1e-30)
    else:
        tgt_db = target_power_db
    pcal_scale = 1.0  # cumulative interleaved power-correction scale
    for _ in range(n_iter):
        x_tx = x.copy() if w is None else apply_dpd(x, w, orders, mem)
        x_tx = x_tx * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_tx) ** 2).mean())
        if power_cal == "interleaved":
            x_tx = x_tx * pcal_scale
        y = pa.amplify(x_tx)
        pa.heat(0.02)
        if power_cal == "interleaved":
            # one fixed-point power step per DPD iteration
            p_meas = 10 * np.log10((np.abs(y) ** 2).mean() + 1e-30)
            pcal_scale *= 10 ** (-(p_meas - tgt_db) / 20)
        y_obs, clipped = observation_receiver(
            y, snr_db=snr_db, adc_bits=adc_bits,
            fs_headroom_db=fs_headroom_db, report_clip=True)
        clip_trace.append(clipped)
        g_lin = np.vdot(y_obs, y_obs) / np.vdot(x_tx, y_obs)
        Phi = mp_features(y_obs / g_lin, orders, mem)
        w_new, *_ = np.linalg.lstsq(Phi, x_tx, rcond=None)
        w = w_new if w is None else 0.5 * w + 0.5 * w_new
        evm_trace.append(evm_db(x, y))

    x_pd = apply_dpd(x, w, orders, mem)
    x_pd = x_pd * np.sqrt((np.abs(x) ** 2).mean() / (np.abs(x_pd) ** 2).mean())
    if power_cal == "interleaved":
        x_pd = x_pd * pcal_scale
    y_final = pa.amplify(x_pd)

    result = {
        "pa": pa, "w": w, "orders": orders, "mem": mem,
        "x": x, "y_nodpd": y0, "x_pd": x_pd, "y_dpd": y_final,
        "evm_before": evm_db(x, y0), "evm_after": evm_db(x, y_final),
        "evm_trace": evm_trace, "clip_trace": clip_trace,
    }

    if power_cal == "sequential":
        # power-calibrate the DPD-linearised chain (measurement only; the PA
        # thermal state is not advanced further here)
        pc = power_calibrate(pa, x_pd, target_power_db=tgt_db, snr_db=snr_db,
                             adc_bits=adc_bits, fs_headroom_db=fs_headroom_db)
        x_pd_pc = pc["scale"] * x_pd
        result["x_pd_powercal"] = x_pd_pc
        result["y_powercal"] = pa.amplify(x_pd_pc)
        result["power_cal"] = pc
    elif power_cal == "interleaved":
        result["power_cal"] = {"scale": pcal_scale, "target_db": tgt_db,
                               "mode": "interleaved"}

    return result


# ---------------- metrics ----------------
def evm_db(ideal, actual):
    g = np.vdot(ideal, actual) / np.vdot(ideal, ideal)
    err = actual - g * ideal
    return 10 * np.log10((np.abs(err) ** 2).mean() / (np.abs(g * ideal) ** 2).mean())


def papr_db(x):
    return 10 * np.log10((np.abs(x) ** 2).max() / (np.abs(x) ** 2).mean())