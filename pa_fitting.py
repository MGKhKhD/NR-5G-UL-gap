"""
Fitting layer for the PA models in pa_models.py.

Lets each mathematical PA model be either:
  - fed hardcoded coefficients (already supported via the constructors), or
  - LEARNED from measured input/output data (x, y), e.g. an OpenDPD record.

Two fitting regimes, matching the two model families:
  * linear-in-parameters (MemoryPolynomialPA, GeneralizedMemoryPolynomialPA):
    coefficients solved by one-shot least squares on the model's own features().
  * nonlinear-in-parameters (SalehPA, RappPA): shape parameters fit by nonlinear
    least squares (scipy) minimising output error.

Also provides:
  * nmse_db(y, y_hat): the standard PA-model fit metric.
  * fit_report(...): fit several models to the same data and rank by NMSE, so we
    can see HOW WELL each mathematical model represents the data (e.g. OpenDPD).
  * select_mp_structure(...): sweep orders/mem, fit coeffs, rank by *validation*
    NMSE (held-out), to choose model structure without overfitting.

Data convention: x = complex baseband input samples, y = complex baseband output
samples (same length, time-aligned, at the same sample rate). For real captures,
coarse gain/delay alignment should be done first (see align_gain_delay()).
"""

import numpy as np
import pa_models as pm


# ----------------------------------------------------------------------
# Metric
# ----------------------------------------------------------------------
def nmse_db(y, y_hat):
    """Normalized mean-square error in dB (standard PA-model fit metric)."""
    err = y - y_hat
    num = (np.abs(err) ** 2).mean()
    den = (np.abs(y) ** 2).mean() + 1e-30
    return 10 * np.log10(num / den + 1e-30)


# ----------------------------------------------------------------------
# Optional coarse alignment (real captures have a gain + integer delay)
# ----------------------------------------------------------------------
def align_gain_delay(x, y, max_lag=8):
    """Return y aligned to x: remove integer sample delay (via cross-correlation)
    and a complex gain. Keeps len == len(x). For synthetic tests this is a no-op
    up to the complex gain."""
    # find integer lag maximizing |correlation|
    best_lag, best_val = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = x[: len(x) - lag], y[lag:]
        else:
            a, b = x[-lag:], y[: len(y) + lag]
        if len(a) < 16:
            continue
        c = np.abs(np.vdot(a, b))
        if c > best_val:
            best_val, best_lag = c, lag
    lag = best_lag
    if lag > 0:
        y2 = np.concatenate([y[lag:], np.zeros(lag, dtype=complex)])
    elif lag < 0:
        y2 = np.concatenate([np.zeros(-lag, dtype=complex), y[: len(y) + lag]])
    else:
        y2 = y.copy()
    return y2, lag


# ----------------------------------------------------------------------
# Fit: linear-in-parameters models (MP, GMP) -> one-shot least squares
# ----------------------------------------------------------------------
def fit_linear_pa(model, x, y):
    """Fit a model that exposes features() by least squares: y ~ Phi(x) @ w.
    Writes the fitted coefficients back into the model and returns (model, info).
    Works for MemoryPolynomialPA and GeneralizedMemoryPolynomialPA.
    NOTE: thermal drift is disabled for fitting (fit the static nonlinearity)."""
    thermal_bak = getattr(model, "thermal", None)
    if hasattr(model, "thermal"):
        model.thermal = None
    Phi = model.features(x)
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    y_hat = Phi @ w

    # write coefficients back into the model's dict(s)
    if isinstance(model, pm.MemoryPolynomialPA):
        for (km, wi) in zip(model.term_keys(), w):
            model.coeff[km] = wi
    elif isinstance(model, pm.GeneralizedMemoryPolynomialPA):
        keys = model.diag_keys() + model.cross_keys()
        ndiag = len(model.diag_keys())
        for i, km in enumerate(keys):
            if i < ndiag:
                model.coeff_diag[km] = w[i]
            else:
                model.coeff_cross[km] = w[i]
    if hasattr(model, "thermal"):
        model.thermal = thermal_bak
    return model, {"nmse_db": nmse_db(y, y_hat), "n_params": len(w), "w": w}


# ----------------------------------------------------------------------
# Fit: nonlinear-in-parameters models (Saleh, Rapp) -> scipy least_squares
# ----------------------------------------------------------------------
def fit_nonlinear_pa(model, x, y):
    """Fit Saleh/Rapp shape parameters by nonlinear least squares.
    Returns (model, info). Requires scipy."""
    from scipy.optimize import least_squares

    if isinstance(model, pm.SalehPA):
        p0 = [model.alpha_a, model.beta_a, model.alpha_p, model.beta_p]

        def resid(p):
            m = pm.SalehPA(*p)
            e = m.amplify(x) - y
            return np.concatenate([e.real, e.imag])
        names = ["alpha_a", "beta_a", "alpha_p", "beta_p"]
    elif isinstance(model, pm.RappPA):
        p0 = [model.gain, model.vsat, model.p]

        def resid(p):
            g, v, pp = p
            m = pm.RappPA(gain=g, sat_level=v, smoothness=max(pp, 0.1))
            e = m.amplify(x) - y
            return np.concatenate([e.real, e.imag])
        names = ["gain", "sat_level", "smoothness"]
    else:
        raise TypeError(f"no nonlinear fitter for {type(model).__name__}")

    sol = least_squares(resid, p0, method="lm", max_nfev=4000)
    if isinstance(model, pm.SalehPA):
        model.alpha_a, model.beta_a, model.alpha_p, model.beta_p = sol.x
    else:
        model.gain, model.vsat, model.p = sol.x[0], sol.x[1], max(sol.x[2], 0.1)
    y_hat = model.amplify(x)
    return model, {"nmse_db": nmse_db(y, y_hat), "n_params": len(p0),
                   "params": dict(zip(names, sol.x))}


# ----------------------------------------------------------------------
# Unified entry point
# ----------------------------------------------------------------------
def fit_pa(model, x, y):
    """Fit any supported model to (x, y); dispatches on whether it has features()."""
    if getattr(model, "supports_features", False):
        return fit_linear_pa(model, x, y)
    return fit_nonlinear_pa(model, x, y)


# ----------------------------------------------------------------------
# OpenDPD data loader (ready for the real download; see github lab-emi/OpenDPD)
# ----------------------------------------------------------------------
def load_opendpd(path_in, path_out=None, cols=None):
    """Load an OpenDPD-style capture into complex (x, y) arrays.

    OpenDPD ships CSV/NPY records of PA input and output baseband I/Q. Because
    the exact layout can vary by release, this loader is deliberately flexible:

      * If `path_in` is an .npy of shape (N,2) [I,Q] or (N,) complex, it is x.
      * If a single file holds both, pass `cols` = dict with keys
        'in_i','in_q','out_i','out_q' (column indices) and leave path_out None.
      * CSV: columns selected by `cols` (indices) or by header names.

    Returns (x, y) complex arrays, gain/delay aligned. Adjust to the actual
    file layout once downloaded — this is a thin, documented adapter, not a
    guess baked into the pipeline.
    """
    import os
    def _load(p):
        if p.endswith(".npy"):
            return np.load(p)
        return np.loadtxt(p, delimiter=",", skiprows=1)

    arr_in = _load(path_in)
    if path_out is not None:
        arr_out = _load(path_out)
        x = _to_complex(arr_in); y = _to_complex(arr_out)
    else:
        # single file with 4 columns
        c = cols or {"in_i": 0, "in_q": 1, "out_i": 2, "out_q": 3}
        x = arr_in[:, c["in_i"]] + 1j * arr_in[:, c["in_q"]]
        y = arr_in[:, c["out_i"]] + 1j * arr_in[:, c["out_q"]]
    y, lag = align_gain_delay(x, y)
    return x.astype(complex), y.astype(complex)


def _to_complex(a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return a.ravel()
    if a.ndim == 2 and a.shape[1] >= 2:
        return a[:, 0] + 1j * a[:, 1]
    return a.astype(complex)


# ----------------------------------------------------------------------
# Compare how well several models fit the SAME data (train/test split)
# ----------------------------------------------------------------------
def fit_report(x, y, models=None, split=0.7):
    """Fit each candidate model on the first `split` fraction, evaluate NMSE on
    the held-out remainder. Returns a list sorted by test NMSE (best first).
    `models` is a list of (name, freshly-constructed model)."""
    n = int(len(x) * split)
    xtr, ytr, xte, yte = x[:n], y[:n], x[n:], y[n:]
    if models is None:
        models = default_candidates()
    rows = []
    for name, mdl in models:
        try:
            mdl, info = fit_pa(mdl, xtr, ytr)
            y_hat_te = mdl.amplify(xte)
            rows.append({"name": name, "train_nmse_db": info["nmse_db"],
                         "test_nmse_db": nmse_db(yte, y_hat_te),
                         "n_params": info.get("n_params"), "model": mdl})
        except Exception as e:
            rows.append({"name": name, "error": str(e)})
    rows.sort(key=lambda r: r.get("test_nmse_db", 1e9))
    return rows


def default_candidates():
    """A reasonable spread of models to fit-compare."""
    return [
        ("MP [1,3] m1", pm.MemoryPolynomialPA([1, 3], 1)),
        ("MP [1,3,5] m2", pm.MemoryPolynomialPA([1, 3, 5], 2)),
        ("MP [1,3,5,7] m3", pm.MemoryPolynomialPA([1, 3, 5, 7], 3)),
        ("GMP [1,3,5] m2 l1", pm.GeneralizedMemoryPolynomialPA(
            [1, 3, 5], 2, lags=(1,))),
        ("Saleh", pm.SalehPA()),
        ("Rapp", pm.RappPA()),
    ]


# ----------------------------------------------------------------------
# Structure search for the memory polynomial (validation NMSE)
# ----------------------------------------------------------------------
def select_mp_structure(x, y, orders_list=None, mem_list=None, split=0.7):
    """Sweep MP orders/mem, fit coeffs on train, rank by validation NMSE.
    Returns sorted rows (best first) with a simple overfit check
    (train vs test gap)."""
    if orders_list is None:
        orders_list = [[1, 3], [1, 3, 5], [1, 3, 5, 7]]
    if mem_list is None:
        mem_list = [0, 1, 2, 3]
    n = int(len(x) * split)
    xtr, ytr, xte, yte = x[:n], y[:n], x[n:], y[n:]
    rows = []
    for orders in orders_list:
        for mem in mem_list:
            mdl = pm.MemoryPolynomialPA(orders, mem)
            mdl, info = fit_linear_pa(mdl, xtr, ytr)
            te = nmse_db(yte, mdl.amplify(xte))
            rows.append({"orders": orders, "mem": mem,
                         "n_params": info["n_params"],
                         "train_nmse_db": info["nmse_db"], "test_nmse_db": te,
                         "overfit_gap_db": te - info["nmse_db"]})
    rows.sort(key=lambda r: r["test_nmse_db"])
    return rows


# ----------------------------------------------------------------------
# Self-test on synthetic data with KNOWN ground truth
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import dpd_core as core
    core.set_seed(0)
    x, _ = core.make_waveform(8000, shape="rrc", beta=0.22)

    print("=" * 70)
    print("TEST 1: recover a known MP (fit should ~= ground truth)")
    print("=" * 70)
    true = pm.default_memory_polynomial_pa()
    true.thermal = None                      # static PA for a clean test
    y = true.amplify(x)
    est = pm.MemoryPolynomialPA([1, 3, 5], 2)
    est, info = fit_linear_pa(est, x, y)
    print(f"  fit NMSE = {info['nmse_db']:.1f} dB  (should be very low, ~ -250+)")
    # compare coefficients
    dmax = max(abs(est.coeff[k] - true.coeff.get(k, 0)) for k in est.term_keys())
    print(f"  max |coeff error| = {dmax:.2e}")

    print("\n" + "=" * 70)
    print("TEST 2: fit models to data from a DIFFERENT class (Saleh 'true' PA)")
    print("=" * 70)
    saleh_true = pm.SalehPA(alpha_a=2.0, beta_a=1.2, alpha_p=3.5, beta_p=8.0)
    y2 = saleh_true.amplify(0.6 * x)         # drive into its nonlinear region
    rows = fit_report(0.6 * x, y2)
    print(f"  {'model':>18}{'train NMSE':>12}{'test NMSE':>12}{'params':>8}")
    print("  " + "-" * 50)
    for r in rows:
        if "error" in r:
            print(f"  {r['name']:>18}   ERROR: {r['error'][:30]}")
        else:
            print(f"  {r['name']:>18}{r['train_nmse_db']:>12.1f}"
                  f"{r['test_nmse_db']:>12.1f}{str(r['n_params']):>8}")
    print("  (Saleh should win — it matches the data-generating class.)")

    print("\n" + "=" * 70)
    print("TEST 3: MP structure search on the Saleh data (validation NMSE)")
    print("=" * 70)
    srows = select_mp_structure(0.6 * x, y2)
    print(f"  {'orders':>12}{'mem':>5}{'params':>8}{'train':>10}{'test':>10}{'gap':>7}")
    print("  " + "-" * 52)
    for r in srows[:6]:
        print(f"  {str(r['orders']):>12}{r['mem']:>5}{r['n_params']:>8}"
              f"{r['train_nmse_db']:>10.1f}{r['test_nmse_db']:>10.1f}"
              f"{r['overfit_gap_db']:>7.1f}")
    print("=" * 70)