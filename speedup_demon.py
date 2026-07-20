"""
Demonstration of the TWO real speedups (vs. the readability-only refactor):

  (A) Vectorized feature construction
      - current: python loop over (k,m), each doing np.concatenate to delay x
      - faster : build all delays at once with a single strided/pad operation,
                 and compute the magnitude power once per order.

  (B) Feature caching in the DPD loop
      - apply_dpd(x, w) rebuilds mp_features(x) every call, but x is FIXED
        across all iterations -> build Phi(x) once, reuse it.

Each is verified numerically identical to the current code, then timed.
"""

import time
import numpy as np

rng = np.random.default_rng(0)


# ----------------------------------------------------------------------
# CURRENT implementation (baseline)
# ----------------------------------------------------------------------
def mp_features_current(x, orders, mem):
    cols = []
    for k in orders:
        for m in range(mem + 1):
            xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
            cols.append(xm * np.abs(xm) ** (k - 1))
    return np.column_stack(cols)


# ----------------------------------------------------------------------
# (A) VECTORIZED feature construction
# ----------------------------------------------------------------------
def mp_features_vectorized(x, orders, mem):
    N = len(x)
    # Build a (N, mem+1) matrix of all delayed copies in one shot.
    # Row n, col m  =  x[n-m]  (zero for n-m<0), matching the causal delay.
    delays = np.zeros((N, mem + 1), dtype=complex)
    for m in range(mem + 1):          # tiny loop over memory depth only (e.g. 3)
        if m == 0:
            delays[:, 0] = x
        else:
            delays[m:, m] = x[:N - m]
    absd = np.abs(delays)             # magnitude computed ONCE for all taps

    cols = []
    for k in orders:
        # x[n-m] * |x[n-m]|^(k-1) for every m at once
        block = delays * absd ** (k - 1)   # (N, mem+1)
        cols.append(block)
    return np.concatenate(cols, axis=1)    # (N, len(orders)*(mem+1))


# ----------------------------------------------------------------------
# apply_dpd variants
# ----------------------------------------------------------------------
def apply_dpd_current(x, w, orders, mem):
    return mp_features_current(x, orders, mem) @ w


def apply_dpd_cached(Phi_x, w):
    """Phi_x precomputed once for the fixed x."""
    return Phi_x @ w


# ----------------------------------------------------------------------
# Equivalence + timing
# ----------------------------------------------------------------------
def timeit(fn, *a, n=300):
    t = time.perf_counter()
    for _ in range(n):
        fn(*a)
    return (time.perf_counter() - t) / n * 1e3   # ms/call


if __name__ == "__main__":
    orders, mem = [1, 3, 5], 2
    for N in (5000, 20000, 60000):
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)

        # --- equivalence ---
        A = mp_features_current(x, orders, mem)
        B = mp_features_vectorized(x, orders, mem)
        assert A.shape == B.shape, (A.shape, B.shape)
        max_diff = np.max(np.abs(A - B))

        print(f"\nN = {N}")
        print(f"  feature-matrix max|current - vectorized| = {max_diff:.2e}")

        # --- timing: feature build ---
        t_cur = timeit(mp_features_current, x, orders, mem)
        t_vec = timeit(mp_features_vectorized, x, orders, mem)
        print(f"  mp_features   current    : {t_cur:.3f} ms")
        print(f"  mp_features   vectorized : {t_vec:.3f} ms   "
              f"({t_cur / t_vec:.1f}x faster)")

        # --- timing: DPD loop pattern (5 iterations reusing fixed x) ---
        w = rng.standard_normal(len(orders) * (mem + 1)) \
            + 1j * rng.standard_normal(len(orders) * (mem + 1))

        def loop_current():
            for _ in range(5):
                apply_dpd_current(x, w, orders, mem)

        def loop_cached():
            Phi = mp_features_vectorized(x, orders, mem)   # build ONCE
            for _ in range(5):
                apply_dpd_cached(Phi, w)

        t_loop_cur = timeit(loop_current, n=100)
        t_loop_cache = timeit(loop_cached, n=100)
        print(f"  5-iter apply_dpd current : {t_loop_cur:.3f} ms")
        print(f"  5-iter apply_dpd cached  : {t_loop_cache:.3f} ms   "
              f"({t_loop_cur / t_loop_cache:.1f}x faster)")