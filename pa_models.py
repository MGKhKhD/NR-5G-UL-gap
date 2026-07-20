"""
Generic power-amplifier (PA) model framework.

Design goals (from the refactor request):
  * one abstract interface, many concrete PA models;
  * each model that is *linear in its parameters* (memory polynomial, GMP)
    supplies its OWN feature/basis function; models that are not
    (Saleh, Rapp) simply don't, and say so clearly;
  * order / memory / coefficients are INJECTED via the constructor, not
    hard-coded;
  * thermal drift is an optional, reusable component (composition, not
    baked into one class).

Not included (by request): neural-network / data-driven behavioural models.

The default factory `default_memory_polynomial_pa()` reproduces the original
hard-coded PA exactly (verified bit-for-bit in the __main__ self-test), so
existing results are unchanged.
"""

from abc import ABC, abstractmethod
import numpy as np


# ======================================================================
# Shared basis term (extracted earlier): x[n-m] * |x[n-m]|^(k-1)
# ======================================================================
def delay(x, m):
    """Causal delay by m samples with zero fill."""
    if m == 0:
        return x
    return np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])


def mp_basis_term(x, k, m):
    """One memory-polynomial basis column: x[n-m] * |x[n-m]|^(k-1)."""
    xm = delay(x, m)
    return xm * np.abs(xm) ** (k - 1)


def gmp_cross_term(x, k, m, l):
    """GMP cross term: x[n-m] * |x[n-m-l]|^(k-1)  (lagging envelope l)."""
    xm = delay(x, m)
    xml = delay(x, m + l)
    return xm * np.abs(xml) ** (k - 1)


# ======================================================================
# Optional, reusable thermal-drift component (composition)
# ======================================================================
class ThermalDrift:
    """Slow, deterministic gain sag + nonlinearity growth with a heat state.

    NOTE: this is thermal *drift* (a trend), not thermal *noise* (random).
    """
    def __init__(self, gain_sag_db_per_unit=0.8, nl_growth_per_unit=0.30):
        self.gain_sag_db = gain_sag_db_per_unit
        self.nl_growth = nl_growth_per_unit
        self.temp = 0.0

    def heat(self, amount):
        self.temp += amount

    def reset(self):
        self.temp = 0.0

    def g_lin(self):
        return 10 ** ((-self.gain_sag_db * self.temp) / 20)

    def g_nl(self):
        return 1.0 + self.nl_growth * self.temp


# ======================================================================
# Abstract PA interface
# ======================================================================
class PAModel(ABC):
    """All PA models implement amplify(); linear-in-parameters models also
    implement features() (their regression basis) and weights()."""

    @abstractmethod
    def amplify(self, x):
        """Return the PA output for complex baseband input x."""
        ...

    def features(self, x):
        raise NotImplementedError(
            f"{type(self).__name__} is not linear-in-parameters; "
            "it has no feature/basis matrix. Use amplify() only, "
            "or identify a memory-polynomial inverse from I/O data.")

    @property
    def supports_features(self):
        """True if this model overrides features()."""
        return type(self).features is not PAModel.features

    # convenience no-ops so callers can always call heat()
    def heat(self, amount):
        pass


# ======================================================================
# 1. Memory Polynomial PA  (linear-in-parameters -> has features)
# ======================================================================
class MemoryPolynomialPA(PAModel):
    def __init__(self, orders, mem, coeff=None, thermal=None):
        """
        orders  : iterable of polynomial orders, e.g. [1, 3, 5]
        mem     : memory depth M (taps 0..M)
        coeff   : dict {(k, m): complex_coefficient}
        thermal : optional ThermalDrift instance (None = no drift)
        """
        self.orders = list(orders)
        self.mem = int(mem)
        self.coeff = dict(coeff) if coeff else {}
        self.thermal = thermal

    def term_keys(self):
        return [(k, m) for k in self.orders for m in range(self.mem + 1)]

    def features(self, x):
        return np.column_stack([mp_basis_term(x, k, m) for (k, m) in self.term_keys()])

    def weights(self):
        return np.array([self.coeff.get(km, 0.0) for km in self.term_keys()],
                        dtype=complex)

    def heat(self, amount):
        if self.thermal is not None:
            self.thermal.heat(amount)

    def amplify(self, x):
        if self.thermal is None:
            return self.features(x) @ self.weights()
        # per-order thermal weighting (linear order vs nonlinear orders),
        # written to match the original code bit-for-bit
        glin, gnl = self.thermal.g_lin(), self.thermal.g_nl()
        y = np.zeros_like(x, dtype=complex)
        for k in self.orders:
            for m in range(self.mem + 1):
                a = self.coeff.get((k, m), 0.0)
                if a == 0.0:
                    continue
                # match original assoc order exactly: (a * xm) * |xm|^(k-1)
                xm = delay(x, m)
                term = a * xm * np.abs(xm) ** (k - 1)
                y += term * (glin if k == 1 else gnl)
        return y


# ======================================================================
# 2. Generalized Memory Polynomial PA  (adds lagging cross terms)
# ======================================================================
class GeneralizedMemoryPolynomialPA(PAModel):
    def __init__(self, orders, mem, lags=(1,), coeff_diag=None,
                 coeff_cross=None, thermal=None):
        """
        orders      : polynomial orders
        mem          : memory depth for the diagonal (MP) terms
        lags         : envelope lag offsets l for cross terms
        coeff_diag   : {(k, m): c}   diagonal (standard MP) coefficients
        coeff_cross  : {(k, m, l): c} cross-term coefficients
        thermal      : optional ThermalDrift
        """
        self.orders = list(orders)
        self.mem = int(mem)
        self.lags = tuple(lags)
        self.coeff_diag = dict(coeff_diag) if coeff_diag else {}
        self.coeff_cross = dict(coeff_cross) if coeff_cross else {}
        self.thermal = thermal

    def diag_keys(self):
        return [(k, m) for k in self.orders for m in range(self.mem + 1)]

    def cross_keys(self):
        return [(k, m, l) for k in self.orders
                for m in range(self.mem + 1) for l in self.lags if k > 1]

    def features(self, x):
        cols = [mp_basis_term(x, k, m) for (k, m) in self.diag_keys()]
        cols += [gmp_cross_term(x, k, m, l) for (k, m, l) in self.cross_keys()]
        return np.column_stack(cols)

    def weights(self):
        w = [self.coeff_diag.get(km, 0.0) for km in self.diag_keys()]
        w += [self.coeff_cross.get(km, 0.0) for km in self.cross_keys()]
        return np.array(w, dtype=complex)

    def heat(self, amount):
        if self.thermal is not None:
            self.thermal.heat(amount)

    def amplify(self, x):
        y = self.features(x) @ self.weights()
        if self.thermal is not None:
            # simple global thermal scaling for the GMP case
            y = y * self.thermal.g_lin()
        return y


# ======================================================================
# 3. Saleh PA  (memoryless AM/AM + AM/PM; NOT linear-in-parameters)
# ======================================================================
class SalehPA(PAModel):
    def __init__(self, alpha_a=2.0, beta_a=1.0, alpha_p=4.0, beta_p=9.0):
        self.alpha_a, self.beta_a = alpha_a, beta_a
        self.alpha_p, self.beta_p = alpha_p, beta_p

    def amplify(self, x):
        r = np.abs(x)
        A = self.alpha_a * r / (1.0 + self.beta_a * r ** 2)          # AM/AM
        P = self.alpha_p * r ** 2 / (1.0 + self.beta_p * r ** 2)     # AM/PM (rad)
        return A * np.exp(1j * (np.angle(x) + P))
    # features() inherited -> raises NotImplementedError


# ======================================================================
# 4. Rapp PA  (memoryless SSPA model; NOT linear-in-parameters)
# ======================================================================
class RappPA(PAModel):
    def __init__(self, gain=1.0, sat_level=1.0, smoothness=3.0):
        self.gain = gain
        self.vsat = sat_level
        self.p = smoothness

    def amplify(self, x):
        r = np.abs(x)
        denom = (1.0 + (self.gain * r / self.vsat) ** (2 * self.p)) ** (1.0 / (2 * self.p))
        A = self.gain * r / denom
        return A * np.exp(1j * np.angle(x))   # negligible AM/PM
    # features() inherited -> raises NotImplementedError


# ======================================================================
# Factory: reproduce the original hard-coded PA exactly
# ======================================================================
def default_memory_polynomial_pa():
    coeff = {
        (1, 0): 1.00, (1, 1): 0.03 - 0.02j, (1, 2): -0.01,
        (3, 0): -0.12 + 0.05j, (3, 1): 0.02, (3, 2): 0.005,
        (5, 0): 0.03 - 0.01j, (5, 1): -0.004, (5, 2): 0.0,
    }
    return MemoryPolynomialPA(orders=[1, 3, 5], mem=2, coeff=coeff,
                              thermal=ThermalDrift())


# ======================================================================
# Standalone feature builder for the DPD (its basis is independent of the
# true PA; indirect learning fits an MP inverse regardless of PA type).
# ======================================================================
def mp_features(x, orders, mem):
    return np.column_stack([mp_basis_term(x, k, m)
                            for k in orders for m in range(mem + 1)])


# ======================================================================
# Self-test: equivalence to the original PA + demo of the other models
# ======================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000) + 1j * rng.standard_normal(4000)

    # ---- original hard-coded amplify, for reference ----
    def amplify_original(x, temp):
        orders, mem = [1, 3, 5], 2
        coeff = {(1, 0): 1.00, (1, 1): 0.03 - 0.02j, (1, 2): -0.01,
                 (3, 0): -0.12 + 0.05j, (3, 1): 0.02, (3, 2): 0.005,
                 (5, 0): 0.03 - 0.01j, (5, 1): -0.004, (5, 2): 0.0}
        glin = 10 ** ((-0.8 * temp) / 20)
        gnl = 1.0 + 0.30 * temp
        y = np.zeros_like(x, dtype=complex)
        for k in orders:
            for m in range(mem + 1):
                a = coeff.get((k, m), 0.0)
                if a == 0.0:
                    continue
                xm = np.concatenate([np.zeros(m, dtype=complex), x[: len(x) - m]])
                term = a * xm * np.abs(xm) ** (k - 1)
                y += term * (glin if k == 1 else gnl)
        return y

    pa = default_memory_polynomial_pa()
    pa.heat(0.8)
    y_new = pa.amplify(x)
    y_old = amplify_original(x, 0.8)
    print("MemoryPolynomialPA vs original:")
    print("  max|diff|      :", np.max(np.abs(y_new - y_old)))
    print("  bit-identical  :", np.array_equal(y_new, y_old))
    print("  supports_features:", pa.supports_features)

    # feature matrix equivalence
    from numpy import array_equal
    print("  features == standalone mp_features:",
          array_equal(pa.features(x), mp_features(x, [1, 3, 5], 2)))

    print("\nOther models (injectable, memoryless):")
    for name, model in [("Saleh", SalehPA()), ("Rapp", RappPA())]:
        y = model.amplify(x * 0.3)
        print(f"  {name:6s}: out RMS={np.sqrt((np.abs(y)**2).mean()):.4f}, "
              f"supports_features={model.supports_features}")
        try:
            model.features(x)
        except NotImplementedError as e:
            print(f"          features() -> NotImplementedError (as expected)")

    print("\nInjectable order/memory demo:")
    pa2 = MemoryPolynomialPA(orders=[1, 3, 5, 7], mem=4,
                             coeff={(1, 0): 1.0, (7, 3): 0.001},
                             thermal=None)
    print(f"  orders={pa2.orders}, mem={pa2.mem}, "
          f"n_terms={len(pa2.term_keys())}, feature cols={pa2.features(x).shape[1]}")

    # GMP demo
    gmp = GeneralizedMemoryPolynomialPA(
        orders=[1, 3], mem=1, lags=(1,),
        coeff_diag={(1, 0): 1.0, (3, 0): -0.1},
        coeff_cross={(3, 0, 1): 0.02})
    print(f"  GMP feature cols={gmp.features(x).shape[1]} "
          f"(diag {len(gmp.diag_keys())} + cross {len(gmp.cross_keys())})")