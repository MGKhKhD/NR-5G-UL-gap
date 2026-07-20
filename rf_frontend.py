"""
RF front-end chain for the UL-gap DPD study (FR2 handset, realistic topology).

This module adds the physical front-end that sits around the PA, built as
PLUGGABLE BLOCKS so each effect can be enabled/disabled to isolate its impact.

Architecture (one active antenna module, per-element PAs):

  FORWARD (transmit) path, per element e:
     x -> phase-shifter/weight w_e -> PA_e -> post-PA loss L_e
       -> [directional coupler tap] -> antenna(Gamma_e, element pattern) -> radiate

  OBSERVATION (feedback, for DPD) path:
     coupler tap (coupling c, finite directivity D, sees fwd + leakage*reflected)
       -> attenuator/AGC -> LNA(NF, optional NL) -> mixer(I/Q imbalance, phase noise)
       -> anti-alias FIR filter -> ADC(saturate + quantize)

Design choices grounded in FR2 practice:
  * mmWave handsets integrate PA+phase-shifter+antenna in a module (AiP); the
    DPD feedback is a directional COUPLER tap at the PA output (NOT a circulator,
    NOT the antenna reflection). Coupling ~ -20 dB, directivity ~ 20-40 dB.
  * finite coupler directivity lets a fraction 10^(-D/20) of the ANTENNA
    REFLECTION (Gamma) leak into the observation -> a real DPD error source.
  * element spacing ~0.47 lambda (~5 mm at 28 GHz); return loss S11 < -10 dB.

Parameter ranges are illustrative but sourced (see PDF "Extra Features" section).
Reuses dpd_core for PA/DPD/metrics where possible; PA models come from pa_models.
"""

import numpy as np
import pa_models as pm
import dpd_core as core


# ======================================================================
# Forward-path blocks
# ======================================================================
class PostPALoss:
    """Scalar (complex) loss between PA output and radiating element:
    on-package routing + T/R switch + feed network. Magnitude < 1.
    Typical total ~1-3 dB. The DPD coupler taps BEFORE this loss, so DPD sees
    the PA cleanly while radiated power (and power-calibration) must account
    for it -> a Tx-observability gap."""
    def __init__(self, loss_db=2.0, phase_deg=0.0):
        self.loss_db = loss_db
        self.g = 10 ** (-loss_db / 20) * np.exp(1j * np.deg2rad(phase_deg))

    def apply(self, y):
        return self.g * y


class AntennaElement:
    """Single element: frequency-independent mismatch (reflection coeff Gamma)
    and a real gain. Return loss RL_dB = -20 log10|Gamma|; S11 < -10 dB => |G|<0.316.
    Radiated = (1-|Gamma|^2) * incident power (mismatch loss). Gamma also feeds
    the coupler-directivity leakage in the observation path.

    refl_delay : samples of round-trip delay for the reflected wave. A nonzero
    delay decorrelates the echo from the forward wave, so it acts as genuine
    distortion in the observation rather than a pure gain change."""
    def __init__(self, gamma=0.2 + 0.0j, gain_dbi=5.0, refl_delay=1):
        self.gamma = gamma
        self.gain = 10 ** (gain_dbi / 20)
        self.refl_delay = int(refl_delay)

    def mismatch_gain(self):
        # voltage transmission into the antenna: sqrt(1-|Gamma|^2)
        return np.sqrt(max(0.0, 1.0 - np.abs(self.gamma) ** 2))

    def radiate(self, y):
        return self.gain * self.mismatch_gain() * y

    def reflect(self, y):
        """Reflected wave = Gamma * delayed(y)."""
        if self.refl_delay > 0:
            yd = np.concatenate([np.zeros(self.refl_delay, dtype=complex),
                                 y[: len(y) - self.refl_delay]])
        else:
            yd = y
        return self.gamma * yd


class DirectionalCoupler:
    """Directional coupler tapping the PA-output forward wave for DPD feedback.
    coupling_db : fraction of forward wave sampled (e.g. 20 dB -> 1% amplitude
                  scale 10^(-20/20)=0.1). directivity_db : how well it rejects
                  the reverse (reflected) wave; leakage amplitude = 10^(-D/20).
    Observed tap = c*(y_fwd + 10^(-D/20) * reflected)."""
    def __init__(self, coupling_db=20.0, directivity_db=25.0):
        self.c = 10 ** (-coupling_db / 20)
        self.leak = 10 ** (-directivity_db / 20)

    def tap(self, y_fwd, reflected):
        return self.c * (y_fwd + self.leak * reflected)


# ======================================================================
# Observation-path blocks
# ======================================================================
class LNA:
    """Low-noise amplifier: gain, additive noise from noise figure, optional
    mild cubic nonlinearity (usually negligible - LNA runs below compression)."""
    def __init__(self, gain_db=15.0, nf_db=4.0, temp_k=290.0,
                 bandwidth_hz=100e6, iip3_dbm=None):
        self.gain = 10 ** (gain_db / 20)
        self.nf_db = nf_db
        self.temp_k = temp_k
        self.bw = bandwidth_hz
        self.iip3_dbm = iip3_dbm

    def apply(self, x):
        y = self.gain * x
        if self.nf_db > 0:
            # Illustrative NF->SNR mapping: a higher noise figure lowers the
            # effective observation SNR. We map NF to an effective SNR of
            # (SNR_ref - NF) dB with SNR_ref=34 dB, so NF=4 -> 30 dB SNR.
            # (A rigorous kTBF model needs absolute signal scaling; this keeps
            #  the effect consistent with the rest of the sim.)
            p_sig = (np.abs(y) ** 2).mean() + 1e-30
            snr_eff_db = 34.0 - self.nf_db
            n_pow = p_sig / (10 ** (snr_eff_db / 10))
            noise = np.sqrt(n_pow / 2) * (core._rng.standard_normal(len(y))
                                          + 1j * core._rng.standard_normal(len(y)))
            y = y + noise
        if self.iip3_dbm is not None:
            a3 = -1.0 / (10 ** (self.iip3_dbm / 10))
            y = y + a3 * y * np.abs(y) ** 2
        return y


class IQMixer:
    """Down-converter with I/Q imbalance and optional phase noise.
    I/Q imbalance: gain mismatch g and phase error phi between I and Q rails,
    modelled as y_imb = alpha*y + beta*conj(y), with
        alpha = (1 + g e^{j phi})/2 , beta = (1 - g e^{j phi})/2.
    beta creates an image; a very real impairment that biases DPD."""
    def __init__(self, gain_imb_db=0.3, phase_err_deg=2.0, phase_noise_deg_rms=0.0):
        g = 10 ** (gain_imb_db / 20)
        phi = np.deg2rad(phase_err_deg)
        self.alpha = (1 + g * np.exp(1j * phi)) / 2
        self.beta = (1 - g * np.exp(1j * phi)) / 2
        self.pn_rms = np.deg2rad(phase_noise_deg_rms)

    def apply(self, y):
        z = self.alpha * y + self.beta * np.conj(y)
        if self.pn_rms > 0:
            # simple white phase noise (colored would use an AR filter)
            phi = self.pn_rms * core._rng.standard_normal(len(y))
            z = z * np.exp(1j * phi)
        return z


class AntiAliasFilter:
    """FIR low-pass before the ADC. Adds passband ripple and MEMORY (its impulse
    response convolves the observation), so DPD identifies 'PA o filter'. Modelled
    as a short windowed-sinc FIR."""
    def __init__(self, cutoff_norm=0.45, ntaps=15):
        n = np.arange(ntaps) - (ntaps - 1) / 2
        h = np.sinc(2 * cutoff_norm * n) * np.hamming(ntaps)
        self.h = (h / h.sum()).astype(complex)

    def apply(self, y):
        return np.convolve(y, self.h, mode="same")


class ADC:
    """Saturating + quantizing ADC (same model as dpd_core, wrapped as a block).
    full-scale set fs_headroom_db above the (post-AGC) RMS."""
    def __init__(self, bits=10, fs_headroom_db=8.0):
        self.bits = bits
        self.headroom_db = fs_headroom_db

    def apply(self, y, report_clip=False):
        rms = np.sqrt((np.abs(y) ** 2).mean()) + 1e-30
        full = rms * 10 ** (self.headroom_db / 20)
        step = 2 * full / (2 ** self.bits)

        def q(v):
            vc = np.clip(v, -full, full)
            codes = np.round(vc / step)
            cmax = 2 ** (self.bits - 1) - 1
            return np.clip(codes, -cmax - 1, cmax) * step
        out = q(y.real) + 1j * q(y.imag)
        if report_clip:
            clip = np.mean((np.abs(y.real) > full) | (np.abs(y.imag) > full))
            return out, clip
        return out


# ======================================================================
# Per-element transmit chain and the phone array
# ======================================================================
class ElementChain:
    """One antenna element: weight -> PA -> post-PA loss -> antenna."""
    def __init__(self, pa, weight=1.0 + 0j, post_loss=None, antenna=None):
        self.pa = pa
        self.weight = weight
        self.post_loss = post_loss or PostPALoss(loss_db=0.0)
        self.antenna = antenna or AntennaElement(gamma=0.0)

    def forward(self, x):
        """Return (pa_output, radiated, reflected) for this element."""
        drive = self.weight * x
        y_pa = self.pa.amplify(drive)
        y_after_loss = self.post_loss.apply(y_pa)
        radiated = self.antenna.radiate(y_after_loss)
        reflected = self.antenna.reflect(y_after_loss)   # Gamma * delayed wave
        return y_pa, radiated, reflected


class AntennaModule:
    """One active AiP module: N_elem element chains + shared coupler + obs path."""
    def __init__(self, element_chains, coupler=None, obs_blocks=None):
        self.elements = element_chains
        self.coupler = coupler or DirectionalCoupler()
        # observation chain applied in order:
        self.obs_blocks = obs_blocks or [LNA(), IQMixer(), AntiAliasFilter(),
                                         ADC()]

    def transmit_and_observe(self, x, report_clip=False):
        """Combine all elements; return dict with radiated sum and observed y."""
        y_pa_sum = np.zeros_like(x, dtype=complex)
        radiated_sum = np.zeros_like(x, dtype=complex)
        reflected_sum = np.zeros_like(x, dtype=complex)
        for ec in self.elements:
            y_pa, rad, refl = ec.forward(x)
            y_pa_sum += y_pa
            radiated_sum += rad
            reflected_sum += refl

        # coupler taps the summed forward wave + leakage of the reflection
        obs = self.coupler.tap(y_pa_sum, reflected_sum)

        clip = None
        for blk in self.obs_blocks:
            if isinstance(blk, ADC) and report_clip:
                obs, clip = blk.apply(obs, report_clip=True)
            else:
                obs = blk.apply(obs)
        out = {"y_pa_sum": y_pa_sum, "radiated": radiated_sum,
               "reflected": reflected_sum, "observed": obs}
        if report_clip:
            out["clip"] = clip
        return out


def build_module(n_elem=4, pa_spread_db=0.5, gamma_mag=0.2,
                 post_loss_db=2.0, coupling_db=20.0, directivity_db=25.0,
                 lna_nf_db=4.0, iq_gain_db=0.3, iq_phase_deg=2.0,
                 adc_bits=10, adc_headroom_db=8.0, seed=0):
    """Convenience builder for one active module with per-element PA spread."""
    rng = np.random.default_rng(seed)
    elems = []
    for e in range(n_elem):
        # per-element PA: default MP PA with small random coefficient spread
        pa = pm.default_memory_polynomial_pa()
        spread = 10 ** (rng.normal(0, pa_spread_db) / 20)
        for kmey in list(pa.coeff.keys()):
            pa.coeff[kmey] = pa.coeff[kmey] * spread
        pa.heat(0.8)
        # per-element mismatch phase
        gamma = gamma_mag * np.exp(1j * rng.uniform(0, 2 * np.pi))
        ec = ElementChain(pa, weight=np.exp(1j * rng.uniform(0, 0.2)),
                          post_loss=PostPALoss(post_loss_db),
                          antenna=AntennaElement(gamma=gamma))
        elems.append(ec)
    obs = [LNA(nf_db=lna_nf_db),
           IQMixer(gain_imb_db=iq_gain_db, phase_err_deg=iq_phase_deg),
           AntiAliasFilter(),
           ADC(bits=adc_bits, fs_headroom_db=adc_headroom_db)]
    return AntennaModule(elems, DirectionalCoupler(coupling_db, directivity_db), obs)


# ======================================================================
# Demo / self-test
# ======================================================================
if __name__ == "__main__":
    from pulse_shaping import get_filter
    core.set_seed(0)
    x, sps = core.make_waveform(4000, shape="rrc", beta=0.22)

    print("=" * 68)
    print("RF FRONT-END CHAIN DEMO (one 4-element FR2 module)")
    print("=" * 68)

    mod = build_module(n_elem=4)
    res = mod.transmit_and_observe(x, report_clip=True)
    print(f"input RMS         : {np.sqrt((np.abs(x)**2).mean()):.4f}")
    print(f"summed PA out RMS : {np.sqrt((np.abs(res['y_pa_sum'])**2).mean()):.4f}")
    print(f"radiated RMS      : {np.sqrt((np.abs(res['radiated'])**2).mean()):.4f}")
    print(f"observed RMS      : {np.sqrt((np.abs(res['observed'])**2).mean()):.4f}")
    print(f"ADC clip fraction : {100*res['clip']:.2f}%")

    # isolate the effect of coupler directivity on observation fidelity.
    # To ISOLATE it, disable the competing impairments (noiseless LNA, ideal
    # mixer, no filter, high-res ADC) so only directivity/reflection leakage
    # limits the observation. This is the value of pluggable blocks.
    print("\nEffect of coupler directivity on observation error")
    print("(competing impairments disabled to isolate it):")
    for D in (15, 20, 25, 30, 40, 60):
        rng = np.random.default_rng(0)
        elems = []
        for e in range(4):
            pa = pm.default_memory_polynomial_pa(); pa.heat(0.8)
            gamma = 0.2 * np.exp(1j * rng.uniform(0, 2 * np.pi))
            elems.append(ElementChain(pa, post_loss=PostPALoss(2.0),
                                      antenna=AntennaElement(gamma=gamma)))
        # near-ideal observation chain EXCEPT the coupler directivity:
        obs_ideal = [LNA(gain_db=0.0, nf_db=0.0),          # ~noiseless unity
                     ADC(bits=14, fs_headroom_db=10.0)]     # high-res, generous
        m = AntennaModule(elems, DirectionalCoupler(20.0, D), obs_ideal)
        r = m.transmit_and_observe(x)
        obs = r["observed"]
        g = np.vdot(r["y_pa_sum"], obs) / np.vdot(r["y_pa_sum"], r["y_pa_sum"])
        err = obs - g * r["y_pa_sum"]
        nmse = 10 * np.log10((np.abs(err) ** 2).mean()
                             / (np.abs(g * r["y_pa_sum"]) ** 2).mean())
        print(f"  directivity {D:2d} dB -> observation NMSE {nmse:6.1f} dB")
    print("=" * 68)