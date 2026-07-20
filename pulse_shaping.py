"""
Pulse-shaping filters for the UL-gap DPD simulation.

Each function returns the filter taps (impulse response), sampled at `sps`
samples per symbol, spanning +/- `span` symbols. Convolving an upsampled
symbol stream with these taps produces the shaped baseband waveform whose
envelope (PAPR) then drives the PA.

Provided shapes:
    - rrc    : root-raised-cosine (the practical Tx filter; matched-filtered
               at Rx to give an overall raised-cosine, ISI-free response)
    - rc     : raised-cosine (shown for reference / comparison)
    - gaussian : Gaussian filter (as in GMSK-style shaping), parameterized by BT
    - sinc   : ideal sinc / rectangular-in-frequency (brick-wall), extreme PAPR

All filters are normalized to unit energy so average power comparisons are fair.
"""

import numpy as np


def _normalize(h):
    return h / np.sqrt(np.sum(np.abs(h) ** 2))


def rrc_filter(beta, sps, span):
    """Root-raised-cosine filter.

    beta : roll-off factor in [0, 1]. Smaller beta -> sharper spectrum,
           higher time-domain ringing -> higher PAPR.
    sps  : samples per symbol.
    span : one-sided span in symbols (total length ~ 2*span*sps + 1).
    """
    N = 2 * span * sps + 1
    t = (np.arange(N) - (N - 1) / 2) / sps  # time in symbol periods
    h = np.zeros(N)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1.0 - beta + 4 * beta / np.pi
        elif beta > 0 and np.isclose(abs(ti), 1.0 / (4 * beta)):
            # removable singularity at t = +/- Tsym/(4 beta)
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            num = (np.sin(np.pi * ti * (1 - beta))
                   + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    return _normalize(h)


def rc_filter(beta, sps, span):
    """Raised-cosine filter (full RC, not the root)."""
    N = 2 * span * sps + 1
    t = (np.arange(N) - (N - 1) / 2) / sps
    h = np.zeros(N)
    for i, ti in enumerate(t):
        sinc = np.sinc(ti)  # np.sinc is normalized: sin(pi t)/(pi t)
        if beta > 0 and np.isclose(abs(2 * beta * ti), 1.0):
            cos_term = np.pi / 4
        else:
            cos_term = np.cos(np.pi * beta * ti) / (1 - (2 * beta * ti) ** 2)
        h[i] = sinc * cos_term
    return _normalize(h)


def gaussian_filter(bt, sps, span):
    """Gaussian pulse-shaping filter.

    bt   : bandwidth-symbol-time product (BT). Smaller BT -> wider pulse in time,
           more ISI but LOWER PAPR (very smooth envelope).
    """
    N = 2 * span * sps + 1
    t = (np.arange(N) - (N - 1) / 2) / sps
    # standard GMSK Gaussian: alpha relates to BT
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-((np.pi * t / alpha) ** 2))
    return _normalize(h)


def sinc_filter(sps, span):
    """Ideal sinc (brick-wall) filter. beta -> 0 limit; highest PAPR."""
    N = 2 * span * sps + 1
    t = (np.arange(N) - (N - 1) / 2) / sps
    h = np.sinc(t)
    return _normalize(h)


def get_filter(name, sps=8, span=8, beta=0.22, bt=0.5):
    """Convenience dispatcher."""
    name = name.lower()
    if name == "rrc":
        return rrc_filter(beta, sps, span)
    if name == "rc":
        return rc_filter(beta, sps, span)
    if name == "gaussian":
        return gaussian_filter(bt, sps, span)
    if name == "sinc":
        return sinc_filter(sps, span)
    raise ValueError(f"unknown filter '{name}'")


def draw(sps=8, span=8, save_path=None):
    """Plot every pulse-shaping filter: impulse response + magnitude spectrum."""
    import matplotlib.pyplot as plt

    # (label, filter taps) for each shape/parameter variant we want to show
    filters = [
        ("rrc beta=0.22",   rrc_filter(0.22, sps, span)),
        ("rrc beta=0.35",   rrc_filter(0.35, sps, span)),
        ("rc beta=0.22",    rc_filter(0.22, sps, span)),
        ("gaussian BT=0.5", gaussian_filter(0.5, sps, span)),
        ("gaussian BT=0.3", gaussian_filter(0.3, sps, span)),
        ("sinc",            sinc_filter(sps, span)),
    ]

    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 4.8))

    nfft = 4096
    for label, h in filters:
        # ---- time domain: taps vs symbol periods ----
        n = len(h)
        t = (np.arange(n) - (n - 1) / 2) / sps
        ax_t.plot(t, h, label=label, lw=1.3)

        # ---- frequency domain: magnitude in dB vs normalized frequency ----
        H = np.fft.fftshift(np.fft.fft(h, nfft))
        f = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sps))  # cycles/symbol
        mag = 20 * np.log10(np.abs(H) / np.max(np.abs(H)) + 1e-12)
        ax_f.plot(f, mag, label=label, lw=1.3)

    ax_t.set_title("Impulse responses (unit-energy)")
    ax_t.set_xlabel("time (symbol periods)")
    ax_t.set_ylabel("amplitude")
    ax_t.set_xlim(-span, span)
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(fontsize=8)

    ax_f.set_title("Magnitude responses")
    ax_f.set_xlabel("frequency (cycles / symbol)")
    ax_f.set_ylabel("magnitude (dB)")
    ax_f.set_xlim(-2, 2)
    ax_f.set_ylim(-80, 5)
    ax_f.grid(True, alpha=0.3)
    ax_f.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    # quick sanity check of PAPR produced by each shape on random QAM symbols
    rng = np.random.default_rng(1)
    sps, span = 8, 8
    nsym = 4000

    def papr_of(shape, **kw):
        syms = (rng.integers(0, 4, nsym) * 2 - 3) + 1j * (rng.integers(0, 4, nsym) * 2 - 3)
        syms = syms / np.sqrt((np.abs(syms) ** 2).mean())
        up = np.zeros(nsym * sps, dtype=complex)
        up[::sps] = syms
        h = get_filter(shape, sps=sps, span=span, **kw)
        x = np.convolve(up, h, mode="same")
        # trim edges
        x = x[span * sps:-span * sps]
        papr = 10 * np.log10((np.abs(x) ** 2).max() / (np.abs(x) ** 2).mean())
        return papr

    print(f"{'shape':<16}{'PAPR (dB)':>10}")
    print("-" * 26)
    print(f"{'gaussian BT=0.5':<16}{papr_of('gaussian', bt=0.5):>10.2f}")
    print(f"{'gaussian BT=0.3':<16}{papr_of('gaussian', bt=0.3):>10.2f}")
    print(f"{'rrc beta=0.35':<16}{papr_of('rrc', beta=0.35):>10.2f}")
    print(f"{'rrc beta=0.22':<16}{papr_of('rrc', beta=0.22):>10.2f}")
    print(f"{'rc beta=0.22':<16}{papr_of('rc', beta=0.22):>10.2f}")
    print(f"{'sinc':<16}{papr_of('sinc'):>10.2f}")

    draw()