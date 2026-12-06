"""FIR filter design and analysis written from scratch.

Provides windowed-sinc low-pass, high-pass (spectral inversion), and band-pass
filters, plus helpers for convolution, frequency response, magnitude in
decibels, and a frequency sweep.  Cutoffs are expressed in cycles/sample
(``0 < cutoff < 0.5``); ``0.5`` is the Nyquist frequency.
"""

from __future__ import annotations

import cmath
import math

from .windows import hann

__all__ = [
    "lowpass",
    "highpass",
    "bandpass",
    "convolve",
    "frequency_response",
    "magnitude_db",
    "response_sweep",
]


def _sinc(x):
    """Normalised sinc: ``1`` at ``0``, else ``sin(pi*x)/(pi*x)``."""
    if x == 0.0:
        return 1.0
    return math.sin(math.pi * x) / (math.pi * x)


def lowpass(cutoff, taps):
    """Design a windowed-sinc low-pass FIR filter.

    ``cutoff`` is in cycles/sample and must satisfy ``0 < cutoff < 0.5``.
    ``taps`` must be >= 5.  A Hann window is applied and the coefficients are
    normalised so their sum is exactly ``1``.  (A Hann window is zero at both
    ends, so with fewer than five taps the filter collapses and loses its
    cutoff.)
    """
    if not (0.0 < cutoff < 0.5):
        raise ValueError("cutoff must satisfy 0 < cutoff < 0.5, got %r" % cutoff)
    if taps < 5:
        raise ValueError("taps must be >= 5, got %d" % taps)

    mid = (taps - 1) / 2.0
    window = hann(taps)
    h = [2.0 * cutoff * _sinc(2.0 * cutoff * (n - mid)) for n in range(taps)]
    h = [h[i] * window[i] for i in range(taps)]
    total = sum(h)
    return [x / total for x in h]


def highpass(cutoff, taps):
    """Design a high-pass FIR filter by spectral inversion.

    Requires an odd number of ``taps`` (otherwise :class:`ValueError`), so that
    the symmetric centre tap exists: ``h = -lowpass(cutoff, taps)`` and the
    centre coefficient is increased by one.
    """
    if taps % 2 == 0:
        raise ValueError("highpass requires an odd number of taps, got %d" % taps)
    if not (0.0 < cutoff < 0.5):
        raise ValueError("cutoff must satisfy 0 < cutoff < 0.5, got %r" % cutoff)
    if taps < 5:
        raise ValueError("taps must be >= 5, got %d" % taps)

    h = [-x for x in lowpass(cutoff, taps)]
    mid = (taps - 1) // 2
    h[mid] += 1.0
    return h


def bandpass(low, high, taps):
    """Design a band-pass FIR filter: ``lowpass(high) - lowpass(low)``.

    Requires ``0 < low < high < 0.5``.
    """
    if not (0.0 < low < high < 0.5):
        raise ValueError(
            "requires 0 < low < high < 0.5, got low=%r high=%r" % (low, high)
        )
    if taps < 5:
        raise ValueError("taps must be >= 5, got %d" % taps)

    lp_high = lowpass(high, taps)
    lp_low = lowpass(low, taps)
    return [lp_high[i] - lp_low[i] for i in range(taps)]


def convolve(a, b):
    """Return the full linear convolution of ``a`` and ``b``."""
    if not a or not b:
        return []
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def frequency_response(h, f):
    """Return the complex frequency response of ``h`` at ``f`` cycles/sample.

    ``H(f) = sum_n h[n] * exp(-2j*pi*f*n)``.
    """
    acc = 0j
    for n, x in enumerate(h):
        acc += x * cmath.exp(-2j * math.pi * f * n)
    return acc


def magnitude_db(h, f):
    """Return ``20*log10(|H(f)|)`` clamped to a floor of -300 dB."""
    mag = abs(frequency_response(h, f))
    if mag <= 0.0:
        return -300.0
    db = 20.0 * math.log10(mag)
    return max(db, -300.0)


def response_sweep(h, points=256):
    """Return ``[(f, dB), ...]`` for ``f`` from ``0`` to ``0.5`` inclusive.

    ``points`` evenly spaced samples of :func:`magnitude_db`.
    """
    if points < 2:
        return [(0.0, magnitude_db(h, 0.0))]
    return [
        (
            0.5 * i / (points - 1),
            magnitude_db(h, 0.5 * i / (points - 1)),
        )
        for i in range(points)
    ]
