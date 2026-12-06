"""Symmetric window functions written from scratch.

All windows use the *symmetric* definition with denominator ``n - 1`` so that
``w[i] == w[n - 1 - i]``.  A length of one returns ``[1.0]``.  Lengths less
than one raise :class:`ValueError`.
"""

from __future__ import annotations

import math

__all__ = [
    "rectangular",
    "hann",
    "hamming",
    "blackman",
    "WINDOWS",
    "get_window",
]


def _validate(n):
    if n < 1:
        raise ValueError("window length must be >= 1, got %d" % n)


def rectangular(n):
    """Return a length-``n`` rectangular (all ones) window."""
    _validate(n)
    return [1.0] * n


def hann(n):
    """Return a symmetric Hann window: ``0.5 - 0.5*cos(2*pi*i/(n-1))``."""
    _validate(n)
    if n == 1:
        return [1.0]
    denom = n - 1
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / denom) for i in range(n)]


def hamming(n):
    """Return a symmetric Hamming window: ``0.54 - 0.46*cos(2*pi*i/(n-1))``."""
    _validate(n)
    if n == 1:
        return [1.0]
    denom = n - 1
    return [0.54 - 0.46 * math.cos(2.0 * math.pi * i / denom) for i in range(n)]


def blackman(n):
    """Return a symmetric Blackman window.

    ``0.42 - 0.5*cos(2*pi*i/(n-1)) + 0.08*cos(4*pi*i/(n-1))``.
    """
    _validate(n)
    if n == 1:
        return [1.0]
    denom = n - 1
    return [
        0.42
        - 0.5 * math.cos(2.0 * math.pi * i / denom)
        + 0.08 * math.cos(4.0 * math.pi * i / denom)
        for i in range(n)
    ]


#: Mapping of window names (and common aliases) to their factory functions.
WINDOWS = {
    "rectangular": rectangular,
    "rect": rectangular,
    "boxcar": rectangular,
    "hann": hann,
    "hanning": hann,
    "hamming": hamming,
    "blackman": blackman,
}


def get_window(name, n):
    """Return the window called ``name`` with length ``n``.

    Raises :class:`ValueError` for an unknown window name.
    """
    key = str(name).lower()
    try:
        factory = WINDOWS[key]
    except KeyError:
        available = ", ".join(sorted(set(WINDOWS)))
        raise ValueError(
            "unknown window %r (choose from: %s)" % (name, available)
        )
    return factory(n)
