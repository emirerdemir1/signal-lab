"""Discrete Fourier transform primitives written from scratch.

This module implements:

* the naive O(N^2) discrete Fourier transform :func:`dft` and its inverse
  :func:`idft`, valid for any length;
* an iterative radix-2 Cooley-Tukey fast Fourier transform :func:`fft` and its
  inverse :func:`ifft`, valid for power-of-two lengths;
* helpers for magnitude/phase spectra, bin frequencies, dominant frequency
  detection, and zero padding.

Only the Python standard library (``math`` and ``cmath``) is used.
"""

from __future__ import annotations

import cmath
import math

__all__ = [
    "dft",
    "idft",
    "fft",
    "ifft",
    "magnitude_spectrum",
    "phase_spectrum_deg",
    "frequencies",
    "dominant_frequency",
    "zero_pad",
]


def dft(samples):
    """Return the discrete Fourier transform of ``samples``.

    Naive O(N^2) implementation.  ``samples`` may be a sequence of real or
    complex numbers of any length.  Returns a list of ``N`` complex bins::

        X[k] = sum_{n=0}^{N-1} x[n] * exp(-2j*pi*k*n/N)
    """
    n = len(samples)
    out = []
    for k in range(n):
        acc = 0j
        for t in range(n):
            acc += samples[t] * cmath.exp(-2j * math.pi * k * t / n)
        out.append(acc)
    return out


def idft(spectrum):
    """Return the inverse discrete Fourier transform of ``spectrum``.

    Valid for any length ``N``::

        x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(2j*pi*k*n/N)
    """
    n = len(spectrum)
    out = []
    for t in range(n):
        acc = 0j
        for k in range(n):
            acc += spectrum[k] * cmath.exp(2j * math.pi * k * t / n)
        out.append(acc / n)
    return out


def fft(samples):
    """Iterative radix-2 Cooley-Tukey fast Fourier transform.

    ``samples`` must have a power-of-two length; otherwise :class:`ValueError`
    is raised.  The result is identical to :func:`dft`.
    """
    n = len(samples)
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(
            "fft requires a power-of-two length, got %d" % n
        )

    a = [complex(x) for x in samples]

    # Bit-reversal permutation.
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    # Butterflies.
    length = 2
    while length <= n:
        half = length >> 1
        wlen = cmath.exp(-2j * math.pi / length)
        for start in range(0, n, length):
            w = 1 + 0j
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def ifft(spectrum):
    """Inverse FFT of ``spectrum`` using the conjugate trick.

    ``ifft(X) = conj(fft(conj(X))) / N``.  Power-of-two length only.
    """
    n = len(spectrum)
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(
            "ifft requires a power-of-two length, got %d" % n
        )
    conj = [c.conjugate() for c in spectrum]
    transformed = fft(conj)
    return [c.conjugate() / n for c in transformed]


def magnitude_spectrum(samples):
    """Return the magnitude ``|X[k]|`` of the DFT of ``samples``."""
    return [abs(x) for x in dft(samples)]


def phase_spectrum_deg(samples):
    """Return the phase of the DFT of ``samples`` in degrees."""
    return [math.degrees(cmath.phase(x)) for x in dft(samples)]


def frequencies(n, sample_rate=1.0):
    """Return the ``n`` bin frequencies in Hz: ``k * sample_rate / n``."""
    return [k * sample_rate / n for k in range(n)]


def dominant_frequency(samples, sample_rate=1.0):
    """Return the frequency (Hz) of the strongest bin in ``0 .. n//2``.

    Only the non-negative half of the spectrum is searched.
    """
    n = len(samples)
    if n == 0:
        raise ValueError("dominant_frequency requires at least one sample")
    mags = magnitude_spectrum(samples)
    limit = n // 2
    best = 0
    best_val = -1.0
    for k in range(limit + 1):
        if mags[k] > best_val:
            best_val = mags[k]
            best = k
    return best * sample_rate / n


def zero_pad(samples, n):
    """Return ``samples`` padded with zeros to length ``n``.

    ``n`` must be greater than or equal to ``len(samples)``, otherwise
    :class:`ValueError` is raised.
    """
    m = len(samples)
    if n < m:
        raise ValueError(
            "target length %d is smaller than input length %d" % (n, m)
        )
    return list(samples) + [0.0] * (n - m)
