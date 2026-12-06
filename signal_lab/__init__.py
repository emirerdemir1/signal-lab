"""signal-lab: dependency-free DSP primitives.

A small, standard-library-only toolkit for the discrete Fourier transform,
window functions, and FIR filter design.

Author: Emir Erdemir
"""

from __future__ import annotations

from . import dft, fir, windows

__all__ = ["dft", "fir", "windows"]
__version__ = "0.1.0"
