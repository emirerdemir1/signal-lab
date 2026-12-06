"""Tests for :mod:`signal_lab.dft`."""

from __future__ import annotations

import math
import unittest

from signal_lab.dft import (
    dft,
    dominant_frequency,
    fft,
    frequencies,
    idft,
    ifft,
    magnitude_spectrum,
    phase_spectrum_deg,
    zero_pad,
)


class TestDftBasics(unittest.TestCase):
    def test_impulse(self):
        x = [1.0, 0.0, 0.0, 0.0]
        spectrum = dft(x)
        for value in spectrum:
            self.assertAlmostEqual(value.real, 1.0, places=9)
            self.assertAlmostEqual(value.imag, 0.0, places=9)

    def test_constant(self):
        x = [1.0, 1.0, 1.0, 1.0]
        spectrum = dft(x)
        self.assertAlmostEqual(spectrum[0].real, 4.0, places=9)
        for value in spectrum[1:]:
            self.assertAlmostEqual(abs(value), 0.0, places=9)

    def test_cosine_peaks(self):
        n = 16
        k0 = 3
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        mags = magnitude_spectrum(x)
        self.assertAlmostEqual(mags[k0], n / 2.0, places=6)
        self.assertAlmostEqual(mags[n - k0], n / 2.0, places=6)
        for k in range(n):
            if k not in (k0, n - k0):
                self.assertAlmostEqual(mags[k], 0.0, places=6)

    def test_parseval(self):
        x = [math.sin(0.7 * i) + 0.3 * math.cos(1.1 * i) for i in range(12)]
        spectrum = dft(x)
        time_energy = sum(v * v for v in x)
        freq_energy = sum(abs(v) ** 2 for v in spectrum) / len(x)
        self.assertAlmostEqual(time_energy, freq_energy, places=8)

    def test_linearity(self):
        x = [1.0, 2.0, 3.0, 4.0]
        y = [4.0, 3.0, 2.0, 1.0]
        a, b = 0.7, -2.5
        combined = [a * x[i] + b * y[i] for i in range(4)]
        left = dft(combined)
        right = [a * u + b * v for u, v in zip(dft(x), dft(y))]
        for lv, rv in zip(left, right):
            self.assertAlmostEqual(lv.real, rv.real, places=8)
            self.assertAlmostEqual(lv.imag, rv.imag, places=8)

    def test_idft_roundtrip(self):
        x = [complex(i, -i) for i in range(5)]
        back = idft(dft(x))
        for original, recovered in zip(x, back):
            self.assertAlmostEqual(original.real, recovered.real, places=8)
            self.assertAlmostEqual(original.imag, recovered.imag, places=8)

    def test_phase_spectrum_length(self):
        self.assertEqual(len(phase_spectrum_deg([1.0, 2.0, 3.0])), 3)


class TestFft(unittest.TestCase):
    def test_matches_dft(self):
        for n in (8, 16, 32):
            x = [math.sin(0.3 * i) + 0.2 * math.cos(0.9 * i) for i in range(n)]
            fast = fft(x)
            slow = dft(x)
            for fv, sv in zip(fast, slow):
                self.assertAlmostEqual(fv.real, sv.real, places=6)
                self.assertAlmostEqual(fv.imag, sv.imag, places=6)

    def test_ifft_roundtrip(self):
        x = [math.cos(0.2 * i) for i in range(16)]
        back = ifft(fft(x))
        for original, recovered in zip(x, back):
            self.assertAlmostEqual(original, recovered.real, places=6)
            self.assertAlmostEqual(recovered.imag, 0.0, places=6)

    def test_fft_raises_for_non_power_of_two(self):
        with self.assertRaises(ValueError):
            fft([0.0] * 6)

    def test_ifft_raises_for_non_power_of_two(self):
        with self.assertRaises(ValueError):
            ifft([0j] * 6)

    def test_ifft_normalisation(self):
        # ifft of a unit impulse at DC is constant 1/N.
        back = ifft([1.0 + 0j, 0j, 0j, 0j])
        for value in back:
            self.assertAlmostEqual(value.real, 0.25, places=9)
            self.assertAlmostEqual(value.imag, 0.0, places=9)


class TestHelpers(unittest.TestCase):
    def test_zero_pad_length(self):
        self.assertEqual(len(zero_pad([1.0, 2.0, 3.0], 8)), 8)

    def test_zero_pad_values(self):
        padded = zero_pad([1.0, 2.0], 4)
        self.assertEqual(padded, [1.0, 2.0, 0.0, 0.0])

    def test_zero_pad_same_length(self):
        self.assertEqual(zero_pad([1.0, 2.0], 2), [1.0, 2.0])

    def test_zero_pad_raises_when_shrinking(self):
        with self.assertRaises(ValueError):
            zero_pad([1.0, 2.0, 3.0], 2)

    def test_frequencies(self):
        self.assertEqual(frequencies(4, 8.0), [0.0, 2.0, 4.0, 6.0])

    def test_dominant_frequency(self):
        n = 16
        k0 = 3
        x = [math.cos(2.0 * math.pi * k0 * i / n) for i in range(n)]
        self.assertAlmostEqual(dominant_frequency(x, 16.0), 3.0, places=6)

    def test_magnitude_spectrum_impulse(self):
        mags = magnitude_spectrum([1.0, 0.0, 0.0, 0.0])
        for value in mags:
            self.assertAlmostEqual(value, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
