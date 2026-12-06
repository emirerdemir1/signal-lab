"""Tests for :mod:`signal_lab.fir`."""

from __future__ import annotations

import unittest

from signal_lab.fir import (
    _sinc,
    bandpass,
    convolve,
    frequency_response,
    highpass,
    lowpass,
    magnitude_db,
    response_sweep,
)


class TestSinc(unittest.TestCase):
    def test_at_zero(self):
        self.assertEqual(_sinc(0.0), 1.0)

    def test_at_integer(self):
        self.assertAlmostEqual(_sinc(1.0), 0.0, places=12)
        self.assertAlmostEqual(_sinc(-2.0), 0.0, places=12)


class TestLowpass(unittest.TestCase):
    def test_symmetric(self):
        h = lowpass(0.2, 31)
        for i in range(31):
            self.assertAlmostEqual(h[i], h[31 - 1 - i], places=12)

    def test_sum_is_one(self):
        h = lowpass(0.2, 31)
        self.assertAlmostEqual(sum(h), 1.0, places=12)

    def test_dc_gain(self):
        h = lowpass(0.2, 31)
        self.assertAlmostEqual(abs(frequency_response(h, 0.0)), 1.0, places=9)

    def test_stopband_attenuation(self):
        h = lowpass(0.2, 31)
        self.assertLess(abs(frequency_response(h, 0.5)), 1e-3)

    def test_cutoff_validation(self):
        with self.assertRaises(ValueError):
            lowpass(0.5, 31)
        with self.assertRaises(ValueError):
            lowpass(0.0, 31)

    def test_taps_validation(self):
        with self.assertRaises(ValueError):
            lowpass(0.2, 2)
        # Fewer than five taps: the Hann window is zero at both ends, so the
        # design would collapse and lose its cutoff.
        for taps in (1, 3, 4):
            with self.subTest(taps=taps):
                with self.assertRaises(ValueError):
                    lowpass(0.2, taps)


class TestHighpass(unittest.TestCase):
    def test_dc_gain_is_zero(self):
        h = highpass(0.2, 31)
        self.assertLess(abs(frequency_response(h, 0.0)), 1e-3)

    def test_nyquist_gain(self):
        h = highpass(0.2, 31)
        self.assertAlmostEqual(abs(frequency_response(h, 0.5)), 1.0, places=1)

    def test_even_taps_raise(self):
        with self.assertRaises(ValueError):
            highpass(0.2, 30)


class TestBandpass(unittest.TestCase):
    def test_peak_inside_passband(self):
        h = bandpass(0.1, 0.3, 31)
        sweep = response_sweep(h, 512)
        peak_freq = max(sweep, key=lambda pair: pair[1])[0]
        self.assertGreaterEqual(peak_freq, 0.1)
        self.assertLessEqual(peak_freq, 0.3)

    def test_dc_gain_small(self):
        h = bandpass(0.1, 0.3, 31)
        self.assertLess(abs(frequency_response(h, 0.0)), 1e-3)

    def test_validation(self):
        with self.assertRaises(ValueError):
            bandpass(0.3, 0.1, 31)


class TestConvolve(unittest.TestCase):
    def test_identity_kernel(self):
        signal = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(convolve(signal, [1.0]), signal)

    def test_output_length(self):
        self.assertEqual(len(convolve([0.0] * 5, [0.0] * 3)), 7)

    def test_known_values(self):
        self.assertEqual(convolve([1.0, 1.0], [1.0, 1.0]), [1.0, 2.0, 1.0])

    def test_empty(self):
        self.assertEqual(convolve([], [1.0]), [])


class TestResponseHelpers(unittest.TestCase):
    def test_magnitude_db_floor(self):
        self.assertEqual(magnitude_db([0.0, 0.0], 0.1), -300.0)

    def test_response_sweep_length(self):
        h = lowpass(0.2, 31)
        sweep = response_sweep(h, 256)
        self.assertEqual(len(sweep), 256)
        self.assertAlmostEqual(sweep[0][0], 0.0, places=12)
        self.assertAlmostEqual(sweep[-1][0], 0.5, places=12)

    def test_response_sweep_passband_peak(self):
        h = lowpass(0.2, 31)
        sweep = response_sweep(h, 256)
        self.assertAlmostEqual(sweep[0][1], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
