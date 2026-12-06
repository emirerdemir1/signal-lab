"""Tests for :mod:`signal_lab.windows`."""

from __future__ import annotations

import unittest

from signal_lab.windows import (
    WINDOWS,
    blackman,
    get_window,
    hamming,
    hann,
    rectangular,
)


class TestWindows(unittest.TestCase):
    def test_symmetry_all(self):
        for name, factory in WINDOWS.items():
            window = factory(7)
            for i in range(7):
                self.assertAlmostEqual(
                    window[i], window[7 - 1 - i], places=12,
                    msg="window %s not symmetric" % name,
                )

    def test_hann_endpoints_zero(self):
        window = hann(8)
        self.assertAlmostEqual(window[0], 0.0, places=12)
        self.assertAlmostEqual(window[-1], 0.0, places=12)

    def test_blackman_endpoints_near_zero(self):
        window = blackman(9)
        self.assertAlmostEqual(window[0], 0.0, places=12)
        self.assertAlmostEqual(window[-1], 0.0, places=12)

    def test_length_one_is_one(self):
        for factory in (rectangular, hann, hamming, blackman):
            self.assertEqual(factory(1), [1.0])

    def test_rectangular_all_ones(self):
        self.assertEqual(rectangular(5), [1.0] * 5)

    def test_length_less_than_one_raises(self):
        for factory in (rectangular, hann, hamming, blackman):
            with self.assertRaises(ValueError):
                factory(0)

    def test_get_window_unknown_raises(self):
        with self.assertRaises(ValueError):
            get_window("triangle", 8)

    def test_get_window_dispatch(self):
        self.assertEqual(get_window("hann", 4), hann(4))
        self.assertEqual(get_window("Hamming", 4), hamming(4))
        self.assertEqual(get_window("RECT", 4), rectangular(4))

    def test_get_window_length(self):
        self.assertEqual(len(get_window("blackman", 11)), 11)


if __name__ == "__main__":
    unittest.main()
