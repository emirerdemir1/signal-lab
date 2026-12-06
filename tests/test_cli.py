"""Tests for the :mod:`signal_lab.cli` command line interface."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from signal_lab.cli import main


class _TempOutMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestSpectrumCommand(_TempOutMixin, unittest.TestCase):
    def test_creates_files(self):
        rc = main(
            [
                "spectrum", "--freq", "0.1", "--freq2", "0.3", "--n", "128",
                "--window", "hann", "--out", str(self.out),
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "spectrum.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_csv_header_and_row_count(self):
        main(["spectrum", "--freq", "0.1", "--n", "64", "--out", str(self.out)])
        with (self.out / "spectrum.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["frequency_hz", "magnitude_db"])
        self.assertEqual(len(rows) - 1, 64)

    def test_zero_pad_to_next_power_of_two(self):
        main(["spectrum", "--freq", "0.1", "--n", "100", "--out", str(self.out)])
        with (self.out / "spectrum.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows) - 1, 128)

    def test_summary_parses(self):
        main(
            [
                "spectrum", "--freq", "0.1", "--freq2", "0.3", "--n", "128",
                "--out", str(self.out),
            ]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        for key in ("window", "n", "sample_rate", "dominant_frequency", "peaks"):
            self.assertIn(key, summary)
        self.assertEqual(summary["window"], "hann")
        self.assertEqual(summary["n"], 128)
        self.assertGreaterEqual(len(summary["peaks"]), 1)
        self.assertLessEqual(len(summary["peaks"]), 3)
        self.assertIn(
            summary["dominant_frequency"],
            [peak["frequency_hz"] for peak in summary["peaks"]],
        )

    def test_peaks_stay_in_the_positive_band(self):
        main(
            [
                "spectrum", "--freq", "0.1", "--freq2", "0.3", "--n", "128",
                "--out", str(self.out),
            ]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        for peak in summary["peaks"]:
            self.assertGreaterEqual(peak["frequency_hz"], 0.0)
            self.assertLessEqual(peak["frequency_hz"], 0.5)
        self.assertAlmostEqual(summary["dominant_frequency"], 0.1, places=2)

    def test_sample_rate_is_used_for_the_tone(self):
        main(
            [
                "spectrum", "--freq", "100", "--sample-rate", "1000",
                "--n", "128", "--out", str(self.out),
            ]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        # 100 Hz at fs = 1000 Hz, n = 128 -> bin 12.8 -> nearest bin 13.
        bin_hz = 1000.0 / 128.0
        self.assertAlmostEqual(
            summary["dominant_frequency"], 13 * bin_hz, delta=bin_hz
        )


class TestDesignCommand(_TempOutMixin, unittest.TestCase):
    def test_creates_files_lowpass(self):
        rc = main(
            ["design", "--kind", "lowpass", "--cutoff", "0.2", "--taps", "31",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "taps.csv").exists())
        self.assertTrue((self.out / "response.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_taps_header_and_row_count(self):
        main(
            ["design", "--kind", "lowpass", "--cutoff", "0.2", "--taps", "31",
             "--out", str(self.out)]
        )
        with (self.out / "taps.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["index", "coefficient"])
        self.assertEqual(len(rows) - 1, 31)

    def test_response_header_and_row_count(self):
        main(
            ["design", "--kind", "lowpass", "--cutoff", "0.2", "--taps", "31",
             "--out", str(self.out)]
        )
        with (self.out / "response.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["frequency", "magnitude_db"])
        self.assertEqual(len(rows) - 1, 256)

    def test_summary_parses(self):
        main(
            ["design", "--kind", "lowpass", "--cutoff", "0.2", "--taps", "31",
             "--out", str(self.out)]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        for key in ("kind", "taps", "cutoff", "dc_gain", "symmetric", "peak_db"):
            self.assertIn(key, summary)
        self.assertEqual(summary["kind"], "lowpass")
        self.assertTrue(summary["symmetric"])

    def test_bandpass(self):
        rc = main(
            ["design", "--kind", "bandpass", "--cutoff", "0.1", "--cutoff2", "0.3",
             "--taps", "31", "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertEqual(summary["kind"], "bandpass")
        self.assertIn("cutoff2", summary)
        self.assertAlmostEqual(summary["dc_gain"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
