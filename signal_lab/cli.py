"""Command line interface for signal-lab.

Two subcommands are provided:

``spectrum``
    Build a test signal, window it, zero-pad to the next power of two, take the
    FFT, and write ``spectrum.csv`` and ``summary.json``.

``design``
    Design an FIR filter (low-pass, high-pass, or band-pass) and write
    ``taps.csv``, ``response.csv``, and ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .dft import dominant_frequency, fft, frequencies
from .fir import bandpass, highpass, lowpass, response_sweep
from .windows import get_window

__all__ = ["build_parser", "main"]


def _next_power_of_two(n):
    power = 1
    while power < n:
        power <<= 1
    return power


def _db(magnitude):
    if magnitude <= 0.0:
        return -300.0
    return max(20.0 * math.log10(magnitude), -300.0)


def _run_spectrum(args):
    n = args.n
    if n < 1:
        raise SystemExit("--n must be >= 1")
    sample_rate = args.sample_rate

    if sample_rate <= 0.0:
        raise SystemExit("--sample-rate must be > 0")

    signal = [
        math.sin(2.0 * math.pi * args.freq * i / sample_rate) for i in range(n)
    ]
    if args.freq2 is not None:
        signal = [
            signal[i]
            + 0.5 * math.sin(2.0 * math.pi * args.freq2 * i / sample_rate)
            for i in range(n)
        ]

    window = get_window(args.window, n)
    windowed = [signal[i] * window[i] for i in range(n)]

    nfft = _next_power_of_two(n)
    padded = windowed + [0.0] * (nfft - len(windowed))

    spectrum = fft(padded)
    freqs = frequencies(nfft, sample_rate)
    db_values = [_db(abs(spectrum[k])) for k in range(nfft)]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "spectrum.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frequency_hz", "magnitude_db"])
        for k in range(nfft):
            writer.writerow([freqs[k], db_values[k]])

    dominant = dominant_frequency(padded, sample_rate)
    half = nfft // 2
    magnitudes = [abs(spectrum[k]) for k in range(half + 1)]
    maxima = []
    for k in range(half + 1):
        left = magnitudes[k - 1] if k > 0 else -1.0
        right = magnitudes[k + 1] if k < half else -1.0
        if magnitudes[k] > left and magnitudes[k] >= right:
            maxima.append(k)
    maxima.sort(key=lambda k: magnitudes[k], reverse=True)
    peaks = [
        {"frequency_hz": freqs[k], "magnitude_db": db_values[k]}
        for k in maxima[:3]
    ]
    summary = {
        "window": args.window,
        "n": n,
        "sample_rate": sample_rate,
        "dominant_frequency": dominant,
        "peaks": peaks,
    }
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("signal-lab spectrum")
    print("  window            : %s" % args.window)
    print("  n                 : %d" % n)
    print("  fft length        : %d (zero-padded)" % nfft)
    print("  sample_rate       : %g" % sample_rate)
    print("  dominant_frequency: %g" % dominant)
    print("  strongest peaks   :")
    for peak in peaks:
        print(
            "    %-12g Hz  %8.3f dB" % (peak["frequency_hz"], peak["magnitude_db"])
        )
    print("  wrote             : %s" % (out_dir / "spectrum.csv"))
    print("  wrote             : %s" % (out_dir / "summary.json"))
    return 0


def _run_design(args):
    taps = args.taps
    if args.kind == "lowpass":
        h = lowpass(args.cutoff, taps)
    elif args.kind == "highpass":
        h = highpass(args.cutoff, taps)
    elif args.kind == "bandpass":
        if args.cutoff2 is None:
            raise SystemExit("--kind bandpass requires --cutoff2")
        h = bandpass(args.cutoff, args.cutoff2, taps)
    else:  # pragma: no cover - argparse restricts choices
        raise SystemExit("unknown kind %r" % args.kind)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "taps.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "coefficient"])
        for i, c in enumerate(h):
            writer.writerow([i, c])

    sweep = response_sweep(h, 256)
    with (out_dir / "response.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frequency", "magnitude_db"])
        for f, db in sweep:
            writer.writerow([f, db])

    dc_gain = sum(h)
    symmetric = all(abs(h[i] - h[-1 - i]) < 1e-12 for i in range(len(h) // 2))
    peak_db = max(db for _, db in sweep)

    summary = {
        "kind": args.kind,
        "taps": taps,
        "cutoff": args.cutoff,
        "dc_gain": dc_gain,
        "symmetric": symmetric,
        "peak_db": peak_db,
    }
    if args.kind == "bandpass":
        summary["cutoff2"] = args.cutoff2
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("signal-lab design")
    print("  kind        : %s" % args.kind)
    print("  taps        : %d" % taps)
    print("  cutoff      : %g" % args.cutoff)
    if args.kind == "bandpass":
        print("  cutoff2     : %g" % args.cutoff2)
    print("  dc_gain     : %.6f" % dc_gain)
    print("  symmetric   : %s" % symmetric)
    print("  peak_db     : %.3f" % peak_db)
    print("  wrote       : %s" % (out_dir / "taps.csv"))
    print("  wrote       : %s" % (out_dir / "response.csv"))
    print("  wrote       : %s" % (out_dir / "summary.json"))
    return 0


def build_parser():
    """Build and return the argument parser for the ``signal-lab`` CLI."""
    parser = argparse.ArgumentParser(
        prog="signal-lab",
        description="Dependency-free DSP primitives: DFT/FFT, windows, FIR design.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser(
        "spectrum",
        help="windowed FFT spectrum of a two-tone test signal",
    )
    sp.add_argument("--freq", type=float, required=True, help="tone frequency")
    sp.add_argument("--freq2", type=float, default=None, help="second tone")
    sp.add_argument("--n", type=int, default=128, help="number of samples")
    sp.add_argument("--window", default="hann", help="window name")
    sp.add_argument(
        "--sample-rate", dest="sample_rate", type=float, default=1.0,
        help="sample rate in Hz",
    )
    sp.add_argument("--out", default="out", help="output directory")
    sp.set_defaults(func=_run_spectrum)

    dp = sub.add_parser("design", help="design an FIR filter")
    dp.add_argument(
        "--kind", choices=["lowpass", "highpass", "bandpass"], required=True,
    )
    dp.add_argument("--cutoff", type=float, required=True, help="cutoff (cycles/sample)")
    dp.add_argument("--cutoff2", type=float, default=None, help="upper cutoff (bandpass)")
    dp.add_argument("--taps", type=int, default=31, help="number of taps")
    dp.add_argument("--out", default="out", help="output directory")
    dp.set_defaults(func=_run_design)

    return parser


def main(argv=None):
    """Entry point.  ``argv`` defaults to ``sys.argv[1:]`` when ``None``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
