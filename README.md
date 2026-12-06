# signal-lab

[![tests](https://github.com/emirerdemir1/signal-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/emirerdemir1/signal-lab/actions/workflows/tests.yml)

**Dependency-free DSP primitives, written from scratch.**

`signal-lab` is a small, pure-Python toolkit for the discrete Fourier transform,
window functions, and FIR filter design. Everything is implemented by hand using
only the Python standard library — no NumPy, no SciPy, no Matplotlib. It is
useful as a reference implementation, a teaching aid, and a lightweight
command-line tool for quick spectral analysis or filter design.

- Pure standard library: `math`, `cmath`, `json`, `csv`, `argparse`, `pathlib`.
- Python 3.9+ compatible.
- Naive DFT for any length and an iterative radix-2 FFT for power-of-two lengths.
- Symmetric window functions (rectangular, Hann, Hamming, Blackman).
- Windowed-sinc FIR design: low-pass, high-pass, and band-pass.
- A CLI (`spectrum` and `design`) that writes CSV and JSON.

## Modules

| Module | Contents |
| --- | --- |
| `signal_lab/dft.py` | `dft`, `idft`, `fft`, `ifft`, `magnitude_spectrum`, `phase_spectrum_deg`, `frequencies`, `dominant_frequency`, `zero_pad` |
| `signal_lab/windows.py` | `rectangular`, `hann`, `hamming`, `blackman`, `WINDOWS`, `get_window` |
| `signal_lab/fir.py` | `lowpass`, `highpass`, `bandpass`, `convolve`, `frequency_response`, `magnitude_db`, `response_sweep` |
| `signal_lab/cli.py` | `build_parser`, `main` — the `spectrum` and `design` subcommands |
| `signal_lab/__main__.py` | Enables `python -m signal_lab` |

## The DFT formula

```
        N-1
X[k] =  sum  x[n] * exp(-2j * pi * k * n / N)          forward DFT
        n=0

        1   N-1
x[n] = ---  sum  X[k] * exp(+2j * pi * k * n / N)      inverse DFT
        N   k=0
```

The FFT implements the same transform with the iterative radix-2 Cooley-Tukey
algorithm and bit-reversal permutation, and is only defined for power-of-two
lengths.

## Installation

```bash
pip install .
```

or, for development, simply run from the repository root without installing:

```bash
python -m signal_lab --help
```

## Command line usage

### `spectrum` — windowed FFT of a test signal

Builds `x[n] = sin(2*pi*f*n) + 0.5*sin(2*pi*f2*n)`, applies a window, zero-pads
to the next power of two, computes the FFT, and writes `spectrum.csv`
(`frequency_hz,magnitude_db`) plus `summary.json`.

```bash
python -m signal_lab spectrum --freq 0.1 --freq2 0.3 --n 128 --window hann --sample-rate 1.0 --out out/spectrum
```

Real output:

```text
signal-lab spectrum
  window            : hann
  n                 : 128
  fft length        : 128 (zero-padded)
  sample_rate       : 1
  dominant_frequency: 0.101562
  strongest peaks   :
    0.101562     Hz    29.814 dB
    0.296875     Hz    23.123 dB
  wrote             : out\spectrum\spectrum.csv
  wrote             : out\spectrum\summary.json
```

The generated `summary.json`:

```json
{
  "window": "hann",
  "n": 128,
  "sample_rate": 1.0,
  "dominant_frequency": 0.1015625,
  "peaks": [
    {
      "frequency_hz": 0.1015625,
      "magnitude_db": 29.81376472912055
    },
    {
      "frequency_hz": 0.296875,
      "magnitude_db": 23.122840154180047
    }
  ]
}
```

The first few lines of `spectrum.csv`:

```text
frequency_hz,magnitude_db
0.0,-43.72753091194518
0.0078125,-43.34384130841437
```

### `design` — windowed-sinc FIR filter

Designs a low-pass, high-pass, or band-pass filter and writes `taps.csv`
(`index,coefficient`), `response.csv` (`frequency,magnitude_db`), and
`summary.json` (`kind, taps, cutoff, dc_gain, symmetric, peak_db`).

```bash
python -m signal_lab design --kind lowpass --cutoff 0.2 --taps 31 --out out/design
```

Real output:

```text
signal-lab design
  kind        : lowpass
  taps        : 31
  cutoff      : 0.2
  dc_gain     : 1.000000
  symmetric   : True
  peak_db     : 0.051
  wrote       : out\design\taps.csv
  wrote       : out\design\response.csv
  wrote       : out\design\summary.json
```

The generated `summary.json`:

```json
{
  "kind": "lowpass",
  "taps": 31,
  "cutoff": 0.2,
  "dc_gain": 0.9999999999999999,
  "symmetric": true,
  "peak_db": 0.0513679614603919
}
```

The first few lines of `taps.csv`:

```text
index,coefficient
0,-0.0
1,-0.00023615506861038627
2,-0.0006218462271251711
3,0.0014881681915432643
4,0.004550824530707843
```

High-pass (needs an odd number of taps) and band-pass:

```bash
python -m signal_lab design --kind highpass --cutoff 0.2 --taps 31 --out out/hp
python -m signal_lab design --kind bandpass --cutoff 0.1 --cutoff2 0.3 --taps 31 --out out/bp
```

## Library usage

```python
import math

from signal_lab.dft import dominant_frequency
from signal_lab.windows import get_window
from signal_lab.fir import lowpass, magnitude_db

n = 128
signal = [math.sin(2 * math.pi * 0.1 * i) for i in range(n)]
windowed = [signal[i] * get_window("hann", n)[i] for i in range(n)]

print(dominant_frequency(windowed, 1.0))     # -> 0.1015625

h = lowpass(0.2, 31)
print(magnitude_db(h, 0.0))                   # -> ~0.0 dB
print(magnitude_db(h, 0.5))                   # -> very low, stopband
```

## Tests

The test suite covers the DFT/FFT identities (impulse, constant, cosine peaks,
Parseval, linearity), FFT-vs-DFT agreement, window symmetry, FIR coefficients
and responses, and the CLI. Run it with:

```bash
python -m unittest discover -s tests -t .
```

Expected result:

```text
Ran 60 tests in ...s

OK
```

On Windows PowerShell, `unittest` writes its progress to stderr, so the shell
may report a non-zero exit code even when the run ends with `OK`; trust the
`OK` line.

## License

MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Emir Erdemir.

## Related repositories

- [rlc-response](https://github.com/emirerdemir1/rlc-response)
- [filter-design](https://github.com/emirerdemir1/filter-design)
