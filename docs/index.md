# mokutools

mokutools loads Liquid Instruments Moku:Lab and Moku:Pro phasemeter recordings and moves files on a Moku SSD. Phase and frequency spectra are estimated with SpecKit.

A recording can be a phasemeter CSV, a MATLAB `.mat` file that holds a `moku` variable, a zip of either of those, or a Liquid Instruments `.li` file. Converting `.li` runs the separate `mokucli` program. The analysis in this package is the phasemeter table: time, set frequency, measured frequency, phase in cycles, and the I and Q voltages.

## Install

```bash
pip install mokutools
```

`import mokutools` provides `__version__`. The version in this tree is `1.0.3`. Load data from `mokutools.phasemeter`. Talk to a device with `mokutools.moku_io`, the `moku` command, or `mokutools.moku_io.notebook`.

Python 3.8 or newer. The spectrum call needs SpecKit, which is installed with the package.

## Load a recording and estimate a phase spectrum

The repository ships `tests/MokuPhasemeterData_MokuProTest.csv.zip`. From the repository root:

```python
from mokutools.phasemeter import MokuPhasemeterObject

data = MokuPhasemeterObject(
    "tests/MokuPhasemeterData_MokuProTest.csv.zip",
    spectrums=["phase"],
)
spec = data.ps["1_phase"]
print(f"{data.nchan} channels, fs = {data.fs} Hz, {data.duration:.1f} s")
print(data.date)
print(f"{spec.f.size} bins from {spec.f[0]:.4g} Hz to {spec.f[-1]:.4g} Hz")
```

That file prints:

```text
2 channels, fs = 37.252902985 Hz, 268.1 s
2024-05-14 15:22:57+02:00
189 bins from 0.003731 Hz to 18.34 Hz
```

`data.df` is float64. `1_phase` is `1_cycles * 2π`, in radians. `spec` is a `speckit.analysis.SpectrumResult`. `spec.f` is frequency in Hz. `spec.asd` is the one-sided amplitude spectral density of the phase series, in rad/√Hz. `spec.psd` is the one-sided power spectral density, in rad²/Hz. No window or bin-count arguments were passed, so those 189 bins are SpecKit's default plan for this series. Extra keywords on `MokuPhasemeterObject` or `spectrum` are forwarded to `speckit.compute_spectrum`.

The preamble of this file names four inputs. The numeric table has two channels, and the loader counts columns.

To pull a file off an instrument, pass its address and a substring of the filename:

```python
data = MokuPhasemeterObject(filename="measurement", ip="10.0.0.1")
```

That call needs a Moku at `ip`. It was not run for these pages. The [phasemeter](reference/phasemeter.md) page describes what it does on the device, and the [device files](reference/device-files.md) page describes list, download, upload, and delete.

## Reference

The [reference](reference/index.md) covers the public functions, the columns and units the parser expects, and the `moku` command.

[Repository](https://github.com/mdovale/mokutools) · [PyPI](https://pypi.org/project/mokutools/)
