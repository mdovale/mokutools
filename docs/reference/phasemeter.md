# Phasemeter

`mokutools.phasemeter` loads one phasemeter recording, adds phase columns, and can store SpecKit spectra on the object.

```python
from mokutools.phasemeter import MokuPhasemeterObject, parse_header, mat_to_csv
```

`DELIMITER` is `', '` and `NCOLS_PER_CHANNEL` is `5`. The loader uses both. Header parsing and the MATLAB conversion are specified in [file-formats.md](file-formats.md).

## Goal

Turn a phasemeter file into a float table with time in seconds, frequency in hertz, phase in cycles and in radians, and I and Q in volts, then estimate spectra of the phase or frequency columns.

## Scope

In: `MokuPhasemeterObject`, `data_labels`, `spectrum`, and the attributes set during loading.

Out: the SSD transfer itself ([device-files.md](device-files.md)) and the archive sniffing used before the table is read ([file-formats.md](file-formats.md)).

## MokuPhasemeterObject

```python
MokuPhasemeterObject(
    filename=None,
    start_time=None,
    duration=None,
    prefix=None,
    spectrums=[],
    logger=None,
    ip=None,
    output_path=None,
    archive_file=False,
    delete_original=False,
    remove_from_server=False,
    *args,
    **kwargs,
)
```

`filename` is a local path, or, when `ip` is set, a substring matched against names on that device. One of those two must be present.

- Calling `MokuPhasemeterObject()` raises `ValueError`: `Either 'filename' or both 'ip' and 'filename' must be specified.`
- Calling it with `ip` and no `filename` raises `ValueError`: `If 'ip' is provided, 'filename' must also be specified.`
- A missing local path raises `FileNotFoundError` from the file open.

`logger` defaults to `logging.getLogger("mokutools.phasemeter")`. The loader logs at debug. It does not attach a handler.

`*args` and `**kwargs` are passed to `spectrum` only when `spectrums` is non-empty. They are SpecKit arguments (`Jdes`, `win`, `order`, and the rest of `speckit.compute_spectrum`). mokutools does not read them.

### Reading a local file

CSV and a zip whose first member is CSV are read in place. `filename` stays that path.

A `.mat` file, or a zip that contains exactly one `.mat`, is converted with `mat_to_csv` and then read as CSV. A file whose first bytes are `LI` is converted with:

```text
mokucli convert <path> --format=csv
```

The CSV is expected beside the `.li` file, with the extension replaced by `.csv`. If `mokucli` is not on `PATH`, `subprocess.run` raises `FileNotFoundError`. If `mokucli` runs and returns non-zero, it raises `subprocess.CalledProcessError`.

After a conversion, `archive_file=True` writes `<csv>.zip` containing the CSV, deletes the plain CSV, and sets `filename` to the zip. `delete_original=True` deletes the source `.mat` or `.li`. The converted CSV is deleted after the table is in memory whenever `archive_file` is false, and `filename` still ends in `.csv` even though that path is gone. A CSV that did not need conversion is left on disk.

### Reading from a device

When `ip` is set, the object calls `list_files(ip)` and keeps names that contain `filename` as a substring, case-sensitive. No match raises `FileNotFoundError`: `No files matching '<filename>' found on device at <ip>.` Several matches log an info line and use the first name in the list returned by the device. That file is downloaded with `convert=False` and `archive=False` into `output_path` or the current directory. `remove_from_server=True` deletes it on the device after the download. The local path is then loaded by the same rules as a local file, so a downloaded `.li` or `.mat` is still converted on this machine.

This path needs a reachable Moku. It was not executed while writing these pages.

### Time slice

`start_time` defaults to `None`, stored as `0.0`, and the first row loaded is row 0. A number of seconds becomes `start_row = int(start_time * fs)`, truncated toward zero. `duration=None` reads through the end of the file. A duration becomes `int(duration * fs)` rows. `end_row` is `start_row` plus that requested count. If the file ends first, fewer rows are read, `ndata` is the count actually read, and `end_row` stays at the requested stop.

`duration` on the object is `ndata / fs` seconds, using the rate parsed from the header. If the header has no acquisition rate, `fs` is `None` and that division raises `TypeError`.

On `tests/MokuPhasemeterData_MokuProTest.csv.zip` (`fs` is `37.252902985` Hz):

```python
from mokutools.phasemeter import MokuPhasemeterObject

sliced = MokuPhasemeterObject(
    "tests/MokuPhasemeterData_MokuProTest.csv.zip",
    start_time=0.1,
    duration=0.5,
)
```

`start_row` is 3, `ndata` is 18, and `duration` is about `0.483` s. The first loaded time is `0.0805306368` s. Requesting `start_time=267` and `duration=10` starts at row 9946, reads the 40 rows that remain, and leaves `end_row` at 10318.

### The table

`nchan` is `(ncols - 1) // NCOLS_PER_CHANNEL`. Each channel occupies five columns after time, in this order:

| Column | Meaning | Unit |
|--------|---------|------|
| `time` | sample time | s |
| `{n}_set_freq` | set frequency | Hz |
| `{n}_freq` | measured frequency | Hz |
| `{n}_cycles` | phase | cycles |
| `{n}_i` | I | V |
| `{n}_q` | Q | V |

`n` starts at 1. Names come from position, not from the text of the column-title comment. `data_labels()` returns that list and does not include the derived columns. Every column is read as `float64` with `sep=','` and `skipinitialspace=True`, which accepts the `', '` delimiter used in these files.

Two columns are then added per channel:

- `{n}_phase` is `{n}_cycles * 2π`, in radians.
- `{n}_freq2phase` is `speckit.dsp.frequency2phase({n}_freq, fs)`. With SpecKit's default `subtract_mean=True` that is `(2π / fs) * cumsum(f - mean(f))`, in radians. `fs` must be positive; SpecKit raises `ValueError` otherwise.

`prefix`, if set, is prepended to every column name after those columns exist and after an optional constructor spectrum. `labels` stays unprefixed. `ps` keys from `spectrums=` stay unprefixed too, because that spectrum runs before the rename.

The sample zip has 14 header lines, 11 numeric columns, and 9986 samples (about 268.1 s). Its preamble lists four inputs. `nchan` is 2, because the table is time plus two groups of five. `date` is `2024-05-14 15:22:57+02:00`, a timezone-aware `pandas.Timestamp`. `header` holds the preamble lines. Acquisition settings in those lines (impedance, range, bandwidth, clock) are not copied onto attributes.

### Attributes

| Attribute | What it holds |
|-----------|----------------|
| `filename` | path last used for the read; see the conversion rules above |
| `fs` | sample rate in Hz, or `None` if the rate line was missing |
| `date` | `pandas.Timestamp` or `None` |
| `df` | the float64 table, including derived columns |
| `nchan` | channel count from the column formula |
| `ncols` | numeric columns seen by the CSV parser |
| `header` | preamble lines |
| `header_rows` | length of `header` |
| `labels` | `data_labels()`, without derived columns and without `prefix` |
| `ndata` | rows in `df` |
| `nrows` | `header_rows + start_row + ndata` |
| `duration` | `ndata / fs` seconds |
| `start_time`, `start_row`, `end_row` | the slice described above |
| `ps` | dict of spectra, empty until `spectrum` runs |

## spectrum

```python
obj.spectrum(which="phase", channels=[], *args, **kwargs)
```

The method returns `None`. It writes `speckit.compute_spectrum(series, fs=obj.fs, *args, **kwargs)` into `obj.ps`. Each value is a `speckit.analysis.SpectrumResult`. `f` is Hz. For a phase series, `asd` is rad/√Hz and `psd` is rad²/Hz. For `{n}_freq`, `asd` is Hz/√Hz and `psd` is Hz²/Hz. `{n}_freq2phase` uses the phase units. Previous keys are kept; a repeated key is replaced.

`which` may be a string or a list of strings. A string is treated as a one-element list.

If that list has one element and the element is a column of `df`, that column is the series and the dict key is the column name. `channels` is ignored. `spectrum("1_freq", channels=[2])` stores `ps["1_freq"]` only.

Otherwise each token must be one of these whole strings:

| Token | Series | Key |
|-------|--------|-----|
| `phase`, `p` | `{n}_phase` | `{n}_phase` |
| `frequency`, `freq`, `f` | `{n}_freq` | `{n}_freq` |
| `frequency2phase`, `freq2phase`, `f2p` | `{n}_freq2phase` | `{n}_freq2phase` |

A token that is not in the table and is not an exact column name adds no entry. `spectrum("not-a-quantity")` leaves `ps` unchanged. `freq2phase` does not also select `phase`; the check is list membership, not a substring.

`channels` is a 1-based channel number or a sequence of them. Omit it, or pass an empty list, to use every channel. Numbers outside `1 .. nchan` are dropped. If none remain, the method raises `ValueError`: `A channel specified (<the value you passed>) is not present.` Channel `0` does that. Within a channel the keys are written in the order frequency, phase, then freq2phase, and channels run in ascending order.

`spectrum(["1_freq", "phase"], channels=[2])` does not take the single-column path, because the list is longer than one. It stores `2_phase` only.

After `prefix` has renamed the columns, the tokens above still look up `1_phase` and the other unprefixed names, and pandas raises `KeyError`. Pass the prefixed column as the single `which` string if you want a spectrum of a renamed column. Constructor `spectrums=` runs before the rename, so those keys are unprefixed while `df.columns` carry the prefix.

```python
from mokutools.phasemeter import MokuPhasemeterObject

data = MokuPhasemeterObject("tests/MokuPhasemeterData_MokuProTest.csv.zip")
data.spectrum(["phase", "frequency"], channels=1)
phase = data.ps["1_phase"]
freq = data.ps["1_freq"]
```

On this file both results have 189 frequency bins, and `data.spectrum(...)` returns `None`. `2_phase` is absent because channel 2 was not requested.

## Worked load of a short file

This CSV is enough for the loader. It is the layout the sample file uses, with one channel and four samples. The same text was written to disk and passed to `MokuPhasemeterObject`.

```python
from pathlib import Path
from mokutools.phasemeter import MokuPhasemeterObject

path = Path("meas.csv")
path.write_text(
    "% Moku:Pro Phasemeter\n"
    "% Acquisition rate: 10.0 Hz\n"
    "% Acquired 2024-01-01 12:00:00\n"
    "% Time (s), Input 1 Set Frequency (Hz), Input 1 Frequency (Hz), "
    "Input 1 Phase (cyc), Input 1 I (V), Input 1 Q (V)\n"
    "0.0, 100.0, 100.1, 0.00, 0.1, 0.0\n"
    "0.1, 100.0, 99.9, 0.01, 0.1, 0.01\n"
    "0.2, 100.0, 100.0, 0.02, 0.1, -0.01\n"
    "0.3, 100.0, 100.2, 0.03, 0.1, 0.02\n"
)
data = MokuPhasemeterObject(str(path))
```

`fs` is `10.0`, `date` is `2024-01-01 12:00:00`, `nchan` is 1, and `1_phase` at the first sample is `0.0`.

## Key files

- `mokutools/phasemeter.py` — the class, `parse_header`, `mat_to_csv`
- `tests/test_phasemeter.py` — load, slice, prefix, and spectrum keys
- `tests/MokuPhasemeterData_MokuProTest.csv.zip` — the Moku:Pro recording used above
- `notebooks/0.3_phasemeter.ipynb`
