# File formats

Phasemeter recordings arrive as CSV text, often inside a zip, as a MATLAB file with a variable named `moku`, or as a Liquid Instruments `.li` binary. `MokuPhasemeterObject` accepts all four. The functions on this page are the pieces it uses, and they can be called on their own.

```python
from mokutools.phasemeter import parse_header, mat_to_csv, DELIMITER
from mokutools.moku_io import (
    parse_csv_file,
    is_mat_file,
    is_zip_with_single_mat,
    extract_mat_from_zip,
    resolve_mat_path,
    is_li_file,
    read_lines,
    get_columns_with_nans,
)
```

`DELIMITER` is the two-character string `', '`.

## Goal

Say which bytes and columns the parsers accept, what they return, and which errors they raise.

## Scope

In: the phasemeter CSV preamble, `parse_header`, `parse_csv_file`, MATLAB and zip detection, `mat_to_csv`, the `.li` byte check, `read_lines`, and `get_columns_with_nans`.

Out: how those columns become spectra ([phasemeter.md](phasemeter.md)).

## Phasemeter CSV

Header lines are any line whose first character is one of `# % ! @ ; & * /`. The instrument preamble uses `%`. A Moku:Pro phasemeter file in this repository starts like this:

```text
% Moku:Pro Phasemeter
% Input 1, AC coupling, 1 MOhm impedance, 400 mVpp range, ...
% Acquisition rate: 3.7252902985e+01 Hz
% Acquired 2024-05-14 T 15:22:57 +0200
% Time (s), Input 1 Set Frequency (Hz), Input 1 Frequency (Hz), Input 1 Phase (cyc), Input 1 I (V), Input 1 Q (V), ...
```

Data rows follow, separated by `', '`. The title line is a `%` comment. The loader ignores its words and names columns by position: time, then for each channel set frequency (Hz), measured frequency (Hz), phase (cycles), I (V), and Q (V). Five numeric columns make one channel. A remainder after that division is not another channel. The sample file's preamble mentions Input 3 and Input 4, and its table has two channels (11 columns).

`parse_csv_file` on that zip, with `delimiter=', '` and `header_only=True`, returns 11 columns, `num_rows=None`, and 14 header lines. The full scan returns `num_rows=10000` (14 header lines plus 9986 data lines).

## parse_header

```python
parse_header(
    file_header,
    row_fs=None,
    row_t0=None,
    fs_hint="rate",
    t0_hint="Acquired",
    logger=None,
)
```

`file_header` is a list of preamble lines. The function returns `(fs, date)`.

`fs` is a float in Hz. The rate line is split on `': '`, and the first token of the remainder is passed to `float`. `Acquisition rate: 3.7252902985e+01 Hz` becomes `37.252902985`. `row_fs` is a 1-based index into `file_header` tried before the hint. A bad row logs a warning and the hint search runs. The hint matches if `fs_hint` occurs anywhere in the line. The default `"rate"` matches `Acquisition rate`. No match leaves `fs` as `None`. The function does not raise.

`date` is a `pandas.Timestamp` or `None`. `row_t0` is a 1-based index tried first. The hint search looks for `t0_hint` (default `"Acquired"`) and parses the text after `'% ' + t0_hint + ' '`. The sample line `% Acquired 2024-05-14 T 15:22:57 +0200` becomes `2024-05-14 15:22:57+02:00`. A line the timestamp parser cannot read is skipped. A missing date stays `None`.

```python
from mokutools.phasemeter import parse_header

header = [
    "% Acquisition rate: 1000.0 Hz",
    "% Acquired 2024-01-01 12:00:00",
]
fs, date = parse_header(header)
```

`fs` is `1000.0` and `date` is `2024-01-01 12:00:00`. The same call with `row_fs=1` and `row_t0=2` returns those values. An empty list returns `(None, None)`.

## parse_csv_file

```python
parse_csv_file(filename, delimiter=None, logger=None, header_only=False)
```

Returns `(num_cols, num_rows, num_header_rows, header)`.

`header` is the list of leading lines that start with a header character, as read from the file (the line ending is still there). `num_header_rows` is `len(header)`. `num_cols` is the number of fields on the first non-empty data line, split on the delimiter. `num_rows` counts every line read, header and data. `header_only=True` returns as soon as the first data line has set `num_cols`, and `num_rows` is `None`.

`delimiter=None` sniffs up to five data lines with `csv.Sniffer` and falls back to `','` if the sniffer raises `csv.Error`. A delimiter you pass is used as the split string and the sniffer is skipped.

The path is opened in this order:

1. Zip magic: the first name in `namelist()`.
2. Tar magic: the first member.
3. A path that ends in `.gz`: the gzip stream.
4. A path that ends in `.7z`: the first name from `getnames()`, extracted to a temporary directory.
5. Otherwise UTF-8 text.

An earlier match wins. Only that first member is parsed.

No header line raises `ValueError`: `No header lines detected. Ensure the file format is correct.` No non-empty data line raises `ValueError`: `No valid data lines found to determine column count.`

```python
from mokutools.moku_io import parse_csv_file

ncols, nrows, nheader, header = parse_csv_file(
    "tests/MokuPhasemeterData_MokuProTest.csv.zip",
    delimiter=", ",
    header_only=True,
)
```

This returns `ncols == 11`, `nrows is None`, and `nheader == 14`.

## MATLAB `.mat` and a zip of one `.mat`

`is_mat_file(path)` is true when `scipy.io.whosmat` can read the path, and also when the path is a zip that contains exactly one `.mat` member and that member passes `whosmat`. Anything else, including a missing path, returns `False`. Checking a mat zip extracts that member under a temporary directory named with the prefix `mokutools_mat_`. The extracted file is left there.

`is_zip_with_single_mat(path)` is true only for a zip with exactly one non-directory member whose name ends in `.mat`, compared case-insensitively. The sample CSV zip returns `False`. A plain text file returns `False`.

`extract_mat_from_zip(zip_path, out_dir=None)` writes that single member. `out_dir=None` creates the temporary directory. The output name is the member's basename, so `subdir/meas.mat` is written as `out_dir/meas.mat`. A path that is not a zip, or a zip with any other count of `.mat` members, raises `ValueError`. The message for a bad count is `Expected exactly one .mat file in zip, found <n>: <names>`.

`resolve_mat_path(file_path, out_dir=None)` returns a path `whosmat` can read, or `None`. A plain `.mat` is returned unchanged. A single-mat zip is extracted first. A failed `whosmat` on the extract returns `None`.

## mat_to_csv

```python
mat_to_csv(mat_file, out_file=None)
```

`mat_file` is a `.mat` path or a zip with one `.mat`. The return value is the CSV path that was written. `out_file=None` uses the extracted `.mat` stem with `.csv` beside it. For a zip, that stem is in the temporary extract directory, not next to the zip.

The file must contain a variable `moku`. The converter looks through `moku[0, 0]` for a character array (the preamble) and a numeric array with `ndim >= 2` (one row per sample). If that pair is missing, it tries `moku[0][0][0][0]` for the header and `moku[0][0][1]` for the data. Failure raises `ValueError`: `Could not parse Moku phasemeter .mat structure in 'moku' variable`. A path that is neither a `.mat` nor a single-mat zip raises `ValueError`: `Not a MATLAB .mat file or zip with a single .mat member: <path>`.

The preamble string is written with its last two characters removed, then trailing whitespace stripped, then a newline. A preamble that ends in `)\n` loses the `)`. The column-title line still starts with `%`, so `parse_csv_file` still treats it as a header. Each data value is formatted with fourteen digits after the decimal and joined with `', '`.

`MokuPhasemeterObject` on a `.mat` calls this function, reads the CSV, and then deletes that CSV unless `archive_file=True`. With `archive_file=True` the CSV is stored in `<name>.csv.zip` and the plain CSV is removed. `delete_original=True` also removes the source `.mat`.

## Liquid Instruments `.li`

`is_li_file(path)` reads the first 8 bytes and returns true when they start with the ASCII bytes `LI`. A short read, a missing file, or any other exception returns `False`. The CSV sample zip returns `False`.

`MokuPhasemeterObject` uses that test, then `mokucli convert <path> --format=csv`. `download(..., convert=True)` refuses to start if `mokucli` is not on `PATH`, and raises `ValueError` with the install URL `https://liquidinstruments.com/software/utilities/`. The class does not do that check first; a missing `mokucli` surfaces as `FileNotFoundError` from `subprocess.run`.

## read_lines

```python
read_lines(filename, num_lines)
```

Returns up to `num_lines` lines with surrounding whitespace removed. A shorter file returns the lines it has. An empty file returns `[]`. A missing path raises `FileNotFoundError`.

## get_columns_with_nans

```python
get_columns_with_nans(df)
```

Returns a dict of column name to `df.columns.get_loc(column)` for every column that contains a NA. Columns without NAs are omitted. An empty frame returns `{}`. For a frame with unique column names, the values are integer positions, starting at 0.

```python
import pandas as pd
import numpy as np
from mokutools.moku_io import get_columns_with_nans

found = get_columns_with_nans(pd.DataFrame({"a": [1, np.nan], "b": [1, 2]}))
```

`found` is `{"a": 0}`.

## Key files

- `mokutools/phasemeter.py` — `parse_header`, `mat_to_csv`, `DELIMITER`
- `mokutools/moku_io/core.py` — `parse_csv_file` and the path checks
- `tests/test_phasemeter.py` — header rows, including a missing rate or date
- `tests/test_moku_io.py` — zip, tar, gzip, 7z, and the single-mat zip
- `tests/conftest.py` — how the tests build a `moku` array from the CSV fixture
