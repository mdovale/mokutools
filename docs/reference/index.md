# mokutools reference

These notes describe the functions a caller imports, the phasemeter table those functions read, and the HTTP calls they make to a Moku SSD. Behavior below was checked against `mokutools/` and `tests/`. Where a docstring and the code disagree, the code is what is written here.

## Goal

Give a reader enough to load a phasemeter file, compute a phase or frequency spectrum, and move files on a device, without opening the source.

## Scope

In:

- `MokuPhasemeterObject`, `parse_header`, and `mat_to_csv`
- the SSD calls `list_files`, `download`, `upload`, and `delete`
- CSV, zip, tar, gzip, 7z, MATLAB, and `.li` detection
- the `moku` command and the notebook widgets
- the deprecated names in `mokutools.filetools`

Out:

- `_extract_moku_header_and_data` and `_mat_members_in_zip`
- instrument modes other than the phasemeter table this package parses
- SpecKit's spectral estimator, beyond the series mokutools hands it and the `SpectrumResult` fields `f`, `psd`, `asd`, and `fs`

`import mokutools` exports `__version__` only. Import the submodules below. `mokutools.filetools` re-exports the I/O functions for old scripts and emits `DeprecationWarning` on the four legacy wrappers.

## Key files

| Area | Note | Module |
|------|------|--------|
| Load a recording, derive phase, estimate spectra | [phasemeter.md](phasemeter.md) | `mokutools/phasemeter.py` |
| CSV layout, MATLAB `moku` files, archives, `.li` | [file-formats.md](file-formats.md) | `mokutools/phasemeter.py`, `mokutools/moku_io/core.py` |
| List, download, upload, delete on the SSD | [device-files.md](device-files.md) | `mokutools/moku_io/core.py` |
| `moku` command and prompts | [command-line.md](command-line.md) | `mokutools/moku_io/cli.py` |
| Jupyter widgets | [notebooks.md](notebooks.md) | `mokutools/moku_io/notebook.py` |
| Old names | [filetools.md](filetools.md) | `mokutools/filetools.py` |

## Related docs

`README.md` is the short overview. `notebooks/0.0_quickstart.ipynb`, `notebooks/0.1_cli.ipynb`, `notebooks/0.2_notebooks.ipynb`, and `notebooks/0.3_phasemeter.ipynb` walk through the same calls. `examples/example_moku_io_cli.py` calls the deprecated CLI aliases against a device address.
