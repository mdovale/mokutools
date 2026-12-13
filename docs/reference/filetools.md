# Legacy filetools

`mokutools.filetools` keeps import paths from before `mokutools.moku_io`. New code should import `mokutools.moku_io` and `mokutools.moku_io.cli`.

The module docstring calls `core.py` free of interactive I/O. The deprecated `delete_files` wrapper does not follow that: it opens the notebook widget.

## Names that are the current functions

These are the same objects as in `mokutools.moku_io` and `mokutools.moku_io.cli`. They do not warn. Their arguments are documented on the linked pages.

| Name in `filetools` | Defined in |
|---------------------|------------|
| `list_files`, `download`, `upload`, `delete` | [device-files.md](device-files.md) |
| `parse_csv_file`, `is_mat_file`, `is_zip_with_single_mat`, `extract_mat_from_zip`, `resolve_mat_path`, `is_li_file`, `read_lines`, `get_columns_with_nans` | [file-formats.md](file-formats.md) |
| `print_menu`, `pick_two_files`, `pick_file` | [command-line.md](command-line.md) |
| `select_file_widget` | [notebooks.md](notebooks.md) |

`SERVER_URL` is the string `http://10.128.100.198/api/ssd`. `DATA_DIR` is `./data`. No function in the package reads them. Device URLs are built from the `ip` argument.

## get_file_list

```python
get_file_list(ip, filter=None)
```

Emits `DeprecationWarning` (`get_file_list is deprecated. Use mokutools.moku_io.core.list_files instead.`) and returns `list_files(ip, filters=filter)`. The wrapper argument is named `filter`. It is passed to `list_files` as `filters`. Matching is the same case-insensitive AND of substrings.

## download_files

```python
download_files(
    ip,
    file_names=None,
    date=None,
    convert=True,
    archive=True,
    output_path=None,
    remove_from_server=False,
)
```

Emits `DeprecationWarning` and calls `download`. `file_names` is passed as `patterns`. The return value is always `None`. Processed names are printed as `Finished processing: <name>`. No match prints `No matching files found.`

A `ValueError` whose message contains `mokucli not found` is printed with the Liquid Instruments utilities URL and is not raised. That happens when `convert=True` and `mokucli` is missing; `list_files` is not called. Any other `ValueError`, including a missing `file_names` and `date`, is raised. Any other exception is printed and swallowed.

## upload_files

```python
upload_files(ip, files)
```

Emits `DeprecationWarning`, calls `upload`, and returns `None`. `True` prints `Uploaded: <basename>`. `False` prints `Failed to upload: <basename>`. A missing local file comes back as `False` and is printed as a failed upload. Other exceptions are printed.

## delete_files

```python
delete_files(ip, file_names=None, delete_all=False)
```

Emits `DeprecationWarning` and calls `delete_files_widget`. The warning points at `mokutools.moku_io.notebook.delete_files_widget` and `mokutools.moku_io.cli.delete_cli`. `delete_cli` itself warns and calls `rm`. The widget lists names and waits for the Yes button before deleting. See [notebooks.md](notebooks.md).

## Key files

- `mokutools/filetools.py`
- `tests/test_filetools.py` — `get_file_list` and `download_files`, with deprecation warnings filtered
