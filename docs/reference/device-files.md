# Device files

`mokutools.moku_io` talks to the SSD HTTP API on a Moku:Lab or Moku:Pro. These four functions return data or raise. They do not prompt.

```python
from mokutools.moku_io import list_files, download, upload, delete
```

The same objects are re-exported from `mokutools.filetools`. Prompts and the `moku` command are in [command-line.md](command-line.md). Widgets are in [notebooks.md](notebooks.md).

## Goal

List, download, upload, and delete files on the device from a script.

## Scope

In: the four functions and the URLs they call.

Out: phasemeter parsing after a file is on disk ([phasemeter.md](phasemeter.md)). `MokuPhasemeterObject(..., ip=...)` uses `list_files` and `download` and then loads the local file.

The calls below need a Moku on the network. They were not run against a device for these pages. The tests mock `requests`. The one call that was run is `upload` of a path that does not exist, which returns before any HTTP request.

There is no timeout argument. `requests` uses its default, which waits indefinitely.

## list_files

```python
list_files(ip, filters=None)
```

`GET http://<ip>/api/ssd/list`. The JSON object is read and `data` is returned as a list of filename strings. A missing `data` field returns `[]`. A failed status raises `requests.HTTPError`.

`filters` is a list of substrings. A name is kept only when every substring occurs in it, compared in lower case. `list_files(ip, filters=["test", "file"])` keeps names that contain both `test` and `file`. `None` or an empty list returns the full list. The order is the order of `data`.

## download

```python
download(
    ip,
    patterns=None,
    date=None,
    convert=True,
    archive=True,
    output_path=None,
    remove_from_server=False,
)
```

Returns the device filenames that were processed. An empty match returns `[]`.

You must pass `patterns` or `date`. Otherwise the function raises `ValueError` with this message:

```text
You must provide either `patterns` or `date`.
```

When `patterns` is a non-empty string or list, `date` is ignored. A string is treated as a one-element list. A device name matches if any pattern is a substring, case-sensitive. `date` is a regular expression searched against each name. The tests use `YYYYMMDD`, and the search is unanchored, so the string can sit inside a longer name.

`convert=True` requires `mokucli` on `PATH` before any file is fetched. If it is missing, the function raises `ValueError`: `mokucli not found. Please install it from: https://liquidinstruments.com/software/utilities/`. `convert=False` does not look for `mokucli`.

Each match is downloaded with `GET http://<ip>/api/ssd/download/<filename>` in 8192-byte chunks. The bytes are written in the current working directory under the device filename. Then:

- `convert=True` runs `mokucli convert <filename> --format=csv`. The CSV name is the device name with every `.li` replaced by `.csv` (case-sensitive). `archive=True` writes `<csv>.zip` in `output_path` (default: the current directory), puts the CSV inside it, and deletes the CSV. `archive=False` moves the CSV to `output_path`. The downloaded file is then deleted.
- `convert=False` moves the downloaded file to `output_path`. `archive` has no effect.

A non-zero `mokucli` raises `subprocess.CalledProcessError`. A failed GET or DELETE raises `requests.HTTPError`. `output_path` is created if needed.

`remove_from_server=True` sends `DELETE http://<ip>/api/ssd/delete/<filename>` after the local file is in place. The device name is appended to the returned list only after that DELETE succeeds.

The returned names are the names on the device, not the local CSV or zip paths.

```python
from mokutools.moku_io import download

saved = download(
    ip="10.0.0.1",
    patterns=["measurement"],
    convert=True,
    archive=True,
    output_path="./downloads",
)
```

This expects a device at `10.0.0.1` and `mokucli` installed. It was not run here.

## upload

```python
upload(ip, paths)
```

`paths` is a local path or a list of them. The return value maps each basename to `True` or `False`.

A path that is not a file is recorded as `False` and is not sent. This was run:

```python
from mokutools.moku_io import upload

upload("10.0.0.1", "/nonexistent/file.txt")
```

The result is `{"file.txt": False}`.

A real file is sent as the body of `POST http://<ip>/api/ssd/upload/<basename>`. `raise_for_status()` runs first, so an HTTP error raises `requests.HTTPError`. The mapped value is then `True` only when the status code is 200. The function does not check whether that name already exists on the device.

## delete

```python
delete(ip, patterns=None, delete_all=False, confirm=False)
```

Returns the device filenames that were deleted.

`delete_all=True` selects every name from `list_files`. Otherwise `patterns` works like `download`: a string or a list, substring, case-sensitive, any pattern matches. Passing neither raises `ValueError` with this message:

```text
Must specify `patterns` or set `delete_all=True`.
```

No matching names returns `[]` without asking for `confirm`. If names would be deleted and `confirm` is false, the function raises `ValueError` and deletes nothing. The message starts with `Deletion requires confirmation` and includes the name list. `confirm=True` sends `DELETE http://<ip>/api/ssd/delete/<filename>` for each name. A failed status raises `requests.HTTPError`.

```python
from mokutools.moku_io import delete

delete("10.0.0.1", patterns="temp", confirm=True)
```

This deletes every remote name containing `temp`. It was not run here. The shell command asks first unless you pass `--yes`; see [command-line.md](command-line.md).

## Key files

- `mokutools/moku_io/core.py`
- `mokutools/moku_io/__init__.py` — the export list
- `tests/test_moku_io.py` — mocked HTTP for list, download, upload, and delete
