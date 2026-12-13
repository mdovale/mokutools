# Command line

The `moku` command is the Typer app in `mokutools.moku_io.cli`. The project entry point is `moku = mokutools.moku_io.cli:app`. The same app runs as:

```bash
python -m mokutools.moku_io.cli --help
```

```text
moku ls   List files on the device.
moku dl   Download files from the device.
moku up   Upload files to the device.
moku rm   Delete files from the device.
```

With no subcommand, Typer prints help and exits 2 (`no_args_is_help=True`). Errors in the commands print to stderr and raise `typer.Exit(1)`.

The HTTP behavior is [device-files.md](device-files.md). The examples there were not run against a device. The help text below is the text Typer prints.

## moku ls

```bash
moku ls IP
```

Prints one name per line from `list_files(ip)`. An empty list prints `No files found on device <ip>` and exits 0. A connection error exits 1.

## moku dl

```bash
moku dl IP --pattern SUBSTRING [--pattern SUBSTRING ...]
moku dl IP --date YYYYMMDD
```

| Option | Default | Effect |
|--------|---------|--------|
| `--pattern`, `-p` | none | Repeatable substring, passed as `patterns` |
| `--date` | none | Passed through to `download` |
| `--convert` / `--no-convert` | convert | `.li` to CSV via `mokucli` |
| `--archive` / `--no-archive` | archive | Zip the CSV when converting |
| `--output-path`, `-o` | none | Directory for the finished file |
| `--rm` | off | `remove_from_server=True` |
| `--interactive` | off | Call the `dl()` printer instead of `download` |

Without `--pattern` and without `--date`, the command exits 1 with `Must provide --pattern or --date`, unless `--interactive` is set. `--interactive` calls `dl()`, which calls `download` and prints either `No matching files found.` or `Finished processing: <name>` for each device name. The numbered menus are `pick_file` and `pick_two_files`, described below. A `ValueError`, including a missing `mokucli`, is printed and does not propagate.

## moku up

```bash
moku up IP FILE [FILE ...]
```

Each `FILE` is a local path. Success prints `Uploaded: <basename>`. A basename that `upload` maps to `False` is printed as `Failed to upload: <basename>`. `--interactive` calls `up()` instead, which prints the same lines and swallows exceptions.

## moku rm

```bash
moku rm IP --pattern SUBSTRING
moku rm IP --all --yes
```

| Option | Default | Effect |
|--------|---------|--------|
| `--pattern`, `-p` | none | Repeatable substring |
| `--all` | off | Delete every file |
| `--yes`, `-y` | off | Skip the question |
| `--interactive` / `--no-interactive` | interactive | Ask on stdin |

The default path calls `rm()`, which lists the names and reads `Are you sure you want to delete these files? (yes/no):`. `yes` and `y` call `delete(..., confirm=True)`. Anything else prints `Deletion cancelled.` and does not delete. `--yes` or `--no-interactive` skips the question and calls `delete(..., confirm=True)` directly. Neither `--pattern` nor `--all` exits 1 with `Must provide --pattern or --all` on that direct path. `rm()` prints the same requirement instead of exiting 1.

## Python wrappers

`dl`, `up`, and `rm` are the printers used by `--interactive` (and by `rm` in the default shell path). They return `None`.

```python
from mokutools.moku_io.cli import dl, up, rm

dl(
    ip="10.0.0.1",
    file_names=["measurement"],
    convert=True,
    archive=True,
    output_path="./downloads",
)
up(ip="10.0.0.1", files=["local_file.csv"])
rm(ip="10.0.0.1", file_names=["temp"])
```

`dl` arguments are `ip`, `file_names=None`, `date=None`, `convert=True`, `archive=True`, `output_path=None`, `remove_from_server=False`. `file_names` is passed as `patterns`. `up` takes `ip` and `files`. `rm` takes `ip`, `file_names=None`, and `delete_all=False`, lists matches, and prompts. These three were not run against a device.

`download_cli`, `upload_cli`, and `delete_cli` call `dl`, `up`, and `rm` and emit `DeprecationWarning`. The warning text says to use `dl`, `up`, or `rm`.

## Menus

These three functions only print and read stdin. The `moku` subcommands do not call them.

`print_menu(files)` prints `Choose two CSV files for processing (Master device first):`, then `1. <name>`, and `Q. Quit`.

`pick_file(files)` reads `Enter the number of the file to download (Q to quit):` until the answer is `Q` (returns `None`) or a number in range (returns that filename). Any other text asks again.

`pick_two_files(files)` reads `E.g., enter 1 2 if file #1 is Master and file #2 is Slave (Q to quit):`. `Q` returns `('Q', None)`. Two in-range numbers return `('F', [first_name, second_name])` in the order typed. Anything else asks again.

## Key files

- `mokutools/moku_io/cli.py`
- `tests/test_cli.py` — help text and mocked `ls`, `dl`, `up`, and `rm`
- `examples/example_moku_io_cli.py` — calls the deprecated aliases
