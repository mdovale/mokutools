# Notebooks

`mokutools.moku_io.notebook` builds ipywidgets around the same SSD calls as [device-files.md](device-files.md). Import them in a notebook:

```python
from mokutools.moku_io.notebook import (
    select_file_widget,
    download_files_widget,
    upload_files_widget,
    delete_files_widget,
)
```

`select_file_widget` only needs a list of names. The other three open HTTP connections and were not run against a device.

## select_file_widget

```python
select_file_widget(files)
```

`files` is a list of strings. The function builds an `ipywidgets.Dropdown` with those options, description `Select file:`, and width `100%`, displays it, and returns the widget. Read `widget.value` after the selection changes. The first name is the initial value.

```python
from mokutools.moku_io.notebook import select_file_widget

widget = select_file_widget(["a.li", "b.li"])
widget.value  # 'a.li' until the dropdown changes
```

This was run outside Jupyter. IPython printed the dropdown, and `value` was `'a.li'`.

A device listing is the usual source of names:

```python
from mokutools.moku_io import list_files
from mokutools.moku_io.notebook import select_file_widget

widget = select_file_widget(list_files("10.0.0.1"))
```

`list_files` needs a Moku. That second call was not run here.

## download_files_widget

```python
download_files_widget(
    ip,
    file_names=None,
    date=None,
    convert=True,
    archive=True,
    output_path=None,
    remove_from_server=False,
)
```

The download starts immediately, not from a button. `file_names` is passed to `download` as `patterns`. Results are printed into an `ipywidgets.Output`, which is returned: `Finished processing: <name>`, or `No matching files found.` A `ValueError` or any other exception is printed in that output and is not re-raised. See `download` for matching rules, `mokucli`, and where the file lands.

## upload_files_widget

```python
upload_files_widget(ip, files)
```

`files` is a path or a list of paths. The upload runs immediately. The returned `Output` shows `Uploaded: <basename>` or `Failed to upload: <basename>`. Exceptions are printed there.

## delete_files_widget

```python
delete_files_widget(ip, file_names=None, delete_all=False)
```

Returns `None`. It lists matches the way `delete` does. With no `file_names` and `delete_all=False`, it prints `Must specify file_names or set delete_all=True.` and returns. No matches prints `No matching files found for deletion.` Otherwise it prints the names and displays two buttons, `No, cancel` and `Yes, delete`. `Yes, delete` calls `delete(..., confirm=True)`. Cancel prints `Deletion cancelled.`

`mokutools.filetools.delete_files` calls this widget. New code can call `delete_files_widget` or `delete` directly.

## Key files

- `mokutools/moku_io/notebook.py`
- `notebooks/0.2_notebooks.ipynb`
