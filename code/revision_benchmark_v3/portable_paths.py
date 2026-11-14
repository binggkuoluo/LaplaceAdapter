"""Explicit relocation of archived inputs, without changing their SHA checks."""
import os
from pathlib import Path


def records_root(default):
    value = os.environ.get('LAPLACE_RECORDS_ROOT')
    if value is None:
        return Path(default)
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError('LAPLACE_RECORDS_ROOT does not exist: ' + str(path))
    return path


def asset_path(variable, default):
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else Path(default)
