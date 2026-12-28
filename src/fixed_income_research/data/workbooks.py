"""The Excel files the fixed income notebooks leave for the desk."""

from __future__ import annotations

import datetime as dt
from collections.abc import Container, Mapping
from pathlib import Path

import pandas as pd


def save_workbook(path: Path, sheets: Mapping[str, pd.DataFrame], *, unlabelled: Container[str] = ()) -> Path:
    """``sheets`` (name -> table) as one workbook at ``path``; answers where it was written.

    The sheets named in ``unlabelled`` are written without their row labels, which are only row numbers. A workbook
    open in Excel cannot be replaced, so the new one is then written beside it, the time added to its name.
    """
    try:
        _write(path, sheets, unlabelled)
    except PermissionError:
        path = path.with_name(f"{path.stem}_{dt.datetime.now():%H%M%S}{path.suffix}")
        print("(the workbook was open - wrote a timestamped copy instead)")
        _write(path, sheets, unlabelled)
    return path


def _write(path: Path, sheets: Mapping[str, pd.DataFrame], unlabelled: Container[str]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as workbook:
        for name, table in sheets.items():
            table.to_excel(workbook, sheet_name=name, index=name not in unlabelled)
