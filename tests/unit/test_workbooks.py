"""The Excel files of the fixed income notebooks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fixed_income_research.data import workbooks

TABLE = pd.DataFrame({"weight": [0.4, 0.6]}, index=pd.Index(["A", "B"], name="bond"))


def test_row_labels_are_written_unless_they_are_only_row_numbers(tmp_path: Path) -> None:
    path = workbooks.save_workbook(
        tmp_path / "x.xlsx", {"Held": TABLE, "Settings": TABLE.reset_index()}, unlabelled=("Settings",)
    )
    assert path == tmp_path / "x.xlsx"
    held, settings = pd.read_excel(path, sheet_name="Held"), pd.read_excel(path, sheet_name="Settings")
    assert list(held.columns) == list(settings.columns) == ["bond", "weight"]


def test_a_workbook_open_in_excel_is_left_and_a_copy_written_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_in_excel, write = tmp_path / "x.xlsx", workbooks._write

    def refuses(path: Path, *args: object) -> None:
        if path == open_in_excel:
            raise PermissionError(path)
        write(path, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(workbooks, "_write", refuses)
    path = workbooks.save_workbook(open_in_excel, {"Held": TABLE})
    assert path != open_in_excel and path.parent == tmp_path and path.name.startswith("x_")
    assert path.exists() and not open_in_excel.exists()
