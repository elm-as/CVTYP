"""Unit tests for CVTYP: one-hot decoding, split masks, area hold-out bookkeeping and the real archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.cvtyp_config import ARCHIVE_NAME
from src.core.cvtyp_contracts import CellRecords, CvtypDataError
from src.evaluation import cover_evaluation
from src.evaluation.cover_evaluation import leave_area_out, random_split_mask
from src.ingestion.cell_loader import decode_one_hot, load_cell_records

ARCHIVE = Path(__file__).resolve().parent.parent / "data" / "raw" / ARCHIVE_NAME


def test_one_hot_decoding_and_rejection() -> None:
    frame = pd.DataFrame({"a": [1, 0], "b": [0, 1]})
    assert decode_one_hot(frame, ("a", "b")).tolist() == [0, 1]
    with pytest.raises(CvtypDataError):
        decode_one_hot(pd.DataFrame({"a": [1, 1], "b": [0, 1]}), ("a", "b"))


def test_random_split_holds_out_a_fifth() -> None:
    mask = random_split_mask(1000)
    assert mask.sum() == 200


def test_leave_area_out_counts_unseen_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cover_evaluation, "fit_predict", lambda train, test, settings: np.full(len(test), 1))
    records = CellRecords(features=pd.DataFrame({"x": range(6)}), target=pd.Series([1, 1, 2, 1, 4, 4]),
                          area=pd.Series(["A", "A", "A", "B", "B", "B"]), audit={}, area_class_df=pd.DataFrame())
    row = leave_area_out(records, "B", None)
    assert row["cells_of_unseen_class_pct"] == pytest.approx(66.7) and row["accuracy_pct"] == pytest.approx(33.3)


@pytest.mark.skipif(not ARCHIVE.exists(), reason="archive not downloaded")
def test_real_archive() -> None:
    records = load_cell_records(ARCHIVE)
    assert len(records.target) == 581012 and records.audit["duplicate_rows"] == 0
    assert "Cottonwood/Willow" in records.audit["classes_present_in_one_area_only"]
