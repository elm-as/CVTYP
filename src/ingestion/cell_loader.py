"""Read the Covertype archive, check the one-hot blocks, decode area and soil, and audit area by cover type."""

from __future__ import annotations

import gzip
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.cvtyp_config import AREAS, CONTINUOUS, COVER_TYPES, DATA_MEMBER, EXPECTED_ROWS, N_SOILS, SOURCE_URL, TARGET
from src.core.cvtyp_contracts import CellRecords, CvtypDataError

AREA_COLUMNS: tuple[str, ...] = tuple(f"area_{i}" for i in range(len(AREAS)))
SOIL_COLUMNS: tuple[str, ...] = tuple(f"soil_{i + 1}" for i in range(N_SOILS))


def ensure_archive(archive_path: Path) -> Path:
    """Download the UCI archive once if it is not on disk."""
    if archive_path.exists():
        return archive_path
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SOURCE_URL, archive_path)
    return archive_path


def read_cells(archive_path: Path) -> pd.DataFrame:
    """The 55 headerless columns with names."""
    with zipfile.ZipFile(ensure_archive(archive_path)) as archive, archive.open(DATA_MEMBER) as member:
        frame = pd.read_csv(gzip.open(member), header=None)
    frame.columns = [*CONTINUOUS, *AREA_COLUMNS, *SOIL_COLUMNS, TARGET]
    if len(frame) != EXPECTED_ROWS:
        raise CvtypDataError(f"Expected {EXPECTED_ROWS} rows, got {len(frame)}")
    return frame


def decode_one_hot(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Index of the single active column; raise if a row has zero or several."""
    block = frame[list(columns)].to_numpy()
    if not (block.sum(axis=1) == 1).all():
        raise CvtypDataError(f"Rows without exactly one active column in {columns[0]}..")
    return pd.Series(block.argmax(axis=1), index=frame.index)


def load_cell_records(archive_path: Path) -> CellRecords:
    """Inputs = continuous columns + soil code; the area is kept apart to define the spatial hold-out."""
    frame = read_cells(archive_path)
    area = decode_one_hot(frame, AREA_COLUMNS).map(dict(enumerate(AREAS)))
    soil = decode_one_hot(frame, SOIL_COLUMNS) + 1
    features = frame[list(CONTINUOUS)].assign(soil=soil.astype("category"))
    target = frame[TARGET]
    crosstab = pd.crosstab(area, target.map(COVER_TYPES)).reindex(index=list(AREAS), columns=list(COVER_TYPES.values()))
    audit = {"cells": len(frame), "duplicate_rows": int(frame.duplicated().sum()),
             "soil_types_used": int(soil.nunique()),
             "classes_present_in_one_area_only": [c for c in crosstab.columns if (crosstab[c] > 0).sum() == 1],
             "benchmark_first_rows_balanced": bool(np.all(target.iloc[:15120].value_counts() == 2160))}
    return CellRecords(features=features, target=target, area=area, audit=audit,
                       area_class_df=crosstab.fillna(0).astype(int).reset_index(names="area"))
