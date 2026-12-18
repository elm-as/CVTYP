"""Contracts and exceptions for CVTYP."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class CvtypDataError(ValueError):
    """Raised when the archive is missing or a one-hot block is inconsistent."""


@dataclass(frozen=True)
class CellRecords:
    """Model inputs, cover type and wilderness area of each 30 m cell, with the audit."""

    features: pd.DataFrame
    target: pd.Series
    area: pd.Series
    audit: dict
    area_class_df: pd.DataFrame


@dataclass(frozen=True)
class CvtypEvaluationReport:
    """Scores per split, leave-one-area-out details and the nearest-neighbour check."""

    split_df: pd.DataFrame
    area_df: pd.DataFrame
    neighbour_df: pd.DataFrame
