"""Random split vs the 15,120-row benchmark vs leave-one-area-out, and how close test cells are to training cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from src.core.cvtyp_config import AREAS, BENCHMARK_TRAIN_ROWS, NEIGHBOUR_SAMPLE, RANDOM_TEST_SHARE, ModelConfig
from src.core.cvtyp_contracts import CellRecords, CvtypEvaluationReport
from src.modeling.cover_models import fit_predict, nearest_neighbour_predict


def _accuracy(actual: pd.Series, predicted: np.ndarray) -> float:
    """Accuracy in percent."""
    return round(100 * float(np.mean(actual.to_numpy() == predicted)), 1)


def random_split_mask(n_rows: int) -> np.ndarray:
    """True for the 20% test cells of a stratification-free random split."""
    _, test_idx = train_test_split(np.arange(n_rows), test_size=RANDOM_TEST_SHARE, random_state=0)
    mask = np.zeros(n_rows, dtype=bool)
    mask[test_idx] = True
    return mask


def score_split(records: CellRecords, is_test: np.ndarray, settings: ModelConfig) -> dict:
    """Train on the complement of `is_test`, score accuracy and balanced accuracy on it."""
    train = (records.features[~is_test], records.target[~is_test])
    predicted = fit_predict(train, records.features[is_test], settings)
    actual = records.target[is_test]
    return {"train_cells": int((~is_test).sum()), "test_cells": int(is_test.sum()),
            "accuracy_pct": _accuracy(actual, predicted),
            "balanced_accuracy_pct": round(100 * balanced_accuracy_score(actual, predicted), 1)}


def leave_area_out(records: CellRecords, area: str, settings: ModelConfig) -> dict:
    """Train on the three other areas; also report the share of test cells whose class is absent from training."""
    is_test = (records.area == area).to_numpy()
    unseen = ~records.target[is_test].isin(set(records.target[~is_test]))
    majority = records.target[is_test].value_counts(normalize=True).iloc[0]
    return {"held_out_area": area, **score_split(records, is_test, settings),
            "cells_of_unseen_class_pct": round(100 * float(unseen.mean()), 1),
            "majority_class_share_pct": round(100 * float(majority), 1)}


def nearest_neighbour_check(records: CellRecords, is_test: np.ndarray) -> pd.DataFrame:
    """1-NN accuracy on a sample of test cells: random split vs each area held out (spatial redundancy probe)."""
    rng = np.random.default_rng(0)
    rows = []
    for label, mask in [("Random 80/20 split", is_test), *[(f"{a} held out", (records.area == a).to_numpy()) for a in AREAS]]:
        sample = rng.choice(np.flatnonzero(mask), size=min(NEIGHBOUR_SAMPLE, int(mask.sum())), replace=False)
        train = (records.features[~mask], records.target[~mask])
        predicted = nearest_neighbour_predict(train, records.features.iloc[sample])
        rows.append({"split": label, "nearest_neighbour_accuracy_pct": _accuracy(records.target.iloc[sample], predicted)})
    return pd.DataFrame(rows)


def build_cvtyp_evaluation_report(records: CellRecords, settings: ModelConfig) -> CvtypEvaluationReport:
    """Run the three split families and the nearest-neighbour probe."""
    is_random_test = random_split_mask(len(records.target))
    is_benchmark_test = np.arange(len(records.target)) >= BENCHMARK_TRAIN_ROWS
    split_df = pd.DataFrame([{"split": "Random 80/20", **score_split(records, is_random_test, settings)},
                             {"split": "Benchmark: first 15,120 cells", **score_split(records, is_benchmark_test, settings)}])
    area_df = pd.DataFrame([leave_area_out(records, area, settings) for area in AREAS])
    return CvtypEvaluationReport(split_df=split_df, area_df=area_df,
                                 neighbour_df=nearest_neighbour_check(records, is_random_test))
