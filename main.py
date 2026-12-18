"""End-to-end CLI for CVTYP: random split vs benchmark split vs leave-one-wilderness-area-out, nearest-neighbour probe."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.cvtyp_config import CvtypPipelineConfig
from src.evaluation.cover_evaluation import build_cvtyp_evaluation_report
from src.ingestion.cell_loader import load_cell_records
from src.visualization.cvtyp_static_figures import FIGURE_FILES, render_cvtyp_figures


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows."""
    return json.loads(table.to_json(orient="records"))


def execute_cvtyp_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = CvtypPipelineConfig.create_default(root_dir)
    records = load_cell_records(config.paths.archive_path)
    report = build_cvtyp_evaluation_report(records, config.model)
    splits = report.split_df.set_index("split")["accuracy_pct"]
    results = {
        "audit": records.audit,
        "area_class": _records(records.area_class_df),
        "kpis": {"random_accuracy": float(splits.iloc[0]), "benchmark_accuracy": float(splits.iloc[1]),
                 "worst_area_accuracy": float(report.area_df["accuracy_pct"].min()),
                 "best_area_accuracy": float(report.area_df["accuracy_pct"].max()),
                 "random_nearest_neighbour_accuracy": float(report.neighbour_df["nearest_neighbour_accuracy_pct"].iloc[0])},
        "splits": _records(report.split_df),
        "areas": _records(report.area_df),
        "nearest_neighbour": _records(report.neighbour_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_cvtyp_figures(report, records.area_class_df, config.paths.images_dir)
    return results


if __name__ == "__main__":
    output = execute_cvtyp_pipeline(Path(__file__).parent)
    print(json.dumps(output, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
