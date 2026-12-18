"""Frozen configuration for CVTYP: source archive, columns, areas, cover types, model settings and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SOURCE_URL: str = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
ARCHIVE_NAME: str = "covertype.zip"
DATA_MEMBER: str = "covtype.data.gz"
EXPECTED_ROWS: int = 581012
CONTINUOUS: tuple[str, ...] = ("elevation", "aspect", "slope", "h_dist_hydrology", "v_dist_hydrology",
                               "h_dist_roadways", "hillshade_9am", "hillshade_noon", "hillshade_3pm", "h_dist_fire_points")
AREAS: tuple[str, ...] = ("Rawah", "Neota", "Comanche Peak", "Cache la Poudre")
N_SOILS: int = 40
COVER_TYPES: dict[int, str] = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
                               5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
TARGET: str = "cover_type"
BENCHMARK_TRAIN_ROWS: int = 15120
RANDOM_TEST_SHARE: float = 0.2
NEIGHBOUR_SAMPLE: int = 20000


@dataclass(frozen=True)
class ModelConfig:
    """LightGBM settings."""

    n_estimators: int = 300
    learning_rate: float = 0.1
    num_leaves: int = 127
    random_state: int = 0


@dataclass(frozen=True)
class CvtypPathConfig:
    """Raw archive and outputs."""

    project_root: Path
    archive_path: Path
    artifacts_dir: Path
    results_json_path: Path
    images_dir: Path


@dataclass(frozen=True)
class CvtypPipelineConfig:
    """Master immutable configuration."""

    paths: CvtypPathConfig
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def create_default(cls, root_dir: Path) -> CvtypPipelineConfig:
        """Default paths anchored at the project root."""
        root = root_dir.resolve()
        paths = CvtypPathConfig(project_root=root, archive_path=root / "data" / "raw" / ARCHIVE_NAME,
                                artifacts_dir=root / "artifacts", results_json_path=root / "artifacts" / "results.json",
                                images_dir=root / "images")
        return cls(paths=paths)
