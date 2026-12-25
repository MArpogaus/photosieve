"""Shared fixtures: one synthetic library per test worker."""

import shutil
from pathlib import Path

import pytest
import simulations
import yaml

from photosieve import data, features, index, run

REPO = Path(__file__).resolve().parents[1]
SEED = 0
MODEL = index.Model("", 1)
FEATURES = {"embedder": "thumb", "model_sha256": "", "features_version": 1}


def variant(name: str) -> dict:
    """Load ``params/<name>.yaml`` of the repository."""
    return yaml.safe_load((REPO / "params" / f"{name}.yaml").read_text())


@pytest.fixture(scope="session")
def library(tmp_path_factory) -> tuple[Path, dict]:
    """Synthetic library ``warm_taste`` with seed 0 and its truth."""
    path = tmp_path_factory.mktemp("library")
    truth = simulations.warm_taste(path, seed=SEED)
    return path, truth


def _build_state(lib: Path, truth: dict, root: Path) -> Path:
    (root / "export").mkdir(parents=True)
    shutil.copy(lib / "manifest.tsv", root / "export" / "manifest.tsv")
    manifest = data.read_manifest(root / "export" / "manifest.tsv")
    feats = {**FEATURES, "previews": lib / "previews"}
    params = {"years": list(truth["years"])}
    run.index_photos(manifest, params, feats, root, None, features.ThumbEmbedder)
    return root


def load_years(root: Path) -> dict[int, data.YearData]:
    """Load each year of the manifest in the state directory ``root``."""
    manifest = data.read_manifest(root / "export" / "manifest.tsv")
    return {
        int(y): index.load_year(root, data.year_rows(manifest, y), MODEL)
        for y in sorted(manifest["year"].unique())
    }


@pytest.fixture(scope="session")
def state(library, tmp_path_factory) -> Path:
    """Pipeline state with the manifest and an index of all years."""
    lib, truth = library
    return _build_state(lib, truth, tmp_path_factory.mktemp("state"))


@pytest.fixture(scope="session")
def trip_library(tmp_path_factory) -> tuple[Path, dict]:
    """Synthetic library with 3 planted trips per year and its truth."""
    path = tmp_path_factory.mktemp("trip_library")
    return path, simulations.warm_taste(path, seed=SEED, trips_per_year=3)


@pytest.fixture(scope="session")
def trip_years(trip_library, tmp_path_factory) -> dict[int, data.YearData]:
    """All years of the library with trips, loaded."""
    lib, truth = trip_library
    return load_years(_build_state(lib, truth, tmp_path_factory.mktemp("trip_state")))


@pytest.fixture(scope="session")
def years(state) -> dict[int, data.YearData]:
    """All synthetic years, loaded."""
    return load_years(state)
