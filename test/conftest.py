"""Shared fixtures: one synthetic library per test worker."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import yaml

from photosieve import (
    collection,
    data,
    features,
    index,
    metrics,
    motives,
    run,
    simulations,
)
from photosieve.trips import TripRule, detect, events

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


def plan(years: dict, year: int, books: list[int], config: dict, k: int = 40):
    """Pick the collection ``year`` of ``year`` with the size ``k``."""
    entry = collection.Collection("year", "year", k, "variant")
    return collection.pick(years, year, entry, books, config)


def merging_motive() -> dict:
    """Variant motive with tau fixed at 0.95, so the events change the motives."""
    config = variant("motive")
    config["motives"] = {"tau": 0.95, "copy": 1.0}
    return config


def true_inputs(years: dict, year: int, books: list[int], config: dict) -> dict:
    """Ranker, scores and labels of one year; the ``zero`` labels hold one event."""
    ranker, moment, score = metrics.blind_rank(years, year, books, [], config)
    target = years[year]
    event = events(target.meta, detect(target.meta, TripRule.from_config(config)))
    zero = np.zeros_like(event)
    tau = ranker.tau

    def group(label):
        if tau is None:
            return moment
        return motives.motives(target.fileid, target.emb, label, tau, ranker.copy)

    return {
        "ranker": ranker, "target": target, "moment": moment, "score": score,
        "event": event, "group": group(event),
        "zero": zero, "zero_group": group(zero),
    }  # fmt: skip


def _build_state(lib: Path, truth: dict, root: Path) -> Path:
    manifest = data.read_manifest(lib / "manifest.tsv")
    for year in truth["years"]:
        data.split_year(manifest, year, root / "split")
    feats = {**FEATURES, "previews": lib / "previews"}
    params = {"years": list(truth["years"])}
    run.index_photos(manifest, params, feats, root, None, features.ThumbEmbedder)
    return root


@pytest.fixture(scope="session")
def state(library, tmp_path_factory) -> Path:
    """Pipeline state with the split files and an index of all years."""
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
    root = _build_state(lib, truth, tmp_path_factory.mktemp("trip_state"))
    return {y: index.load_year(root, y, MODEL) for y in truth["years"]}


@pytest.fixture(scope="session")
def years(state, library) -> dict[int, data.YearData]:
    """All synthetic years, loaded."""
    return {y: index.load_year(state, y, MODEL) for y in library[1]["years"]}


def old_cache(source: Path, state: Path, year: int, files, model=MODEL) -> None:
    """Write the old cache files of one year from the index rows of ``source``."""
    keys = files[files["preview"] != ""].reset_index(drop=True)
    with closing(index.connect(source)) as con:
        table, emb = index._features(con, keys["fileid"])
    rows = keys.merge(table, on="fileid")
    (state / "embed").mkdir(parents=True, exist_ok=True)
    (state / "quality").mkdir(exist_ok=True)
    np.savez(
        state / "embed" / f"{year}.npz",
        fileid=rows["fileid"].to_numpy(np.int64),
        etag=rows["etag"].to_numpy(str),
        preview=rows["preview"].to_numpy(str),
        emb=emb,
        model_sha256=np.str_(model.sha256),
        features_version=np.int64(model.version),
    )
    rows.assign(features_version=model.version).to_feather(
        state / "quality" / f"{year}.feather"
    )
