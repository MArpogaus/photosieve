"""The golden fixture of test/golden/: the contract of engine input and outputs."""

import shutil
from datetime import date

import pytest
import simulations
import yaml
from conftest import MODEL, REPO, _build_state, variant

from photosieve import data, run
from photosieve.trips import locate

GOLDEN = REPO / "test" / "golden"
YEAR = 2024


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    """Run the taste check of a small synthetic library; return the new report."""
    root = tmp_path_factory.mktemp("golden")
    lib = root / "lib"
    lib.mkdir()
    truth = simulations.warm_taste(
        lib, years=(2021, 2022, 2023, YEAR), moments_per_year=3, trips_per_year=1
    )
    state = _build_state(lib, truth, root / "state")
    config = variant("moment")
    feed = yaml.safe_load((REPO / "params" / "feed.yaml").read_text())
    books, today = [2021, 2022, 2023], date(2026, 12, 22)
    manifest = data.read_manifest(lib / "manifest.tsv")
    states = run._year_states(manifest, state, MODEL)
    where = locate(manifest, 20)
    run.taste(
        state,
        manifest,
        "moment",
        config,
        feed,
        states,
        where,
        books,
        MODEL,
        today,
        True,
    )
    out = root / "new"
    out.mkdir()
    shutil.copy(state / "feed" / "taste.txt", out / "report-moment.txt")
    return out


def _hint(new):
    return f"new files are in {new}; if the change is intended, copy them to {GOLDEN}"


def test_report_matches_byte_for_byte(regenerated):
    """The report of the taste check is byte for byte equal."""
    name = "report-moment.txt"
    new = (regenerated / name).read_bytes()
    assert new == (GOLDEN / name).read_bytes(), _hint(regenerated)


def test_read_manifest_accepts_the_golden_manifest():
    """The engine reads golden/manifest.tsv and finds every preview path valid."""
    manifest = data.read_manifest(GOLDEN / "manifest.tsv")
    assert list(manifest.columns) == list(data.MANIFEST_COLUMNS)
    assert manifest["favorite"].any()
    assert all(data.PREVIEW_RE.match(p) for p in manifest["preview"] if p)


def test_columns_file_is_the_manifest_column_list():
    """golden/columns.txt names the manifest columns that the adapter copies."""
    names = (GOLDEN / "columns.txt").read_text().split("\n")
    assert names == [*data.MANIFEST_COLUMNS, ""]


def test_golden_manifest_rows_have_one_field_per_column():
    """Every row of golden/manifest.tsv has as many fields as there are columns."""
    rows = (GOLDEN / "manifest.tsv").read_text().splitlines()
    assert rows
    assert {len(r.split("\t")) for r in rows} == {len(data.MANIFEST_COLUMNS)}
