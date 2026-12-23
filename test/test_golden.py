"""The golden fixture of test/golden/: the contract of engine input and outputs."""

import json
import shutil

import pandas as pd
import pytest
import yaml
from conftest import MODEL, REPO, _build_state, variant

from photosieve import collection, data, run, simulations

GOLDEN = REPO / "test" / "golden"
YEAR = 2024
OUT = f"{YEAR}-year"


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    """Run one small synthetic year and return the directory with the new files."""
    root = tmp_path_factory.mktemp("golden")
    lib = root / "lib"
    lib.mkdir()
    truth = simulations.warm_taste(
        lib, years=(2021, 2022, 2023, YEAR), moments_per_year=3, trips_per_year=1
    )
    state = _build_state(lib, truth, root / "state")
    params = yaml.safe_load((REPO / "params.yaml").read_text())
    params["books"]["book_years"] = [2021, 2022, 2023]
    config = run.with_overrides(variant("moment"), params)
    year = collection.Collection("year", "year", 200, "variant")
    run.select_collection(year, YEAR, state, params, config, MODEL)
    run.evaluate_variants(state, params, {"moment": config}, [2021, 2022, 2023], MODEL)
    out = root / "new"
    shutil.copytree(state / "select", out)
    shutil.copy(state / "evaluate" / "moment.txt", out / "report-moment.txt")
    _write_picked_manifest(lib / "manifest.tsv", out)
    return out


def _write_picked_manifest(source, out):
    manifest = data.read_manifest(source)
    picked = {int(i) for i in (out / f"{OUT}.txt").read_text().split()}
    picked.add(int(manifest.loc[manifest["favorite"], "fileid"].iloc[0]))
    lines = source.read_text().splitlines(keepends=True)
    keep = [ln for ln in lines if int(ln.split("\t", 1)[0]) in picked]
    (out / "manifest.tsv").write_text("".join(keep))


def _round(text):
    return json.loads(text, parse_float=lambda s: round(float(s), 6))


def _hint(new):
    return f"new files are in {new}; if the change is intended, copy them to {GOLDEN}"


@pytest.mark.parametrize(
    "name",
    [
        f"{OUT}.txt",
        f"{OUT}.trips.txt",
        f"{OUT}.photos.tsv",
        f"{OUT}.copies.tsv",
        "report-moment.txt",
        "manifest.tsv",
    ],
)
def test_text_files_match_byte_for_byte(regenerated, name):
    """Ids, trips, photos, evaluate report and manifest rows are byte for byte equal."""
    new = (regenerated / name).read_bytes()
    assert new == (GOLDEN / name).read_bytes(), _hint(regenerated)


def test_summary_matches_up_to_six_decimals(regenerated):
    """The summary is equal after rounding floats; the fit varies in the last digits."""
    name = f"{OUT}.json"
    new = _round((regenerated / name).read_text())
    assert new == _round((GOLDEN / name).read_text()), _hint(regenerated)


def test_shown_table_matches_without_its_date(regenerated):
    """shown.tsv is equal cell by cell; first_date is a clock and stays out."""
    name = f"{OUT}.shown.tsv"
    new, old = (
        pd.read_csv(d / name, sep="\t").drop(columns="first_date")
        for d in (regenerated, GOLDEN)
    )
    assert new.equals(old), _hint(regenerated)


def test_golden_manifest_holds_every_selected_id():
    """Every selected id is in the manifest, as the apply script checks."""
    ids = (GOLDEN / f"{OUT}.txt").read_text().split()
    known = {
        ln.split("\t", 1)[0]
        for ln in (GOLDEN / "manifest.tsv").read_text().splitlines()
    }
    assert set(ids) <= known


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
