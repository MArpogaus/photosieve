"""S5: the driver through the image entry point."""

import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import REPO, old_cache, variant

from photosieve import data, features, index, trips
from photosieve import run as driver
from photosieve.copies import COLUMNS

pytestmark = pytest.mark.slow

YEAR_TARGET = ("collection", "year", "2024")


def _entry(size=200, name="year", filter_="year", spread="variant"):
    return {"name": name, "filter": filter_, "size": size, "spread": spread}


def _setup(root, library, **changes):
    """Return a function that runs the entry point on a fresh state."""
    lib, truth = library
    src = root / "src"
    src.mkdir()
    shutil.copy(REPO / "entrypoint.sh", src / "entrypoint.sh")
    shutil.copy(REPO / "scopes.yaml", src / "scopes.yaml")
    shutil.copytree(REPO / "params", src / "params")
    conf = yaml.safe_load((src / "params" / "features.yaml").read_text())
    conf["features"].update(embedder="thumb", previews=str(lib / "previews"))
    (src / "params" / "features.yaml").write_text(yaml.safe_dump(conf))
    state = root / "state"
    (state / "export").mkdir(parents=True)
    shutil.copy(lib / "manifest.tsv", state / "export" / "manifest.tsv")
    params = yaml.safe_load((REPO / "params.yaml").read_text())
    params["years"] = truth["years"]
    params["books"]["book_years"] = truth["years"][:-1]
    params["trips"] = {"away_km": 77}
    params["collections"] = [_entry()]
    params.update(changes)
    (state / "params.yaml").write_text(yaml.safe_dump(params))
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PHOTOSIEVE_SRC": str(src),
        "PHOTOSIEVE_STATE": str(state),
    }

    def _run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["sh", str(src / "entrypoint.sh"), *args],
            env=env, capture_output=True, text=True, check=check,
        )  # fmt: skip

    _run.src = src
    _run.state = state
    _run.truth = truth
    _run.model = index.Model.of(conf["features"])
    return _run


def _pick_year(run):
    """Index the library, then pick the year; return the output of both runs."""
    assert YEAR_TARGET[2] == str(run.truth["years"][-1])
    return run("index").stdout + run(*YEAR_TARGET).stdout


@pytest.fixture(scope="module")
def run(library, tmp_path_factory):
    """Return a function that runs the entry point on a fresh state."""
    return _setup(tmp_path_factory.mktemp("pipeline"), library)


def _edit_manifest(state, edit):
    """Apply ``edit`` to the manifest of a state, one string column each."""
    path = state / "export" / "manifest.tsv"
    table = pd.read_csv(
        path, sep="\t", header=None, names=data.MANIFEST_COLUMNS, dtype=str,
        keep_default_na=False, quoting=csv.QUOTE_NONE,
    )  # fmt: skip
    edit(table)
    table.to_csv(path, sep="\t", header=False, index=False, quoting=csv.QUOTE_NONE)


def _edit_params(state, **changes):
    path = state / "params.yaml"
    params = yaml.safe_load(path.read_text())
    params.update(changes)
    path.write_text(yaml.safe_dump(params))


def _to_do(stdout):
    """Return the count of photos that an index run had to index."""
    return [int(n) for n in re.findall(r"(\d+) to index", stdout)]


def _indexed(state):
    with closing(sqlite3.connect(state / index.FILE)) as con:
        rows = con.execute("SELECT fileid FROM photo WHERE embedding IS NOT NULL")
        return {r[0] for r in rows}


def _with_preview(manifest, years):
    rows = manifest[manifest["year"].isin(years) & (manifest["preview"] != "")]
    return set(rows["fileid"])


def _select(state, name):
    return [
        (state / "select" / f"{name}-year{suffix}").read_bytes()
        for suffix in (".txt", ".json", ".trips.txt", ".photos.tsv")
    ]


def test_select_writes_manifest_ids(run):
    """The year collection holds at most 500 ids, all from the manifest."""
    year = run.truth["years"][-1]
    out = _pick_year(run)
    assert f"collection year {year}: " in out
    text = (run.state / "select" / f"{year}-year.txt").read_text()
    ids = text.split()
    assert text == "".join(f"{i}\n" for i in ids)
    manifest = (run.state / "export" / "manifest.tsv").read_text().splitlines()
    known = {line.split("\t")[0] for line in manifest}
    assert ids
    assert set(ids) <= known
    assert len(ids) <= 500
    trips_text = (run.state / "select" / f"{year}-year.trips.txt").read_text()
    assert trips_text.startswith(f"Trips of {year}: none found.")
    summary = json.loads((run.state / "select" / f"{year}-year.json").read_text())
    assert summary["trip_rule"]["away_km"] == 77


def test_select_writes_the_transparency_files(run):
    """Every picked id is in the shown file; the photos file holds the year."""
    year = run.truth["years"][-1]
    _pick_year(run)
    out = run.state / "select"
    ids = (out / f"{year}-year.txt").read_text().split()
    shown = pd.read_csv(out / f"{year}-year.shown.tsv", sep="\t")
    photos = pd.read_csv(out / f"{year}-year.photos.tsv", sep="\t")
    assert shown["fileid"].astype(str).tolist() == ids
    target = index.load_year(run.state, year, run.model)
    assert sorted(photos["fileid"]) == sorted([*target.fileid, *target.missing])
    picked = photos[photos["slot"] != "empty"]
    assert sorted(picked["fileid"].astype(str)) == sorted(ids)


def test_photos_file_holds_the_true_events(trip_library, tmp_path):
    """The event column of the photos file is the event of each photo."""
    last = trip_library[1]["years"][-1]
    run = _setup(tmp_path, trip_library, variant="event", collections=[_entry(40)])
    _pick_year(run)
    photos = pd.read_csv(run.state / "select" / f"{last}-year.photos.tsv", sep="\t")
    target = index.load_year(run.state, last, run.model)
    config = trips.with_overrides(variant("event"), {"trips": {"away_km": 77}})
    rule = trips.TripRule.from_config(config)
    want = trips.events(target.meta, trips.detect(target.meta, rule))
    assert want.max() > 0
    got = photos.set_index("fileid").loc[target.fileid, "event"]
    np.testing.assert_array_equal(got, want)


def test_trips_collection_picks_in_its_trips(trip_library, tmp_path):
    """The trips write picks inside the trips only, with the trips and no copies."""
    last = trip_library[1]["years"][-1]
    trips_entry = _entry(10, "trips", "trips", "days")
    run = _setup(tmp_path, trip_library, collections=[_entry(), trips_entry])
    run("index")
    out = run("collection", "trips", str(last)).stdout
    assert re.search(rf"collection trips {last}: \d+ of \d+ photos, .* \d+ trips", out)
    select = run.state / "select"
    picked = json.loads((select / f"{last}-trips.json").read_text())
    assert picked["filter"] == "trips"
    assert sum(t["suggested"] for t in picked["trips"]) == picked["selected"] > 0
    assert all(0 < t["suggested"] <= 10 for t in picked["trips"])
    ids = (select / f"{last}-trips.txt").read_text().split()
    photos = pd.read_csv(select / f"{last}-trips.photos.tsv", sep="\t")
    assert len(photos) == picked["ranked"] == sum(t["photos"] for t in picked["trips"])
    assert (photos["trip"] >= 0).all()
    assert {int(i) for i in ids} <= set(photos["fileid"])
    shown = pd.read_csv(select / f"{last}-trips.shown.tsv", sep="\t")
    assert shown["fileid"].astype(str).tolist() == ids
    assert (
        (select / f"{last}-trips.trips.txt").read_text().startswith(f"Trips of {last}:")
    )
    assert not (select / f"{last}-trips.copies.tsv").exists()


def test_rerun_reuses_every_row(run):
    """A second run indexes nothing and gives the same select files."""
    year = run.truth["years"][-1]
    _pick_year(run)
    first = _select(run.state, year)
    shown = (run.state / "select" / f"{year}-year.shown.tsv").read_bytes()
    assert _to_do(_pick_year(run)) == [0]
    assert _select(run.state, year) == first
    assert (run.state / "select" / f"{year}-year.shown.tsv").read_bytes() == shown


def test_reordered_rows_keep_features(run):
    """Reordered manifest rows index nothing again."""
    _pick_year(run)
    manifest = run.state / "export" / "manifest.tsv"
    lines = manifest.read_text().splitlines(keepends=True)
    manifest.write_text("".join(reversed(lines)))
    assert _to_do(_pick_year(run)) == [0]


def test_evaluate(run):
    """The evaluate target runs every variant; the planted taste passes."""
    run("index")
    proc = run("evaluate")
    assert "variant moment" in proc.stdout
    assert ": pass" in proc.stdout
    assert (run.state / "evaluate" / "topk.json").exists()
    assert "variant event" in (run.state / "evaluate" / "event.txt").read_text()
    event = json.loads((run.state / "evaluate" / "event.json").read_text())
    assert event["trips"]["away_km"] == 77
    assert "without preview" in (run.state / "evaluate" / "moment.txt").read_text()


def test_size_reaches_select(library, tmp_path):
    """The size of the collection is the number of ids that it writes."""
    year = library[1]["years"][-1]
    run = _setup(tmp_path, library, collections=[_entry(20)])
    _pick_year(run)
    assert len((run.state / "select" / f"{year}-year.txt").read_text().split()) == 20


def test_assisted_years_reach_the_backtest(library, tmp_path):
    """An assisted year is not a test year of the evaluate run."""
    years = library[1]["years"]
    run = _setup(tmp_path, library, assisted={"assisted_years": [years[3]]})
    run("index")
    run("evaluate")
    out = json.loads((run.state / "evaluate" / "moment.json").read_text())
    assert out["test_years"] == [y for y in years[:-1] if y != years[3]]


@pytest.mark.parametrize(
    ("target", "changes", "message"),
    [
        (("collection", "year", "1999"), {}, "[1999] must be in years"),
        (("collection", "year", "24"), {}, "not a 4-digit year: 24"),
        (("select@2024",), {}, "invalid choice: 'select@2024'"),
        (("2024",), {}, "invalid choice: '2024'"),
        (("collection",), {}, "the following arguments are required: name, year"),
        (("collection", "year"), {}, "the following arguments are required: year"),
        (
            ("collection", "nope", "2024"),
            {},
            "no collection 'nope'; the collections are year",
        ),
        (("index", "--deadline", "0"), {}, "not a positive number of seconds: 0"),
        (
            ("index",),
            {"years": [2023, 2023]},
            "years must be a list of at most 100 unique 4-digit",
        ),
        (
            ("import-npz",),
            {"years": "2023"},
            "years must be a list of at most 100 unique 4-digit",
        ),
        (
            YEAR_TARGET,
            {"collections": None},
            (
                "collections must be a list of entries; add the block collections "
                "of the template /opt/photosieve/params.yaml"
            ),
        ),
        (YEAR_TARGET, {"variant": "../x"}, "bad variant name '../x'"),
        (("evaluate",), {"variants": ["moment", "../x"]}, "bad variant name '../x'"),
        (YEAR_TARGET, {"variant": "moment/../x"}, "bad variant name 'moment/../x'"),
        (YEAR_TARGET, {"variant": "moment\n"}, "bad variant name 'moment\\n'"),
        (YEAR_TARGET, {"variant": "moment x"}, "bad variant name 'moment x'"),
        (YEAR_TARGET, {"variant": ""}, "bad variant name ''"),
        (YEAR_TARGET, {"variant": "A"}, "bad variant name 'A'"),
        (YEAR_TARGET, {"variant": "a.b"}, "bad variant name 'a.b'"),
        (YEAR_TARGET, {"variant": "."}, "bad variant name '.'"),
        (("collection", "year", "2020"), {}, "need 2 book years, have [2019]"),
        (
            YEAR_TARGET,
            {"collections": [_entry(501)]},
            "size of collection year must be in 1..500",
        ),
        (
            ("evaluate",),
            {"assisted": {"assisted_years": [2020, 2021, 2022, 2023]}},
            "test years",
        ),
    ],
)
def test_bad_config_stops_before_any_work(library, tmp_path, target, changes, message):
    """A config that does not fit the target exits 2 before split or index."""
    run = _setup(tmp_path, library, **changes)
    proc = run(*target, check=False)
    assert proc.returncode == 2
    assert message in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()
    assert not (run.state / index.FILE).exists()


@pytest.mark.parametrize("target", [YEAR_TARGET, ("evaluate",)])
def test_photos_without_index_row_stop_the_run(library, tmp_path, target):
    """A target that reads photos without an index row exits 2 with the count."""
    run = _setup(tmp_path, library)
    proc = run(*target, check=False)
    assert proc.returncode == 2
    assert "photos have no index row (" in proc.stderr
    assert "run the target index first" in proc.stderr
    assert not (run.state / "select").exists()
    assert not (run.state / "evaluate").exists()
    assert not (run.state / index.FILE).exists()


def test_index_takes_the_years_of_params(library, tmp_path):
    """The index run indexes every photo with a preview of the years in years."""
    years = library[1]["years"]
    run = _setup(tmp_path, library, years=years[2:])
    run("index")
    manifest = data.read_manifest(run.state / "export" / "manifest.tsv")
    assert _indexed(run.state) == _with_preview(manifest, years[2:])


def test_deadline_reaches_the_index(library, tmp_path):
    """A short deadline ends the index run early with code 0; the next run ends."""
    run = _setup(tmp_path, library)
    out = run("index", "--deadline", "0.001").stdout
    assert re.search(r"index: stopped after \d+ s; \d+ photos left", out)
    assert "index: done in" in run("index").stdout


def test_wrong_preview_root_fails_the_index(library, tmp_path):
    """An index run that reads no preview fails and names the mount."""
    run = _setup(tmp_path, library)
    path = run.src / "params" / "features.yaml"
    conf = yaml.safe_load(path.read_text())
    conf["features"]["previews"] = str(tmp_path / "nowhere")
    path.write_text(yaml.safe_dump(conf))
    proc = run("index", check=False)
    assert proc.returncode != 0
    assert "is the preview root mounted?" in proc.stderr


def test_import_npz_gives_the_same_picks(library, tmp_path):
    """Rows moved from the old cache files give the picks of a fresh index."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    fresh = _setup(tmp_path / "a", library)
    _pick_year(fresh)
    moved = _setup(tmp_path / "b", library)
    manifest = data.read_manifest(moved.state / "export" / "manifest.tsv")
    for year in moved.truth["years"]:
        files = manifest.loc[manifest["year"] == year, index.KEYS]
        old_cache(fresh.state, moved.state, year, files, fresh.model)
    out = moved("import-npz").stdout
    total = len(_with_preview(manifest, moved.truth["years"]))
    assert f"import-npz: {total} rows" in out
    assert _to_do(_pick_year(moved)) == [0]
    year = moved.truth["years"][-1]
    assert _select(moved.state, year) == _select(fresh.state, year)


def test_variant_name_with_dash_and_digits_runs(library, tmp_path):
    """A variant named a-b_2 is accepted and ranks."""
    run = _setup(tmp_path, library, variant="a-b_2")
    shutil.copy(run.src / "params" / "moment.yaml", run.src / "params" / "a-b_2.yaml")
    _pick_year(run)
    year = run.truth["years"][-1]
    assert (run.state / "select" / f"{year}-year.txt").read_text().split()


def test_years_without_favorites_stop_the_run(library, tmp_path):
    """Book years without favorites in the manifest exit 2 before any split."""
    run = _setup(tmp_path, library)

    def edit(table):
        table["favorite"] = "f"

    _edit_manifest(run.state, edit)
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "need 2 years with favorites, have []" in proc.stderr
    assert not (run.state / "split").exists()


def test_training_year_without_previews(library, tmp_path):
    """A training year with no preview gives an empty year; the run goes on."""
    run = _setup(tmp_path, library)
    blank = str(run.truth["years"][-3])

    def edit(table):
        table.loc[table["year"] == blank, "preview"] = ""

    _edit_manifest(run.state, edit)
    _pick_year(run)
    year = run.truth["years"][-1]
    assert (run.state / "select" / f"{year}-year.txt").read_text().split()


def test_favorites_without_previews_stop_the_run(library, tmp_path):
    """Training years whose favorites all lack previews exit 2 before any split."""
    run = _setup(tmp_path, library)

    def edit(table):
        table.loc[table["favorite"] == "t", "preview"] = ""

    _edit_manifest(run.state, edit)
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "need 2 years with favorites, have []" in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("target", [("evaluate",), ("collection", "year", "2021")])
def test_book_year_outside_years_stops_the_run(library, tmp_path, target):
    """A training year that is not in years exits 2 before any split."""
    years = library[1]["years"]
    run = _setup(
        tmp_path, library, years=years[1:], books={"book_years": years[:-1]}
    )  # fmt: skip
    proc = run(*target, check=False)
    assert proc.returncode == 2
    assert f"[{years[0]}] must be in years" in proc.stderr
    assert not (run.state / "split").exists()


def test_planted_modules_in_the_state_do_not_run(library, tmp_path):
    """The state is writable; its yaml.py and photosieve/ must not be imported."""
    run = _setup(tmp_path, library)
    marker = run.state / "planted"
    code = f"open({str(marker)!r}, 'a').close()\n"
    (run.state / "yaml.py").write_text(code)
    (run.state / "photosieve").mkdir()
    (run.state / "photosieve" / "__init__.py").write_text(code)
    proc = run("index", check=False)
    assert proc.returncode == 0
    assert not marker.exists()


def test_contract_needs_no_state(library, tmp_path):
    """The entry point prints the contract without params, manifest or state."""
    run = _setup(tmp_path, library)
    shutil.rmtree(run.state)
    proc = run("contract")
    assert proc.stdout == f"{driver.CONTRACT}\n"


def test_missing_target_is_a_usage_error(library, tmp_path):
    """No target exits 2 with the usage of the driver."""
    run = _setup(tmp_path, library)
    proc = run(check=False)
    assert proc.returncode == 2
    assert "usage: photosieve.run" in proc.stderr


def test_window_run_then_full_run(library, tmp_path):
    """A window cuts the index and the picks; the index keeps its rows after it."""
    lib, truth = library
    year = truth["years"][-1]
    manifest = data.read_manifest(lib / "manifest.tsv")
    rows = data.year_rows(manifest, year)
    days = sorted(rows["datetaken"].dt.strftime("%Y-%m-%d").unique())
    window = [days[20], days[30]]
    inside = data.year_rows(manifest, year, tuple(window))
    run = _setup(tmp_path, library, window={year: window})
    others = _with_preview(manifest, [y for y in truth["years"] if y != year])
    cut = set(inside.loc[inside["preview"] != "", "fileid"])
    full = set(rows.loc[rows["preview"] != "", "fileid"])
    assert 0 < len(inside) < len(rows)
    assert 0 < len(cut) < len(full)

    out = _pick_year(run)
    assert (
        f"split {year}: {len(inside)} photos from {window[0]} to {window[1]}\n" in out
    )
    assert _to_do(out) == [len(others) + len(cut)]
    assert _indexed(run.state) == others | cut
    ids = (run.state / "select" / f"{year}-year.txt").read_text().split()
    assert ids
    assert {int(i) for i in ids} <= set(inside["fileid"])
    windowed = _select(run.state, year)

    _edit_params(run.state, window={})
    out = _pick_year(run)
    assert f"split {year}: {len(rows)} photos\n" in out
    assert _to_do(out) == [len(full) - len(cut)]
    assert _indexed(run.state) == others | full

    _edit_params(run.state, window={year: window})
    assert _to_do(_pick_year(run)) == [0]
    assert _indexed(run.state) == others | full
    assert _select(run.state, year) == windowed


def test_empty_window_runs_like_no_window(library, tmp_path):
    """A window key without entries is the same as no window."""
    run = _setup(tmp_path, library, window=None)
    _pick_year(run)
    year = run.truth["years"][-1]
    assert (run.state / "select" / f"{year}-year.txt").read_text().split()


def test_all_years_build_the_embedder_once(library, tmp_path, monkeypatch):
    """The embedder is built once for all years of an index run."""
    run = _setup(tmp_path, library)
    built = []

    def make(*args):
        built.append(args)
        return features.ThumbEmbedder()

    monkeypatch.setattr(driver, "make_embedder", make)
    monkeypatch.chdir(run.state)
    monkeypatch.setenv("PHOTOSIEVE_SRC", str(run.src))
    assert driver.main(["index"]) == 0
    manifest = data.read_manifest(run.state / "export" / "manifest.tsv")
    assert _indexed(run.state) == _with_preview(manifest, run.truth["years"])
    assert len(built) == 1


def test_feed_of_a_user_with_a_shared_index(library, tmp_path, monkeypatch):
    """Index all years whole into a shared directory, then make a user's feed."""
    lib, truth = library
    year = truth["years"][-1]
    rows = data.year_rows(data.read_manifest(lib / "manifest.tsv"), year)
    days = sorted(rows["datetaken"].dt.strftime("%Y-%m-%d").unique())
    shared = tmp_path / "index"
    shared.mkdir()
    monkeypatch.setenv("PHOTOSIEVE_INDEX_DIR", str(shared))
    window = {year: [days[20], days[30]]}
    run = _setup(tmp_path, library, years=[year], window=window)
    out = run("index", "--all-years").stdout
    assert "index: done" in out
    manifest = data.read_manifest(run.state / "export" / "manifest.tsv")
    assert _indexed(shared) == _with_preview(manifest, run.truth["years"])
    assert not (run.state / index.FILE).exists()
    scope = {
        "name": "days",
        "by": "month",
        "min_photos": 1,
        "size": 5,
        "spread": "days",
    }
    user = {"scopes": [scope], "book_years": run.truth["years"][:2]}
    (run.state / "scopes.yaml").write_text(yaml.safe_dump(user))
    run("feed")
    summary = json.loads((run.state / "feed" / "results.json").read_text())
    assert list(summary) == ["results"]
    assert {r["scope"] for r in summary["results"]} == {"days"}
    assert {r["year"] for r in summary["results"]} == set(run.truth["years"])
    (run.state / "scopes.yaml").write_text("book_years: 2024")
    proc = run("feed", check=False)
    assert proc.returncode == 2
    assert "scopes.yaml: book_years must be a list" in proc.stderr


@pytest.mark.parametrize("share", [1.5, -0.1, "x", None, True, [0.2]])
def test_surprise_outside_zero_to_one_stops_the_run(library, tmp_path, share):
    """A select.surprise that is no number in 0..1 exits 2 before any split."""
    run = _setup(tmp_path, library)
    path = run.src / "params" / "moment.yaml"
    config = yaml.safe_load(path.read_text())
    config["select"]["surprise"] = share
    path.write_text(yaml.safe_dump(config))
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "select.surprise of moment must be a number in 0..1" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("tau", [0, 1.5, -0.2, "x", None, True, [0.9]])
def test_tau_outside_zero_to_one_stops_the_run(library, tmp_path, tau):
    """A motives.tau that is no number in (0, 1] exits 2 before any split."""
    run = _setup(tmp_path, library, variant="motive")
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["motives"]["tau"] = tau
    path.write_text(yaml.safe_dump(config))
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "motives.tau of motive must be a number in (0, 1]" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("tau", [1, 1.0, 0.01, 0.9])
def test_tau_in_zero_to_one_passes_the_check(tau):
    """The check accepts every number above 0 up to and including 1."""
    driver._check_tau({"motive": {"motives": {"tau": tau, "copy": 0.95}}, "moment": {}})


@pytest.mark.parametrize("copy", [0, 1.5, -0.2, "x", None, True, [0.9]])
def test_copy_outside_zero_to_one_stops_the_run(library, tmp_path, copy):
    """A motives.copy that is no number in (0, 1] exits 2 before any split."""
    run = _setup(tmp_path, library, variant="motive")
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["motives"]["copy"] = copy
    path.write_text(yaml.safe_dump(config))
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "motives.copy of motive must be a number in (0, 1]" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("copy", [1, 1.0, 0.01, 0.95])
def test_copy_in_zero_to_one_passes_the_check(copy):
    """The check accepts every number above 0 up to and including 1."""
    motives = {"tau": 0.9, "copy": copy}
    driver._check_tau({"motive": {"motives": motives}, "moment": {}})


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("scene_gap_s", 0, "select.scene_gap_s of motive must be a positive number"),
        ("scene_gap_s", -5, "select.scene_gap_s of motive must be a positive number"),
        ("scene_gap_s", "x", "select.scene_gap_s of motive must be a positive number"),
        ("scene_gap_s", None, "select.scene_gap_s of motive must be a positive number"),
        ("scene_gap_s", True, "select.scene_gap_s of motive must be a positive number"),
        ("per_scene", 0, "select.per_scene of motive must be a positive integer"),
        ("per_scene", 1.5, "select.per_scene of motive must be a positive integer"),
        ("per_scene", -1, "select.per_scene of motive must be a positive integer"),
        ("per_scene", "2", "select.per_scene of motive must be a positive integer"),
        ("per_scene", None, "select.per_scene of motive must be a positive integer"),
        ("per_scene", True, "select.per_scene of motive must be a positive integer"),
    ],
)
def test_bad_scene_keys_stop_the_run(library, tmp_path, key, value, message):
    """A scene key that is no positive number or integer exits 2 before any split."""
    run = _setup(tmp_path, library, variant="motive")
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["select"][key] = value
    path.write_text(yaml.safe_dump(config))
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert message in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("other", ["scene_gap_s", "per_scene"])
def test_one_scene_key_alone_stops_the_run(other):
    """The cap needs both keys: a missing one fails the check."""
    values = {"scene_gap_s": 600, "per_scene": 2}
    select = {k: v for k, v in values.items() if k != other}
    with pytest.raises(ValueError, match=f"select.{other} of motive"):
        driver._check_scene({"motive": {"select": select}})


@pytest.mark.parametrize(("gap", "cap"), [(1, 1), (0.5, 3), (600, 2), (86400.0, 10)])
def test_scene_keys_pass_the_check(gap, cap):
    """The check accepts a positive number and a positive integer; no keys pass too."""
    select = {"scene_gap_s": gap, "per_scene": cap}
    driver._check_scene({"motive": {"select": select}, "moment": {"select": {}}})


@pytest.mark.parametrize("cos", [0, 1.5, -0.2, "x", None, True, [0.9]])
def test_bad_cos_stops_the_run(library, tmp_path, cos):
    """A copies.cos that is no number in (0, 1] exits 2 before any split."""
    run = _setup(tmp_path, library, copies={"cos": cos})
    proc = run(*YEAR_TARGET, check=False)
    assert proc.returncode == 2
    assert "copies.cos of params must be a number in (0, 1]" in proc.stderr


@pytest.mark.parametrize(
    "params", [{}, {"copies": None}, {"copies": {}}, {"copies": 0.98}, {"copies": [1]}]
)
def test_missing_cos_fails_the_check(params):
    """copies.cos has no default in the code: params.yaml must set it."""
    with pytest.raises(ValueError, match=r"copies\.cos of params must be a number"):
        driver._check_copies(params)


@pytest.mark.parametrize("cos", [1, 1.0, 0.01, 0.98])
def test_good_cos_passes_the_check(cos):
    """The check accepts every number above 0 up to and including 1."""
    driver._check_copies({"copies": {"cos": cos}})


def test_yearly_run_writes_the_file_and_evaluate_does_not(library, tmp_path):
    """The year writes select/<year>-year.copies.tsv; evaluate writes none."""
    runner = _setup(tmp_path, library)
    runner("index")
    runner("evaluate")
    assert not list(runner.state.glob("select/*"))
    year = runner.truth["years"][-1]
    runner(*YEAR_TARGET)
    table = pd.read_csv(runner.state / "select" / f"{year}-year.copies.tsv", sep="\t")
    assert list(table.columns) == list(COLUMNS)


def test_cos_param_reaches_the_file(library, tmp_path):
    """A copies.cos of 1.0 gives fewer rows than 0.98."""
    year = library[1]["years"][-1]
    sizes = {}
    for cos in (0.98, 1.0):
        (tmp_path / str(cos)).mkdir()
        runner = _setup(tmp_path / str(cos), library, copies={"cos": cos})
        manifest = runner.state / "export" / "manifest.tsv"
        rows = [ln.split("\t") for ln in manifest.read_text().splitlines()]
        for row in rows:
            row[5] = str(int(row[5]) + int(row[0]) % 7)
        manifest.write_text("".join("\t".join(r) + "\n" for r in rows))
        _pick_year(runner)
        sizes[cos] = len(
            pd.read_csv(runner.state / "select" / f"{year}-year.copies.tsv", sep="\t")
        )
    assert sizes[1.0] < sizes[0.98]
