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

import pandas as pd
import pytest
import yaml
from conftest import REPO

from photosieve import data, features, index
from photosieve import run as driver

pytestmark = pytest.mark.slow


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


def _index_and_feed(run):
    """Index the library, then make the feed; return the output of both runs."""
    return run("index").stdout + run("feed").stdout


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


def _files(state, name):
    return {p.name: p.read_bytes() for p in sorted((state / name).iterdir())}


def _feed_ids(state):
    return set(pd.read_csv(state / "feed" / "photos.tsv", sep="\t")["fileid"])


def test_rerun_reuses_every_row(run):
    """A second run indexes nothing and gives the same feed files."""
    _index_and_feed(run)
    first = _files(run.state, "feed")
    assert _to_do(_index_and_feed(run)) == [0]
    assert _files(run.state, "feed") == first


def test_reordered_rows_keep_features(run):
    """Reordered manifest rows index nothing again and give the same files."""
    _index_and_feed(run)
    split, feed = _files(run.state, "split"), _files(run.state, "feed")
    manifest = run.state / "export" / "manifest.tsv"
    lines = manifest.read_text().splitlines(keepends=True)
    manifest.write_text("".join(reversed(lines)))
    assert _to_do(_index_and_feed(run)) == [0]
    assert _files(run.state, "split") == split
    assert _files(run.state, "feed") == feed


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
        (("select@2024",), {}, "invalid choice: 'select@2024'"),
        (("2024",), {}, "invalid choice: '2024'"),
        (("collection",), {}, "invalid choice: 'collection'"),
        (("index", "--deadline", "0"), {}, "not a positive number of seconds: 0"),
        (
            ("index",),
            {"years": [2023, 2023]},
            "years must be a list of at most 100 unique 4-digit",
        ),
        (
            ("feed",),
            {"years": "2023"},
            "years must be a list of at most 100 unique 4-digit",
        ),
        (("feed",), {"variant": "../x"}, "bad variant name '../x'"),
        (("evaluate",), {"variants": ["moment", "../x"]}, "bad variant name '../x'"),
        (("feed",), {"variant": "moment/../x"}, "bad variant name 'moment/../x'"),
        (("feed",), {"variant": "moment\n"}, "bad variant name 'moment\\n'"),
        (("feed",), {"variant": "moment x"}, "bad variant name 'moment x'"),
        (("feed",), {"variant": ""}, "bad variant name ''"),
        (("feed",), {"variant": "A"}, "bad variant name 'A'"),
        (("feed",), {"variant": "a.b"}, "bad variant name 'a.b'"),
        (("feed",), {"variant": "."}, "bad variant name '.'"),
        (
            ("evaluate",),
            {"books": {"book_years": [2019, 2020]}},
            "need 2 book years, have [2020]",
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


def test_photos_without_index_row_stop_the_run(library, tmp_path):
    """The target evaluate with photos without an index row exits 2 with the count."""
    run = _setup(tmp_path, library)
    proc = run("evaluate", check=False)
    assert proc.returncode == 2
    assert "photos have no index row (" in proc.stderr
    assert "run the target index first" in proc.stderr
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


def test_variant_name_with_dash_and_digits_runs(library, tmp_path):
    """A variant named a-b_2 is accepted and makes the feed."""
    run = _setup(tmp_path, library, variant="a-b_2")
    shutil.copy(run.src / "params" / "moment.yaml", run.src / "params" / "a-b_2.yaml")
    _index_and_feed(run)
    assert _feed_ids(run.state)


def test_years_without_favorites_stop_the_run(library, tmp_path):
    """Book years without favorites in the manifest exit 2 before any split."""
    run = _setup(tmp_path, library)

    def edit(table):
        table["favorite"] = "f"

    _edit_manifest(run.state, edit)
    proc = run("evaluate", check=False)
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
    run("index")
    run("evaluate")
    out = json.loads((run.state / "evaluate" / "moment.json").read_text())
    coverage = out["coverage"][blank]
    assert coverage["without_preview"] == coverage["photos"] > 0


def test_favorites_without_previews_stop_the_run(library, tmp_path):
    """Training years whose favorites all lack previews exit 2 before any split."""
    run = _setup(tmp_path, library)

    def edit(table):
        table.loc[table["favorite"] == "t", "preview"] = ""

    _edit_manifest(run.state, edit)
    proc = run("evaluate", check=False)
    assert proc.returncode == 2
    assert "need 2 years with favorites, have []" in proc.stderr
    assert not (run.state / "split").exists()


def test_book_year_outside_years_stops_the_run(library, tmp_path):
    """A training year that is not in years exits 2 before any split."""
    years = library[1]["years"]
    run = _setup(
        tmp_path, library, years=years[1:], books={"book_years": years[:-1]}
    )  # fmt: skip
    proc = run("evaluate", check=False)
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

    out = _index_and_feed(run)
    assert (
        f"split {year}: {len(inside)} photos from {window[0]} to {window[1]}\n" in out
    )
    assert _to_do(out) == [len(others) + len(cut)]
    assert _indexed(run.state) == others | cut
    ids = _feed_ids(run.state) & set(rows["fileid"])
    assert ids
    assert ids <= set(inside["fileid"])
    windowed = _files(run.state, "feed")

    _edit_params(run.state, window={})
    out = _index_and_feed(run)
    assert f"split {year}: {len(rows)} photos\n" in out
    assert _to_do(out) == [len(full) - len(cut)]
    assert _indexed(run.state) == others | full

    _edit_params(run.state, window={year: window})
    assert _to_do(_index_and_feed(run)) == [0]
    assert _indexed(run.state) == others | full
    assert _files(run.state, "feed") == windowed


def test_empty_window_runs_like_no_window(library, tmp_path):
    """A window key without entries is the same as no window."""
    run = _setup(tmp_path, library, window=None)
    _index_and_feed(run)
    results = json.loads((run.state / "feed" / "results.json").read_text())
    assert {r["year"] for r in results["results"]} == set(run.truth["years"])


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
    proc = run("evaluate", check=False)
    assert proc.returncode == 2
    assert "select.surprise of moment must be a number in 0..1" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (run.state / "split").exists()


@pytest.mark.parametrize("tau", [0, 1.5, -0.2, "x", None, True, [0.9]])
def test_tau_outside_zero_to_one_stops_the_run(library, tmp_path, tau):
    """A motives.tau that is no number in (0, 1] exits 2 before any split."""
    run = _setup(tmp_path, library, variants=["motive"])
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["motives"]["tau"] = tau
    path.write_text(yaml.safe_dump(config))
    proc = run("evaluate", check=False)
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
    run = _setup(tmp_path, library, variants=["motive"])
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["motives"]["copy"] = copy
    path.write_text(yaml.safe_dump(config))
    proc = run("evaluate", check=False)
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
    run = _setup(tmp_path, library, variants=["motive"])
    path = run.src / "params" / "motive.yaml"
    config = yaml.safe_load(path.read_text())
    config["select"][key] = value
    path.write_text(yaml.safe_dump(config))
    proc = run("evaluate", check=False)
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
