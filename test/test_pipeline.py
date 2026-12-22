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
from photosieve.feed import PHOTO_COLUMNS

pytestmark = pytest.mark.slow


def _setup(root, library, min_favorites=50, **changes):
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
    feed = yaml.safe_load((src / "params" / "feed.yaml").read_text())
    feed["taste"]["min_favorites"] = min_favorites
    (src / "params" / "feed.yaml").write_text(yaml.safe_dump(feed))
    state = root / "state"
    (state / "export").mkdir(parents=True)
    shutil.copy(lib / "manifest.tsv", state / "export" / "manifest.tsv")
    params = yaml.safe_load((REPO / "params.yaml").read_text())
    params["years"] = truth["years"]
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


def test_an_empty_export_replaces_the_last_feed(library, tmp_path):
    """A user who has no photo left gets a feed without a result."""
    run = _setup(tmp_path, library)
    _index_and_feed(run)
    (run.state / "export" / "manifest.tsv").write_text("")
    run("feed", "--check")
    files = _files(run.state, "feed")
    assert json.loads(files["results.json"]) == {"results": []}
    assert files["photos.tsv"].decode().split() == list(PHOTO_COLUMNS)


@pytest.mark.parametrize(
    ("target", "changes", "message"),
    [
        (("select@2024",), {}, "invalid choice: 'select@2024'"),
        (("2024",), {}, "invalid choice: '2024'"),
        (("collection",), {}, "invalid choice: 'collection'"),
        (("evaluate",), {}, "invalid choice: 'evaluate'"),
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
        (("feed", "--check"), {"variant": "../x"}, "bad variant name '../x'"),
        (("feed",), {"variant": "moment/../x"}, "bad variant name 'moment/../x'"),
        (("feed",), {"variant": "moment\n"}, "bad variant name 'moment\\n'"),
        (("feed",), {"variant": "moment x"}, "bad variant name 'moment x'"),
        (("feed",), {"variant": ""}, "bad variant name ''"),
        (("feed",), {"variant": "A"}, "bad variant name 'A'"),
        (("feed",), {"variant": "a.b"}, "bad variant name 'a.b'"),
        (("feed",), {"variant": "."}, "bad variant name '.'"),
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


def test_feed_check_finds_the_planted_taste(library, tmp_path):
    """The flag --check writes the verdict; the planted taste passes and scores."""
    run = _setup(tmp_path, library, min_favorites=10)
    run("index")
    first = run("feed").stdout
    assert "feed: the taste check is due and waits for --check" in first
    assert "score quality" in first
    assert not (run.state / "feed" / "taste.json").exists()
    out = run("feed", "--check").stdout
    verdict = json.loads((run.state / "feed" / "taste.json").read_text())
    assert verdict["book_years"] == run.truth["years"]
    assert verdict["decision"]["pass"]
    assert verdict["model"] == {"sha256": run.model.sha256, "version": 1}
    report = (run.state / "feed" / "taste.txt").read_text()
    assert report.startswith("variant moment, test years ")
    assert report in out
    assert "score taste" in out
    again = run("feed", "--check").stdout
    assert "test years" not in again
    assert "waits" not in again
    assert "score taste" in again
    assert json.loads((run.state / "feed" / "taste.json").read_text()) == verdict


def test_feed_check_without_book_years_keeps_quality(library, tmp_path):
    """Without 3 book years the verdict names the reason; the feed keeps quality."""
    run = _setup(tmp_path, library, min_favorites=14)
    run("index")
    out = run("feed", "--check").stdout
    verdict = json.loads((run.state / "feed" / "taste.json").read_text())
    books = verdict["book_years"]
    assert len(books) < 3
    assert verdict["reason"] == f"need at least 3 book years, have {books}"
    assert "score quality" in out


def test_variant_name_with_dash_and_digits_runs(library, tmp_path):
    """A variant named a-b_2 is accepted and makes the feed."""
    run = _setup(tmp_path, library, variant="a-b_2")
    shutil.copy(run.src / "params" / "moment.yaml", run.src / "params" / "a-b_2.yaml")
    _index_and_feed(run)
    assert _feed_ids(run.state)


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
    (run.state / "scopes.yaml").write_text(yaml.safe_dump({"scopes": [scope]}))
    run("feed")
    summary = json.loads((run.state / "feed" / "results.json").read_text())
    assert list(summary) == ["results"]
    assert {r["scope"] for r in summary["results"]} == {"days"}
    assert {r["year"] for r in summary["results"]} == set(run.truth["years"])
    (run.state / "scopes.yaml").write_text("book_years: [2024]")
    proc = run("feed", check=False)
    assert proc.returncode == 2
    assert "scopes.yaml must hold exactly the key scopes" in proc.stderr
