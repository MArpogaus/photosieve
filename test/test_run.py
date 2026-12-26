"""Tests of photosieve.run: the checks, the taste verdict and the index stop."""

import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
from contextlib import closing
from dataclasses import asdict
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import FEATURES, MODEL, REPO, load_years, variant

from photosieve import data, features, feed, index, run
from photosieve.scopes import LIBRARY, Scope, read_scopes
from photosieve.trips import locate

WAIT = 60


class Clocked(features.ThumbEmbedder):
    """Thumb embedder that moves a fake clock by ten seconds per batch."""

    def __init__(self, now: list[float]):
        self.now = now

    def __call__(self, images):
        """Embed the images and move the clock."""
        self.now[0] += 10
        return super().__call__(images)


@pytest.fixture
def stage(library, tmp_path):
    """Return a state, the manifest and the features of its previews."""
    lib, _ = library
    manifest = data.read_manifest(lib / "manifest.tsv")
    feats = {**FEATURES, "weights": "", "previews": str(lib / "previews")}
    return tmp_path, manifest, feats


def _rows(state):
    with closing(sqlite3.connect(state / index.FILE)) as con:
        return con.execute("SELECT COUNT(*) FROM photo").fetchone()[0]


def _previews(manifest):
    return int((manifest["preview"] != "").sum())


class TestBookYears:
    """A book year has enough favorites that the user did not make in the feed."""

    MANIFEST = pd.DataFrame(
        [(2022, True, True, "p"), (2022, True, False, "p"), (2022, True, False, ""),
         (2023, True, False, ""), (2023, True, False, ""), (2023, True, False, "p"),
         (2024, True, False, "p"), (2024, True, False, "p"), (2024, False, False, "p"),
         (2024, False, False, "p"), (2025, False, False, "p")],
        columns=["year", "favorite", "feed_favorite", "preview"],
    )  # fmt: skip

    @pytest.mark.parametrize(
        ("minimum", "books"),
        [(1, [2022, 2023, 2024]), (2, [2022, 2023, 2024]), (3, [2023]), (4, [])],
    )
    def test_the_threshold_counts_favorites_without_the_feed(self, minimum, books):
        """A feed favorite does not count; a photo without a preview does."""
        assert run.book_years(self.MANIFEST, minimum) == books

    @pytest.mark.parametrize(
        ("minimum", "years"), [(1, [2022, 2023, 2024]), (3, [2022, 2023]), (4, [])]
    )
    def test_the_training_years_count_each_favorite(self, minimum, years):
        """With feed set, a favorite that the user made in the feed counts too."""
        assert run.book_years(self.MANIFEST, minimum, feed=True) == years

    def test_the_years_are_plain_integers(self):
        """The book years go into taste.json, so they are plain sorted integers."""
        found = run.book_years(self.MANIFEST.iloc[::-1], 1)
        assert found == [2022, 2023, 2024]
        assert all(type(y) is int for y in found)


BOOKS = [2022, 2023, 2024]
TODAY = date(2026, 12, 22)
TASTE = {"taste": {"min_favorites": 50, "recheck_days": 7}}
WHERE = pd.DataFrame()
MANIFEST = pd.DataFrame()


def _store(state, **changes):
    verdict = {
        "date": "2026-12-20",
        "model": asdict(MODEL),
        "book_years": BOOKS,
        "decision": {"pass": True},
        **changes,
    }
    (state / "feed").mkdir(exist_ok=True)
    (state / "feed" / "taste.json").write_text(json.dumps(verdict))
    return verdict


def _taste(state, check, books=BOOKS, days=7, missing=None):
    """Run taste; the index lacks ``missing`` of the 100 photos of each year."""
    feed = {"taste": {**TASTE["taste"], "recheck_days": days}}
    missing = missing or {}
    years = {y: run.YearState(100, missing.get(y, 0)) for y in [2021, *BOOKS]}
    ctx = run.Context(state, MANIFEST, {}, feed, years, WHERE, MODEL, TODAY)
    return run.taste(ctx, books, check)


class TestTaste:
    """The feed runs the taste check only when it is due and --check is given."""

    @pytest.fixture
    def checks(self, monkeypatch):
        """Record the years of each taste check; the check passes."""
        calls = []

        def check(years, config, feed, where):
            assert where is WHERE
            calls.append(sorted(years))
            return {"book_years": sorted(years), "decision": {"pass": True}}

        monkeypatch.setattr(run, "taste_check", check)
        monkeypatch.setattr(run, "report", lambda result: "report")
        monkeypatch.setattr(index, "load_year", lambda state, manifest, y, model: y)
        return calls

    def test_a_check_without_a_file_writes_both_files(self, tmp_path, checks, capsys):
        """A due check with --check replaces taste.json and taste.txt."""
        verdict = _taste(tmp_path, True)
        assert checks == [BOOKS]
        assert verdict == {
            "date": "2026-12-22",
            "model": {"sha256": MODEL.sha256, "version": MODEL.version},
            "book_years": BOOKS,
            "decision": {"pass": True},
        }
        out = tmp_path / "feed"
        assert json.loads((out / "taste.json").read_text()) == verdict
        assert (out / "taste.txt").read_text() == "report\n"
        assert capsys.readouterr().out == "report\n"

    def test_without_the_flag_the_check_waits(self, tmp_path, checks, capsys):
        """A due check without --check does not run; no verdict means quality."""
        assert _taste(tmp_path, False) is None
        assert checks == []
        assert capsys.readouterr().out == (
            "feed: the taste check is due and waits for --check\n"
        )
        assert not (tmp_path / "feed").exists()

    def test_without_the_flag_the_stored_verdict_stays(self, tmp_path, checks, capsys):
        """A due check without --check keeps the stored verdict as it is."""
        stored = _store(tmp_path, book_years=[2023, 2024, 2025])
        text = (tmp_path / "feed" / "taste.json").read_text()
        assert _taste(tmp_path, False) == stored
        assert checks == []
        assert "waits for --check" in capsys.readouterr().out
        assert (tmp_path / "feed" / "taste.json").read_text() == text

    @pytest.mark.parametrize(
        ("missing", "waits"),
        [({2023: 6}, True), ({2023: 5}, False), ({2021: 100}, False)],
    )
    def test_the_check_waits_for_the_index_of_its_book_years(
        self, tmp_path, checks, capsys, missing, waits
    ):
        """With more than 5 % of a book year missing, a due check stores nothing."""
        stored = _store(tmp_path, date="2026-12-01")
        text = (tmp_path / "feed" / "taste.json").read_text()
        verdict = _taste(tmp_path, True, missing=missing)
        assert checks == ([] if waits else [BOOKS])
        assert (verdict == stored) is waits
        assert ((tmp_path / "feed" / "taste.json").read_text() == text) is waits
        assert (tmp_path / "feed" / "taste.txt").exists() is not waits
        if waits:
            assert capsys.readouterr().out == (
                "feed: the taste check is due and waits for the index\n"
            )

    @pytest.mark.parametrize(
        "model",
        [
            {"sha256": "x", "version": MODEL.version},
            {"sha256": MODEL.sha256, "version": MODEL.version + 1},
            None,
        ],
    )
    @pytest.mark.parametrize("check", [False, True])
    def test_a_verdict_of_another_model_counts_as_none(
        self, tmp_path, checks, model, check
    ):
        """While the check waits, a verdict of other features gives no taste."""
        _store(tmp_path, model=model)
        assert _taste(tmp_path, check, missing={2023: 100}) is None
        assert checks == []

    @pytest.mark.parametrize(
        ("changes", "due"),
        [
            ({}, False),
            ({"date": "2026-12-16"}, False),
            ({"date": "2026-12-15"}, True),
            ({"date": "2025-12-22"}, True),
            ({"book_years": [2023, 2024]}, True),
            ({"book_years": [2021, *BOOKS]}, True),
            ({"model": {"sha256": "x", "version": MODEL.version}}, True),
            ({"model": {"sha256": MODEL.sha256, "version": MODEL.version + 1}}, True),
            ({"date": "soon"}, True),
            ({"date": None}, True),
        ],
    )
    def test_the_check_is_due_for_other_years_another_model_or_age(
        self, tmp_path, checks, capsys, changes, due
    ):
        """It is due for other book years, another model or 7 days of age."""
        stored = _store(tmp_path, **changes)
        verdict = _taste(tmp_path, True)
        assert checks == ([BOOKS] if due else [])
        assert (verdict["date"] == "2026-12-22") is due
        if not due:
            assert verdict == stored
            assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(("days", "due"), [(2, True), (3, False)])
    def test_the_age_comes_from_the_feed_params(self, tmp_path, checks, days, due):
        """taste.recheck_days of params/feed.yaml sets the age of a due check."""
        _store(tmp_path)
        _taste(tmp_path, True, days=days)
        assert checks == ([BOOKS] if due else [])

    @pytest.mark.parametrize("content", ["{", "[]", '"text"', '{"book_years": []}'])
    def test_a_broken_file_makes_the_check_due(self, tmp_path, checks, content):
        """A taste.json that holds no verdict counts as none."""
        (tmp_path / "feed").mkdir()
        (tmp_path / "feed" / "taste.json").write_text(content)
        assert _taste(tmp_path, True, [])["book_years"] == []
        assert checks == [[]]

    def test_too_few_book_years_give_a_reason(self, tmp_path, monkeypatch):
        """Fewer than 3 book years fail the check with the reason in both files."""
        monkeypatch.setattr(index, "load_year", lambda state, manifest, y, model: y)
        verdict = _taste(tmp_path, True, BOOKS[1:])
        reason = "need at least 3 book years, have [2023, 2024]"
        assert verdict["reason"] == reason
        assert "decision" not in verdict
        out = tmp_path / "feed"
        assert json.loads((out / "taste.json").read_text()) == verdict
        assert (out / "taste.txt").read_text() == (
            f"book years [2023, 2024]: no taste check: {reason}\n"
        )

    def test_a_failed_fit_gives_a_reason(self, tmp_path, checks, monkeypatch):
        """A fit that fails is a verdict that does not pass."""

        def fail(years, config, feed, where):
            raise ValueError("need 2 years with favorites, have []")

        monkeypatch.setattr(run, "taste_check", fail)
        verdict = _taste(tmp_path, True)
        assert verdict["reason"] == "need 2 years with favorites, have []"
        assert verdict["book_years"] == BOOKS
        assert not run._passes(verdict, "decision")


class TestIndexOrder:
    """The index run takes the newest year first, so its feed comes first."""

    def test_newest_year_first_then_fileid(self, stage, monkeypatch):
        """The files reach the index by year, newest first, then by fileid."""
        state, manifest, feats = stage
        seen = []

        def update(con, files, *args):
            seen.append(files["fileid"].tolist())
            return 0

        monkeypatch.setattr(index, "update", update)
        years = sorted(manifest["year"].unique().tolist())
        run.index_photos(manifest, feats, state)
        year = manifest.set_index("fileid")["year"]
        order = [(-int(year[f]), f) for f in seen[0]]
        assert order == sorted(order)
        assert len({int(year[f]) for f in seen[0]}) == len(years)


class TestContract:
    """The target contract prints the contract number."""

    def test_contract_prints_the_number(self, tmp_path, monkeypatch, capsys):
        """It needs no params, no manifest and no index."""
        monkeypatch.chdir(tmp_path)
        assert run.main(["contract"]) == 0
        assert capsys.readouterr().out == f"{run.CONTRACT}\n"

    def test_golden_contract_is_the_engine_contract(self):
        """golden/contract.txt holds the contract that rueckschau checks."""
        golden = REPO / "test" / "golden" / "contract.txt"
        assert golden.read_text() == f"{run.CONTRACT}\n"


class TestTargets:
    """The targets of the driver: index, feed and contract."""

    @pytest.mark.parametrize("target", ["evaluate", "collection"])
    def test_old_target_is_a_usage_error(self, target, capsys):
        """A target that went exits 2 before it reads the state."""
        with pytest.raises(SystemExit) as stopped:
            run.main([target])
        assert stopped.value.code == 2
        assert f"invalid choice: '{target}'" in capsys.readouterr().err

    @pytest.mark.parametrize(("argv", "check"), [([], False), (["--check"], True)])
    def test_feed_takes_the_check_flag(self, monkeypatch, tmp_path, argv, check):
        """Only --check lets the feed run a due taste check."""
        seen = []
        monkeypatch.setattr(run, "run", lambda args, src, state: seen.append(args))
        monkeypatch.chdir(tmp_path)
        run.main(["feed", *argv])
        assert [(a.target, a.check) for a in seen] == [("feed", check)]


class TestStopper:
    """The stop rule of the index run: a deadline or SIGTERM."""

    def test_term_sets_the_stop_and_the_old_handler_returns(self):
        """SIGTERM inside the block sets the stop; after it the old handler acts."""
        seen = []
        old = signal.signal(signal.SIGTERM, lambda *_: seen.append(True))
        try:
            with run._stopper(None) as stop:
                assert not stop()
                os.kill(os.getpid(), signal.SIGTERM)
                assert stop()
            assert seen == []
            os.kill(os.getpid(), signal.SIGTERM)
            assert seen == [True]
        finally:
            signal.signal(signal.SIGTERM, old)

    def test_deadline_sets_the_stop(self, monkeypatch):
        """The stop holds from the deadline on, counted from the first question."""
        now = [100.0]
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: now[0]))
        with run._stopper(5.0) as stop:
            now[0] = 200.0
            assert not stop()
            now[0] = 204.9
            assert not stop()
            now[0] = 205.0
            assert stop()

    @pytest.mark.parametrize("value", ["0", "-1", "x", "inf", "nan", ""])
    def test_bad_deadline_is_a_usage_error(self, value, capsys):
        """A deadline that is no positive number of seconds exits 2."""
        with pytest.raises(SystemExit) as stopped:
            run.main(["index", "--deadline", value])
        assert stopped.value.code == 2
        assert f"not a positive number of seconds: {value}" in capsys.readouterr().err

    @pytest.mark.parametrize(("value", "seconds"), [("1", 1.0), ("0.5", 0.5)])
    def test_good_deadline_is_read(self, value, seconds):
        """A positive number of seconds passes as a float."""
        assert run._seconds(value) == seconds


class TestDeadline:
    """A deadline ends the index run after the current batch."""

    def test_deadline_keeps_whole_batches(self, stage, monkeypatch, capsys):
        """The run stops after the batch that passes the deadline; the next one ends."""
        state, manifest, feats = stage
        monkeypatch.setattr(index, "BATCH_SIZE", 4)
        now = [0.0]
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: now[0]))
        code = run.index_photos(manifest, feats, state, 15, lambda: Clocked(now))
        assert code == 0
        assert _rows(state) == 8
        n = _previews(manifest)
        assert f"index: stopped after 20 s; {n - 8} photos left" in (
            capsys.readouterr().out
        )
        run.index_photos(manifest, feats, state, None, lambda: Clocked(now))
        assert _rows(state) == n
        assert "index: done in" in capsys.readouterr().out

    def test_slow_model_load_keeps_the_first_batches(self, stage, monkeypatch):
        """A model load longer than the deadline still leaves time for batches."""
        state, manifest, feats = stage
        monkeypatch.setattr(index, "BATCH_SIZE", 4)
        now = [0.0]
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: now[0]))

        def load():
            now[0] += 100
            return Clocked(now)

        run.index_photos(manifest, feats, state, 15, load)
        assert _rows(state) == 8


SLOW = """
import sys
import time
from pathlib import Path

from photosieve import features, index, run

index.BATCH_SIZE = 4
started, go = Path(sys.argv[1]), Path(sys.argv[2])


class Slow(features.ThumbEmbedder):
    def __call__(self, images):
        started.touch()
        end = time.monotonic() + {wait}
        while not go.exists() and time.monotonic() < end:
            time.sleep(0.01)
        return super().__call__(images)


run.make_embedder = lambda *args: Slow()
sys.exit(run.main(["index"]))
"""


class TestTerm:
    """SIGTERM ends a real index process after the current batch with code 0."""

    def test_term_finishes_the_batch_and_exits_0(self, stage, library):
        """The process commits its batch and exits 0; the next run does the rest."""
        state, manifest, feats = stage
        src = state / "src"
        (src / "params").mkdir(parents=True)
        (src / "params" / "features.yaml").write_text(
            yaml.safe_dump({"features": feats})
        )
        home = state / "state"
        (home / "export").mkdir(parents=True)
        shutil.copy(library[0] / "manifest.tsv", home / "export" / "manifest.tsv")
        script = state / "slow.py"
        script.write_text(textwrap.dedent(SLOW).format(wait=WAIT))
        started, go = state / "started", state / "go"
        env = {**os.environ, "PHOTOSIEVE_SRC": str(src)}
        proc = subprocess.Popen(
            [sys.executable, str(script), str(started), str(go)],
            cwd=home, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )  # fmt: skip
        try:
            end = time.monotonic() + WAIT
            while not started.exists() and time.monotonic() < end:
                time.sleep(0.01)
            assert started.exists()
            proc.send_signal(signal.SIGTERM)
            go.touch()
            out, err = proc.communicate(timeout=WAIT)
        finally:
            proc.kill()
        assert proc.returncode == 0, err
        n = _previews(manifest)
        assert re.search(rf"index: stopped after \d+ s; {n - 4} photos left", out)
        assert _rows(home) == 4
        run.index_photos(manifest, feats, home)
        assert _rows(home) == n


def test_a_trip_waits_for_the_year_of_its_key():
    """Its first year counts before the index holds a photo of it."""
    trip = {
        "by": "trip",
        "key": "2019-12-30-2",
        "start": "2020-01-02",
        "end": "2020-01-29",
    }
    assert list(run._years_of(trip)) == [2019, 2020]


FEED = yaml.safe_load((REPO / "params" / "feed.yaml").read_text())
TEMPLATE = yaml.safe_load((REPO / "scopes.yaml").read_text())


@pytest.fixture
def home(state, library, tmp_path):
    """A copy of the session state and the years of the library."""
    root = tmp_path / "state"
    shutil.copytree(state, root)
    years = library[1]["years"]
    return root, years


@pytest.fixture
def src(tmp_path):
    """An image directory whose book years need only 10 favorites."""
    root = tmp_path / "src"
    shutil.copytree(REPO / "params", root / "params")
    shutil.copy(REPO / "scopes.yaml", root / "scopes.yaml")
    content = {**FEED, "taste": {**FEED["taste"], "min_favorites": 10}}
    (root / "params" / "feed.yaml").write_text(yaml.safe_dump(content))
    return root


def _scopes():
    return read_scopes(TEMPLATE)


def _states(years, missing=None, photos=None):
    """Say that the index lacks ``missing`` of the photos of each year, 100 each."""
    missing, photos = missing or {}, photos or {}
    return {y: run.YearState(photos.get(y, 100), missing.get(y, 0)) for y in years}


def _make(
    root, years, scopes=None, today=TODAY, verdict=None, missing=None, photos=None,
    manifest=None,
):  # fmt: skip
    config = variant("moment")
    scopes = _scopes() if scopes is None else scopes
    states, training = _states(years, missing, photos), list(years[:-1])
    if manifest is None:
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
    where = locate(manifest, 20)
    ctx = run.Context(root, manifest, config, FEED, states, where, MODEL, today)
    return run.make_feed(ctx, training, scopes, verdict)


PASS = {"decision": {"pass": True}}


class TestLastFeed:
    """A feed does not replace the last one while the index lost a year of it."""

    @staticmethod
    def _files(root):
        names = ("results.json", "photos.tsv")
        return [(root / "feed" / name).read_text() for name in names]

    @staticmethod
    def _forget(root, years):
        """Drop the index rows of some years."""
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
        with closing(sqlite3.connect(root / index.FILE)) as con:
            for year in years:
                fileids = manifest.loc[manifest["year"] == year, "fileid"]
                con.executemany(
                    "DELETE FROM photo WHERE fileid = ?", [(int(f),) for f in fileids]
                )
            con.commit()

    def test_a_lost_index_keeps_the_last_feed(self, home, library, capsys):
        """Without its index the feed exits 1, names the counts and writes nothing."""
        root, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        args = (manifest, REPO, root, MODEL, _scopes(), False)
        assert run._feed(*args) == 0
        before = self._files(root)
        capsys.readouterr()
        (root / index.FILE).unlink()
        assert run.run(SimpleNamespace(target="feed", check=False), REPO, root) == 1
        out, err = capsys.readouterr()
        n = int((manifest["preview"] != "").sum())
        assert err == (
            f"photosieve: the last feed stays: {n} of {n} photos have no index row, "
            f"among them all photos of its years {years}\n"
        )
        assert "score" not in out
        assert self._files(root) == before

    @pytest.mark.parametrize(
        ("lost", "photos", "code"), [(25, 25, 0), (27, 27, 1), (99, 100, 0)]
    )
    def test_the_floor_is_five_percent_of_all_photos(self, home, lost, photos, code):
        """The share counts the photos of all years, 100 in each of the 5 others.

        A year with one index row is not lost. More results in fewer years do
        not replace the last feed.
        """
        root, years = home
        assert len(years) == 6
        assert _make(root, years) == 0
        before = self._files(root)
        self._forget(root, years[:1])
        months = [*_scopes(), Scope("m", "year", 1, 5)]
        missing, size = {years[0]: lost}, {years[0]: photos}
        assert _make(root, years, months, missing=missing, photos=size) == code
        assert (self._files(root) == before) is bool(code)

    def test_a_waiting_year_outside_the_last_feed_keeps_nothing(self, home):
        """Fewer results per year are fine while the first index goes on."""
        root, years = home
        self._forget(root, years[:1])
        missing = {years[0]: 100}
        months = [*_scopes(), Scope("m", "year", 1, 5)]
        assert _make(root, years, months, missing=missing) == 0
        before = self._files(root)
        assert _make(root, years, missing=missing) == 0
        assert self._files(root) != before

    def test_a_growing_index_adds_years_each_night(self, home):
        """A new user gets the feed of each night, from no file or an empty one."""
        root, years = home
        half = years[: len(years) // 2]
        whole = root / "whole.sqlite"
        shutil.copy(root / index.FILE, whole)
        for gone in (years, half):
            shutil.copy(whole, root / index.FILE)
            self._forget(root, gone)
            assert _make(root, years, missing=dict.fromkeys(gone, 100)) == 0
            results = json.loads(self._files(root)[0])["results"]
            assert {r["year"] for r in results} == set(years) - set(gone)

    def test_other_scopes_replace_the_last_feed_during_the_first_index(self, home):
        """Scopes with results in fewer years take effect in the next night."""
        root, years = home
        self._forget(root, years[:3])
        missing = dict.fromkeys(years[:3], 100)
        assert _make(root, years, missing=missing) == 0
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none], missing=missing) == 0
        assert json.loads(self._files(root)[0]) == {"results": []}

    def test_a_deleted_year_leaves_the_feed_during_the_first_index(self, home):
        """A year without photos in the manifest does not keep the last feed."""
        root, years = home
        self._forget(root, years[:3])
        missing = dict.fromkeys(years[:3], 100)
        assert _make(root, years, missing=missing) == 0
        assert _make(root, years[:-1], missing=missing) == 0
        results = json.loads(self._files(root)[0])["results"]
        assert {r["year"] for r in results} == set(years[3:-1])

    def test_more_years_do_not_hide_a_lost_year(self, home):
        """The feed of a new index with other scopes replaces no lost year."""
        root, years = home
        whole = root / "whole.sqlite"
        shutil.copy(root / index.FILE, whole)
        self._forget(root, years[2:])
        assert _make(root, years, missing=dict.fromkeys(years[2:], 100)) == 0
        before = self._files(root)
        shutil.copy(whole, root / index.FILE)
        self._forget(root, years[:2])
        assert _make(root, years, missing=dict.fromkeys(years[:2], 100)) == 1
        assert self._files(root) == before

    def test_other_scopes_with_a_complete_index_replace_the_last_feed(self, home):
        """With each index row, a feed without a result replaces a full one."""
        root, years = home
        assert _make(root, years) == 0
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none]) == 0
        assert json.loads(self._files(root)[0]) == {"results": []}

    @pytest.mark.parametrize("text", ["", "[]", '{"results": [1]}', "{}"])
    def test_a_broken_file_is_no_last_feed(self, home, text):
        """A results.json that holds no results does not stop the feed."""
        root, years = home
        (root / "feed").mkdir()
        (root / "feed" / "results.json").write_text(text)
        self._forget(root, years)
        assert _make(root, years, missing=dict.fromkeys(years, 100)) == 0

    def test_people_stay_open_and_hold_no_year_of_the_last_feed(self, tmp_path):
        """People can always grow, and their span names years without photos."""
        result = {"by": "people", "key": "a1b2c3d4e5f6", "start": "2001-01-01"}
        result |= {"end": "2009-01-01", "year": 2009}
        year = {"by": "year", "key": "2020", "end": "2020-12-31"}
        assert feed.is_open(result, TODAY)
        (tmp_path / "feed").mkdir()
        path = tmp_path / "feed" / "results.json"
        path.write_text(json.dumps({"results": [result, year]}))
        assert run._last_years(tmp_path) == {2020}


class TestMakeFeed:
    """The target feed writes results.json and photos.tsv."""

    def test_quality_without_a_passed_check(self, home, capsys):
        """Without a passed taste check every year has the quality score."""
        root, years = home
        assert _make(root, years) == 0
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert list(summary) == ["results"]
        results = summary["results"]
        assert {r["score"] for r in results} == {"quality"}
        ids = [r["id"] for r in results]
        assert len(ids) == len(set(ids))
        assert {f"year:{y}" for y in years} <= set(ids)
        photos = pd.read_csv(root / "feed" / "photos.tsv", sep="\t")
        assert list(photos.columns) == list(feed.PHOTO_COLUMNS)
        for result in results:
            rows = photos[photos["result"] == result["id"]]
            for name in feed.VIEWS:
                ranks = rows[rows["view"] == name]["rank"].tolist()
                assert ranks == list(range(1, result["views"][name] + 1))
        assert re.fullmatch(
            r"feed: \d+ results in \d+ years, score quality",
            capsys.readouterr().out.strip(),
        )

    def test_taste_after_a_passed_check(self, home, monkeypatch):
        """A passed taste check fits one model on the newest training years."""
        root, years = home
        fits = []
        fit = run.fit
        monkeypatch.setattr(
            run, "fit", lambda train, config: fits.append(train) or fit(train, config)
        )
        assert _make(root, years, verdict=PASS) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert {r["score"] for r in results} == {"taste"}
        n_years = variant("moment")["train"]["n_years"]
        assert [[t.year for t in train] for train in fits] == [years[:-1][-n_years:]]

    def test_failed_fit_keeps_quality(self, home, monkeypatch):
        """A fit that fails leaves the quality score."""
        root, years = home

        def fail(train, config):
            raise ValueError("no favorites")

        monkeypatch.setattr(run, "fit", fail)
        assert _make(root, years, verdict=PASS) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert {r["score"] for r in results} == {"quality"}

    @pytest.mark.parametrize(
        ("verdict", "fits", "kind", "bursts"),
        [
            (PASS, True, "taste", False),
            ({**PASS, "burst": {"pass": True}}, True, "taste", True),
            ({**PASS, "burst": {"pass": 1}}, True, "taste", False),
            ({"decision": {"pass": False}, "burst": {"pass": True}}, True, "quality",
             False),
            ({**PASS, "burst": {"pass": True}}, False, "quality", False),
            ({"burst": {"pass": True}}, True, "quality", False),
            ([], True, "quality", False),
        ],
    )  # fmt: skip
    def test_a_passed_burst_measure_lets_the_taste_pick_the_burst_tops(
        self, home, monkeypatch, verdict, fits, kind, bursts
    ):
        """The taste picks the top of a burst only with a model and both passes."""
        root, years = home
        seen = []
        build = run.structure

        def spy(target, score, kind, rule, feed, taste_bursts):
            seen.append((kind, taste_bursts))
            return build(target, score, kind, rule, feed, taste_bursts)

        def fail(train, config):
            raise ValueError("no favorites")

        monkeypatch.setattr(run, "structure", spy)
        if not fits:
            monkeypatch.setattr(run, "fit", fail)
        assert _make(root, years, verdict=verdict) == 0
        assert set(seen) == {(kind, bursts)}
        assert len(seen) == len(years)

    def test_book_year_with_a_missing_index_row_still_trains(
        self, home, src, library, monkeypatch
    ):
        """A book year with a photo without an index row trains and has results."""
        root, years = home
        (root / "feed").mkdir()
        verdict = {**PASS, "model": asdict(MODEL)}
        (root / "feed" / "taste.json").write_text(json.dumps(verdict))
        fits = []
        fit = run.fit
        monkeypatch.setattr(
            run, "fit", lambda train, config: fits.append(train) or fit(train, config)
        )
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        rows = manifest[(manifest["year"] == years[-1]) & (manifest["preview"] != "")]
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute(
                "DELETE FROM photo WHERE fileid = ?", (int(rows["fileid"].iloc[0]),)
            )
            con.commit()
        assert run._feed(manifest, src, root, MODEL, _scopes(), False) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert years[-1] in {r["year"] for r in results}
        assert {r["score"] for r in results} == {"taste"}
        n_years = variant("moment")["train"]["n_years"]
        assert [[t.year for t in train] for train in fits] == [years[-n_years:]]

    def test_years_with_feed_favorites_train_and_are_not_tested(
        self, home, src, library, monkeypatch
    ):
        """The newest years with favorites of any kind train the feed.

        Without them the taste of a user who works in the feed stops learning.
        """
        root, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        fed = manifest["year"].isin(years[-2:]) & manifest["favorite"]
        manifest = manifest.assign(feed_favorite=fed)
        tested, trained = [], []

        def verdict(ctx, books, check):
            tested.append(books)
            return PASS

        fit = run.fit
        monkeypatch.setattr(run, "taste", verdict)
        monkeypatch.setattr(
            run,
            "fit",
            lambda train, config: trained.append(train) or fit(train, config),
        )
        assert run._feed(manifest, src, root, MODEL, _scopes(), False) == 0
        n_years = variant("moment")["train"]["n_years"]
        assert tested == [years[:-2]]
        assert [[t.year for t in train] for train in trained] == [years[-n_years:]]
        assert all(t.favorite.any() for t in trained[0])

    def test_the_check_loads_book_years_with_a_missing_index_row(
        self, home, monkeypatch
    ):
        """A photo without an index row leaves the check of its year."""
        root, years = home
        loaded = []

        def check(found, config, feed_params, where):
            loaded.extend(found.values())
            return {"decision": {"pass": False}}

        monkeypatch.setattr(run, "taste_check", check)
        monkeypatch.setattr(run, "report", lambda result: "report")
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
        target = index.load_year(root, manifest, years[0], MODEL)
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute("DELETE FROM photo WHERE fileid = ?", (int(target.fileid[0]),))
            con.commit()
        states = _states(years, {years[0]: 1})
        where = pd.DataFrame()
        ctx = run.Context(root, manifest, {}, FEED, states, where, MODEL, TODAY)
        run.taste(ctx, years[:3], True)
        assert [y.year for y in loaded] == years[:3]
        assert target.fileid[0] in loaded[0].missing

    def test_years_without_results_keep_the_types(self, home):
        """A year without a part leaves the file ids of photos.tsv whole."""
        root, years = home
        sizes = {y: len(f.fileid) for y, f in load_years(root).items()}
        big = Scope("big", "year", max(sizes.values()), 5)
        assert _make(root, years, [big, LIBRARY]) == 0
        text = (root / "feed" / "photos.tsv").read_text()
        assert text.startswith("\t".join(feed.PHOTO_COLUMNS) + "\n")
        photos = pd.read_csv(root / "feed" / "photos.tsv", sep="\t")
        assert (photos[["fileid", "keeper"]].dtypes == np.int64).all()
        rows = [line.split("\t") for line in text.splitlines()[1:]]
        assert all(r[3].isdigit() and r[4].isdigit() for r in rows)
        delete = photos["view"] == "delete"
        assert delete.any()
        assert (photos.loc[delete, "keeper"] != photos.loc[delete, "fileid"]).all()
        assert (photos.loc[delete, "keeper"] > 0).all()
        assert (photos.loc[~delete, "keeper"] == 0).all()

    def test_a_delete_row_holds_the_etags_of_the_manifest(self, home, library):
        """A row of delete holds the etags of the photo and its keeper; others none."""
        root, years = home
        assert _make(root, years, [Scope("year", "year", 1, 30), LIBRARY]) == 0
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        etag = manifest.set_index("fileid")["etag"]
        path = root / "feed" / "photos.tsv"
        photos = pd.read_csv(path, sep="\t", keep_default_na=False)
        delete = photos[photos["view"] == "delete"]
        assert set(delete["result"]) == {"library:all"}
        assert delete["etag"].tolist() == etag.loc[delete["fileid"]].tolist()
        assert delete["keeper_etag"].tolist() == etag.loc[delete["keeper"]].tolist()
        rest = photos.loc[photos["view"] != "delete", ["etag", "keeper_etag"]]
        assert (rest == "").all(axis=None)
        when = manifest.set_index("fileid")["datetaken"].loc[photos["fileid"]]
        assert photos["taken"].tolist() == [str(value)[:19] for value in when]

    def test_no_result_writes_the_header(self, home):
        """A feed without results still has the columns of photos.tsv."""
        root, years = home
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none]) == 0
        text = (root / "feed" / "photos.tsv").read_text()
        assert text == "\t".join(feed.PHOTO_COLUMNS) + "\n"
        assert json.loads((root / "feed" / "results.json").read_text()) == {
            "results": []
        }

    def test_failed_check_keeps_quality(self, home):
        """A failed taste check leaves the quality score."""
        root, years = home
        assert _make(root, years, verdict={"decision": {"pass": False}}) == 0
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["score"] for r in summary["results"]} == {"quality"}

    def test_a_result_of_a_period_that_has_not_ended_is_open(self, home):
        """In June, the result of the year is open; the years before are not."""
        root, years = home
        last = max(years)
        scopes = [Scope("year", "year", 1, 30)]
        assert _make(root, years, scopes, date(last, 6, 15)) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert [r["year"] for r in results if r["open"]] == [last]
        assert len(results) == len(years)

    def test_a_result_of_a_year_with_missing_index_rows_is_open(self, home):
        """A later run can add the photos that the index lacks; other years stay."""
        root, years = home
        scopes = [Scope("year", "year", 1, 30), Scope("more", "year", 1, 60)]
        assert _make(root, years, scopes, missing={years[1]: 1}) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert len(results) == 2 * len(years)
        assert all(r["open"] is (r["year"] == years[1]) for r in results)

    def test_files_follow_the_golden_lists(self, home):
        """photos.tsv and results.json hold the columns and keys of golden/."""
        root, years = home
        assert _make(root, years) == 0
        golden = REPO / "test" / "golden"
        columns = (golden / "feed_columns.txt").read_text().split()
        keys = set((golden / "feed_keys.txt").read_text().split())
        header = (root / "feed" / "photos.tsv").read_text().split("\n")[0]
        assert header.split("\t") == list(feed.PHOTO_COLUMNS) == columns
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert results
        for result in results:
            assert keys - {"place", "people"} <= set(result) <= keys
            assert list(result["views"]) == list(feed.VIEWS)

    def test_ids_stay_across_runs(self, home):
        """Two runs on the same data give the same result ids."""
        root, years = home
        _make(root, years)
        first = (root / "feed" / "results.json").read_text()
        _make(root, years)
        assert (root / "feed" / "results.json").read_text() == first

    def test_driver_checks_the_index(self, home, library):
        """The driver counts the photos without an index row, then makes the feed."""
        root, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        assert run._feed(manifest, REPO, root, MODEL, _scopes(), False) == 0
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)

    def test_a_photo_without_an_index_row_drops_out(self, home, library, capsys):
        """A photo without an index row drops out; its year keeps its results."""
        root, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        rows = manifest[(manifest["year"] == years[0]) & (manifest["preview"] != "")]
        first = rows["fileid"].tolist()
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute(f"DELETE FROM photo WHERE fileid = {int(first[0])}")
            con.commit()
        assert run._feed(manifest, REPO, root, MODEL, _scopes(), False) == 0
        assert f"feed: {years[0]} leaves out 1 photo without an index row" in (
            capsys.readouterr().out
        )
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)
        still = {
            r["id"].split(":")[0]: r["year"] for r in summary["results"] if r["open"]
        }
        assert still == {_scopes()[0].name: years[0], "library": years[-1]}
        photos = pd.read_csv(root / "feed" / "photos.tsv", sep="\t")
        assert int(first[0]) not in set(photos["fileid"])
        assert set(first[1:]) & set(photos["fileid"])

    def test_an_unreadable_photo_keeps_no_result_open(self, home, library, capsys):
        """The index has a row for a preview that it cannot read, so none is missing."""
        root, _ = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        first = manifest.loc[manifest["preview"] != "", "fileid"].iloc[0]
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute(f"UPDATE photo SET embedding = NULL WHERE fileid = {first}")
            con.commit()
        assert run._feed(manifest, REPO, root, MODEL, _scopes(), False) == 0
        assert "without an index row" not in capsys.readouterr().out
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert [r["id"] for r in summary["results"] if r["open"]] == ["library:all"]

    def test_the_feed_and_the_check_share_the_trips_of_the_manifest(
        self, trip_library, src, tmp_path, monkeypatch
    ):
        """Both get the trips of the manifest of all years, also without an index."""
        lib, truth = trip_library
        manifest = data.read_manifest(lib / "manifest.tsv")
        found = []
        monkeypatch.setattr(run, "MAX_MISSING", 1.0)
        monkeypatch.setattr(run, "report", lambda result: "report")
        monkeypatch.setattr(
            run, "taste_check", lambda y, c, f, where: found.append(where) or {}
        )
        build = run.structure
        monkeypatch.setattr(
            run, "structure", lambda *args: found.append(args[3]) or build(*args)
        )
        scopes = [Scope("trips", "trip", 1, 25)]
        assert run._feed(manifest, src, tmp_path, MODEL, scopes, True) == 0
        assert len(found) == 1 + len(truth["years"])
        assert all(where is found[0] for where in found)
        starts = {t["start"] for t in truth["trips"]}
        assert set(found[0]["trip"]) - {""} == starts

    def test_index_in_another_directory(self, home, library, tmp_path, monkeypatch):
        """PHOTOSIEVE_INDEX_DIR moves the index out of the state directory."""
        root, years = home
        shared = tmp_path / "shared"
        shared.mkdir()
        (root / index.FILE).rename(shared / index.FILE)
        monkeypatch.setenv("PHOTOSIEVE_INDEX_DIR", str(shared))
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        assert run._feed(manifest, REPO, root, MODEL, _scopes(), False) == 0
        assert not (root / index.FILE).exists()
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)

    def test_a_run_makes_an_open_result_of_a_person(self, home):
        """The feed of the driver holds the people of the metadata."""
        root, years = home
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
        manifest.loc[manifest["year"] == years[0], "people"] = '["Ada"]'
        scope = Scope("people", "people", 1, 10, (("Ada",),))
        assert (
            _make(root, years, [scope], missing={years[1]: 1}, manifest=manifest) == 0
        )
        text = (root / "feed" / "results.json").read_text()
        (result,) = json.loads(text)["results"]
        assert (result["people"], result["open"]) == ("Ada", True)
