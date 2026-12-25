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

import pandas as pd
import pytest
import yaml
from conftest import FEATURES, MODEL, REPO

from photosieve import data, features, index, run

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
    """Return a state, the manifest, one year and the features of its previews."""
    lib, truth = library
    year = truth["years"][1]
    manifest = data.read_manifest(lib / "manifest.tsv")
    feats = {**FEATURES, "weights": "", "previews": str(lib / "previews")}
    return tmp_path, manifest, year, feats


def _rows(state):
    with closing(sqlite3.connect(state / index.FILE)) as con:
        return con.execute("SELECT COUNT(*) FROM photo").fetchone()[0]


def _previews(manifest, year):
    rows = manifest[manifest["year"] == year]
    return int((rows["preview"] != "").sum())


class TestYears:
    """years must be a list of unique 4-digit years."""

    @pytest.mark.parametrize(
        "params",
        [{}, {"years": []}, {"years": 2024}, {"years": "2024"}, {"years": [2024, 2024]},
         {"years": ["2024"]}, {"years": [True]}, {"years": [20245]}, {"years": None},
         {"years": list(range(2000, 2101))}],
    )  # fmt: skip
    def test_bad_years_fail(self, params):
        """A value that is no list of 1 to 100 unique 4-digit years fails."""
        rule = (
            "^years must (be a list of at most 100 unique 4-digit years|not be empty)$"
        )
        with pytest.raises(ValueError, match=rule):
            run._check_years(params)

    @pytest.mark.parametrize("years", [[2024], [2026, 2022, 2023]])
    def test_good_years_pass(self, years):
        """A list of unique 4-digit years in any order passes."""
        run._check_years({"years": years})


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
    return run.taste(
        state, "moment", {}, feed, years, WHERE, books, MODEL, TODAY, check
    )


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
        monkeypatch.setattr(run, "report", lambda name, result: f"report {name}")
        monkeypatch.setattr(index, "load_year", lambda state, y, model: y)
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
        assert (out / "taste.txt").read_text() == "report moment\n"
        assert capsys.readouterr().out == "report moment\n"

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
        monkeypatch.setattr(index, "load_year", lambda state, y, model: y)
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


class TestSplit:
    """The split step with the window of the params file."""

    def test_window_from_params(self, library, tmp_path, capsys):
        """A window of the year in the params file limits the split."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][1]
        days = manifest.loc[manifest["year"] == year, "datetaken"].dt.strftime(
            "%Y-%m-%d"
        )
        first, last = sorted(days.unique())[1:3]
        params = yaml.safe_load(f"window:\n  {year}: [{first}, {last}]\n")
        window = run._window(params["window"], year)
        assert window == (first, last)
        assert run._window(params["window"], year + 1) is None
        run.split(manifest, year, tmp_path, window)
        n = int(((days >= first) & (days <= last)).sum())
        assert 0 < n < len(days)
        assert (
            capsys.readouterr().out
            == f"split {year}: {n} photos from {first} to {last}\n"
        )
        assert len(data.read_list(tmp_path / "split" / f"{year}.list.tsv")) == n


class TestIndexOrder:
    """The index run takes the newest year first, so its feed comes first."""

    def test_newest_year_first_then_fileid(self, stage, monkeypatch):
        """The files reach the index by year, newest first, then by fileid."""
        state, manifest, _, feats = stage
        seen = []

        def update(con, files, *args):
            seen.append(files["fileid"].tolist())
            return 0

        monkeypatch.setattr(index, "update", update)
        years = sorted(manifest["year"].unique().tolist())
        run.index_photos(manifest, {"years": years}, feats, state)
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


class TestIndexWindow:
    """The window of a year limits the photos that the index run takes."""

    def test_window_run_then_full_run(self, stage):
        """A windowed run indexes the window only; a full run adds the rest."""
        state, manifest, year, feats = stage
        rows = data.year_rows(manifest, year)
        first, last = sorted(rows["datetaken"].dt.strftime("%Y-%m-%d").unique())[1:3]
        inside = data.year_rows(manifest, year, (first, last))
        n_in = int((inside["preview"] != "").sum())
        windowed = {"years": [year], "window": {year: [first, last]}}
        run.index_photos(manifest, windowed, feats, state)
        assert 0 < _rows(state) == n_in < _previews(manifest, year)
        run.index_photos(manifest, {"years": [year]}, feats, state)
        assert _rows(state) == _previews(manifest, year)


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
        state, manifest, year, feats = stage
        monkeypatch.setattr(index, "BATCH_SIZE", 4)
        now = [0.0]
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: now[0]))
        params = {"years": [year]}
        code = run.index_photos(
            manifest, params, feats, state, 15, lambda: Clocked(now)
        )
        assert code == 0
        assert _rows(state) == 8
        n = _previews(manifest, year)
        assert f"index: stopped after 20 s; {n - 8} photos left" in (
            capsys.readouterr().out
        )
        run.index_photos(manifest, params, feats, state, None, lambda: Clocked(now))
        assert _rows(state) == n
        assert "index: done in" in capsys.readouterr().out

    def test_slow_model_load_keeps_the_first_batches(self, stage, monkeypatch):
        """A model load longer than the deadline still leaves time for batches."""
        state, manifest, year, feats = stage
        monkeypatch.setattr(index, "BATCH_SIZE", 4)
        now = [0.0]
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: now[0]))

        def load():
            now[0] += 100
            return Clocked(now)

        run.index_photos(manifest, {"years": [year]}, feats, state, 15, load)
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
        state, manifest, year, feats = stage
        src = state / "src"
        (src / "params").mkdir(parents=True)
        (src / "params" / "features.yaml").write_text(
            yaml.safe_dump({"features": feats})
        )
        home = state / "state"
        (home / "export").mkdir(parents=True)
        shutil.copy(library[0] / "manifest.tsv", home / "export" / "manifest.tsv")
        (home / "params.yaml").write_text(yaml.safe_dump({"years": [year]}))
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
        n = _previews(manifest, year)
        assert re.search(rf"index: stopped after \d+ s; {n - 4} photos left", out)
        assert _rows(home) == 4
        run.index_photos(manifest, {"years": [year]}, feats, home)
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
