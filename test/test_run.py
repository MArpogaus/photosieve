"""Tests of photosieve.run: the checks, the split window and the stop of the index."""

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
from types import SimpleNamespace

import pytest
import yaml
from conftest import FEATURES, MODEL, REPO, variant

from photosieve import data, features, index, models, run
from photosieve.collection import Collection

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


class TestChecks:
    """The checks of the driver before any work."""

    @pytest.fixture
    def checked(self, library):
        """Return manifest, params, variant config and the year to rank."""
        lib, truth = library
        years = truth["years"]
        manifest = data.read_manifest(lib / "manifest.tsv")
        params = {"years": years, "books": {"book_years": years[:-1]}, "window": {}}
        return manifest, params, variant("moment"), years[-1]

    def test_favorites_count_inside_the_window(self, checked):
        """Favorites outside the window of a training year do not count."""
        manifest, params, config, year = checked
        run._check_training(manifest, params, year, config)
        empty = ["2000-01-01", "2000-01-01"]
        params["window"] = dict.fromkeys(params["books"]["book_years"], empty)
        with pytest.raises(ValueError, match="need 2 years with favorites"):
            run._check_training(manifest, params, year, config)

    def test_year_outside_years_fails(self, checked):
        """The year of a collection must be in years."""
        manifest, params, config, _ = checked
        with pytest.raises(ValueError, match=r"\[1999\] must be in years"):
            run._check_training(manifest, params, 1999, config)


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


class TestPreflight:
    """The check before the evaluate run covers every variant and test year."""

    @pytest.fixture
    def evaluate(self, library):
        """Return a function that checks an evaluate run of the library."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        years = truth["years"]
        params = {
            "years": years,
            "books": {"book_years": years[:-1]},
            "assisted": {"assisted_years": []},
            "window": {},
        }
        config = variant("moment")

        def check(configs, window=None):
            params["window"] = window or {}
            run._check_evaluate(manifest, params, configs)

        check.config, check.years, check.params = config, years, params
        return check

    def test_second_variant_is_checked(self, evaluate):
        """A variant after the first that cannot train exits 2."""
        config = evaluate.config
        short = {**config, "train": {**config["train"], "n_years": 1}}
        evaluate({"a": config})
        with pytest.raises(ValueError, match="need 2 book years"):
            evaluate({"a": config, "b": short})

    def test_second_test_year_is_checked(self, evaluate):
        """A test year after the first with too few favorites exits 2."""
        config = evaluate.config
        two = {**config, "train": {**config["train"], "n_years": 2}}
        evaluate({"a": two})
        blank = {evaluate.years[2]: ["2000-01-01", "2000-01-01"]}
        with pytest.raises(ValueError, match="need 2 years with favorites"):
            evaluate({"a": two}, blank)

    def test_later_assisted_years_leave_too_few_training_years(self, evaluate):
        """Assisted years after a test year do not train it, so the run exits 2."""
        config = evaluate.config
        two = {**config, "train": {**config["train"], "n_years": 2}}
        books = evaluate.params["books"]["book_years"]
        evaluate.params["assisted"]["assisted_years"] = books[2:]
        with pytest.raises(ValueError, match="need 2 book years"):
            evaluate({"a": two})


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


class TestUnindexed:
    """Year targets name the photos that the index lacks."""

    def test_message_counts_each_year(self, stage):
        """Before the index run each year counts its previews; after it none."""
        state, manifest, year, feats = stage
        run.split(manifest, year, state, None)
        n = _previews(manifest, year)
        assert run._unindexed(state, [year], MODEL) == (
            f"{n} photos have no index row ({year}: {n}); run the target index first"
        )
        run.index_photos(manifest, {"years": [year]}, feats, state)
        assert run._unindexed(state, [year], MODEL) == ""
        without = {k: v for k, v in feats.items() if k != "weights"}
        assert run.index_photos(manifest, {"years": [year]}, without, state) == 0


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


class TestSelectCollection:
    """The collection target writes select/<year>-<name>.*."""

    @pytest.mark.parametrize(("filter_", "copies"), [("year", True), ("trips", False)])
    def test_files_carry_the_year_and_the_name(
        self, state, library, capsys, filter_, copies
    ):
        """Both filters write the same files; only the year writes the copies."""
        years = library[1]["years"]
        params = {
            "books": {"book_years": years[:-1]},
            "variant": "moment",
            "copies": {"cos": 0.98},
        }
        collection = Collection(filter_, filter_, 10, "days")
        code = run.select_collection(
            collection, years[-1], state, params, variant("moment"), MODEL
        )
        assert code == 0
        out = state / "select"
        name = f"{years[-1]}-{filter_}"
        for suffix in ("txt", "json", "photos.tsv", "shown.tsv", "trips.txt"):
            assert (out / f"{name}.{suffix}").is_file()
        assert (out / f"{name}.copies.tsv").exists() == copies
        line = capsys.readouterr().out.strip()
        assert re.fullmatch(
            rf"collection {filter_} {years[-1]}: \d+ of \d+ photos, "
            r"\d+ of \d+ favorites kept, \d+ without preview, \d+ trips",
            line,
        )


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

    def test_largest_size_is_part_of_the_contract(self):
        """The adapter caps the year picks at the largest size of contract 4."""
        assert (run.CONTRACT, models.K_MAX) == (4, 500)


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
