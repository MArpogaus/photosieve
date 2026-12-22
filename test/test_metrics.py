"""Tests of photosieve.metrics."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import REPO, variant

from photosieve import feed, metrics, models
from photosieve.data import YearData
from photosieve.trips import TripRule

FEED = yaml.safe_load((REPO / "params" / "feed.yaml").read_text())


def _check(years, config=None):
    """Run the taste check with a home of its own for each year."""
    rules = {y: TripRule(home=(50.0, y / 100)) for y in years}
    return metrics.taste_check(years, config or variant("moment"), FEED, rules)


class TestRecall:
    """Recall and moment recall."""

    def test_by_construction(self):
        """Half of the favorites picked gives 0.5; no favorites gives NaN."""
        assert metrics.recall(np.array([1, 2, 3]), np.array([2, 9])) == 0.5
        assert np.isnan(metrics.recall(np.array([1]), np.array([], int)))

    def test_moment_recall(self):
        """Moments with a favorite count as hit when any of their photos is picked.

        Favorites 1 and 3 sit in moments 0 and 1; picking 2 hits moment 0.
        """
        fileid = np.array([1, 2, 3, 4, 5])
        moment = np.array([0, 0, 1, 1, 2])
        got = metrics.moment_recall(np.array([2, 5]), np.array([1, 3]), fileid, moment)
        assert got == 0.5


class TestBaselines:
    """The three baselines."""

    fileid = np.arange(100, 110)
    moment = np.array([0, 0, 0, 1, 2, 2, 3, 4, 4, 4])

    def test_time_one_per_moment(self):
        """Time baseline spreads over moments, one photo each."""
        got = metrics.baseline_time(self.fileid, self.moment, 3)
        picked = self.moment[np.isin(self.fileid, got)]
        assert len(got) == 3
        assert len(set(picked)) == 3
        assert picked[0] == 0
        assert picked[-1] == 4

    def test_time_caps_at_moments(self):
        """Time baseline never picks more photos than moments."""
        assert len(metrics.baseline_time(self.fileid, self.moment, 50)) == 5

    def test_random_size_and_seed(self):
        """Random baseline draws K distinct photos, fixed by the seed."""
        a = metrics.baseline_random(self.fileid, 4, seed=1)
        assert len(set(a)) == 4
        np.testing.assert_array_equal(a, metrics.baseline_random(self.fileid, 4, 1))

    def test_quality_prefers_sharp(self):
        """Quality baseline picks the sharpest photo of a moment."""
        meta = pd.DataFrame({
            "fileid": self.fileid[:3], "sharpness": [1.0, 3.0, 2.0],
            "dark": [0.0] * 3, "bright": [0.0] * 3, "faces": [0] * 3,
        })  # fmt: skip
        got = metrics.baseline_quality(meta, np.zeros(3, int), 2)
        np.testing.assert_array_equal(got, [101])

    def test_quality_is_the_score_of_the_feed(self):
        """The baseline orders the photos by the quality score of the feed."""
        meta = pd.DataFrame({
            "fileid": self.fileid[:3], "sharpness": [2.0, 2.0, 1.0],
            "dark": [0.5, 0.0, 0.0], "bright": [0.0] * 3, "faces": [0, 0, 1],
        })  # fmt: skip
        got = metrics.baseline_quality(meta, np.arange(3), 3)
        order = np.argsort(-feed.quality_score(meta), kind="stable")
        np.testing.assert_array_equal(got, self.fileid[:3][order])


class TestTrainingYears:
    """The training years of each test year of the taste check."""

    def test_two_book_years_train_on_each_other(self):
        """With 2 book years, each trains the model of the other."""
        books = [2024, 2025]
        assert metrics.training_years(2024, books, 3) == [2025]
        assert metrics.training_years(2025, books, 3) == [2024]

    def test_nearest_year_wins_and_a_tie_takes_the_earlier(self):
        """One training year is the nearest; at equal distance the earlier."""
        books = [2022, 2023, 2024]
        assert metrics.training_years(2023, books, 1) == [2022]
        assert metrics.training_years(2024, books, 1) == [2023]
        assert metrics.training_years(2022, books, 1) == [2023]
        assert metrics.training_years(2023, books, 2) == [2022, 2024]
        assert metrics.training_years(2020, [2018, 2021, 2023], 2) == [2018, 2021]

    @pytest.mark.parametrize("books", [[], [2024], [2023, 2024]])
    def test_fewer_than_three_book_years_fail(self, books):
        """Fewer than 3 book years raise the error that becomes the reason."""
        found = dict.fromkeys(books)
        message = (
            rf"^need at least 3 book years, have \[{', '.join(map(str, books))}\]$"
        )
        with pytest.raises(ValueError, match=message):
            _check(found)


def _year(year, favorite, own=None, fileid=None):
    n = len(favorite)
    fileid = np.arange(1, n + 1) if fileid is None else np.asarray(fileid)
    own = np.ones(n, dtype=bool) if own is None else np.asarray(own)
    meta = pd.DataFrame({"fileid": fileid, "own": own})
    return YearData(
        year=year,
        meta=meta,
        emb=np.zeros((n, 2), np.float32),
        favorite=np.asarray(favorite),
        feed_favorite=np.zeros(n, dtype=bool),
        missing=np.zeros(0, np.int64),
        missing_favorites=np.zeros(0, np.int64),
    )


def _structure(target, burst, score, quality):
    n = len(burst)
    return feed.Structure(
        target=target, score=np.asarray(score, float), kind="taste",
        quality=np.asarray(quality, float), motive=np.asarray(burst),
        burst=np.asarray(burst), trips=pd.DataFrame(), trip=np.full(n, -1),
        day=np.full(n, "2024-01-01"), inner=np.asarray(quality, float),
        keeper=np.full(n, -1),
    )  # fmt: skip


class TestBurstMeasure:
    """How often a favorite is the top own photo of its burst."""

    def test_hits_count_the_bursts_with_a_favorite_and_another_own_photo(self):
        """Only own photos count; a tie goes to the smaller fileid.

        Burst 0 tests both scores. Bursts 1 and 2 hold only favorites or
        none. In burst 3 the photo that is no favorite is shared. In burst
        4 a shared photo has the best scores. In burst 5 both scores tie.
        In burst 6 only the quality score finds the favorite.
        """
        favorite = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1]
        own = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1]
        burst = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6]
        score = [9, 1, 5, 5, 5, 5, 1, 9, 5, 4, 9, 3, 3, 9, 8]
        quality = [1, 9, 5, 5, 5, 5, 1, 9, 4, 5, 9, 2, 2, 1, 2]
        fileid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]
        target = _year(2024, np.array(favorite, bool), np.array(own, bool), fileid)
        s = _structure(target, burst, score, quality)
        assert metrics.burst_hits(s) == (4, 1, 2, 1)
        fileid[11] = 14
        later = _year(2024, np.array(favorite, bool), np.array(own, bool), fileid)
        s = _structure(later, burst, score, quality)
        assert metrics.burst_hits(s) == (4, 0, 2, 1)

    @pytest.mark.parametrize(
        ("counts", "expected"),
        [
            ([(100, 40, 5, 0)], (100, 0.45, 0.4, 0.0312, True)),
            ([(60, 25, 3, 0), (40, 15, 2, 0)], (100, 0.45, 0.4, 0.0312, True)),
            ([(100, 40, 4, 0)], (100, 0.44, 0.4, 0.0625, False)),
            ([(99, 40, 59, 0)], (99, 1.0, 0.404, 0.0, False)),
            ([(200, 0, 15, 5)], (200, 0.075, 0.025, 0.0207, True)),
            ([(200, 0, 14, 6)], (200, 0.07, 0.03, 0.0577, False)),
            ([(200, 0, 5, 15)], (200, 0.025, 0.075, 0.9941, False)),
            ([(200, 150, 0, 0)], (200, 0.75, 0.75, 1.0, False)),
            ([(5000, 0, 2700, 2300)], (5000, 0.54, 0.46, 0.0, True)),
            ([], (0, 0.0, 0.0, 1.0, False)),
        ],
    )
    def test_the_measure_is_a_one_sided_sign_test(self, counts, expected):
        """It passes with 100 bursts or more and p of 0.05 or less.

        Only the bursts where one of the scores finds a favorite give p: 15 or
        more heads in 20 throws of a fair coin have the chance 0.0207.
        """
        found = metrics.burst_measure(counts)
        assert found == dict(
            zip(["bursts", "taste", "quality", "p", "pass"], expected, strict=True)
        )
        assert (metrics.BURST_MIN, metrics.BURST_P) == (100, 0.05)


def _mark(years, share):
    """Mark every n-th favorite of each year as a feed favorite."""
    marked = {}
    for y, d in years.items():
        liked = np.flatnonzero(d.favorite)
        flag = np.zeros(len(d.favorite), dtype=bool)
        flag[liked[::share]] = True
        marked[y] = dataclasses.replace(d, feed_favorite=flag)
    return marked


@pytest.mark.slow
class TestTasteCheck:
    """Leave one book year out on the synthetic library."""

    def test_labels_of_the_test_year_do_not_change_the_ranking(self, years, library):
        """Guard against a label leak from the test year into the ranking."""
        _, truth = library
        year, books = truth["years"][-1], truth["years"]
        rng = np.random.default_rng(1)
        shuffled = dict(years)
        shuffled[year] = dataclasses.replace(
            years[year], favorite=rng.permutation(years[year].favorite)
        )
        cfg = variant("moment")
        _, m1, s1 = metrics.blind_rank(years, year, books, cfg)
        _, m2, s2 = metrics.blind_rank(shuffled, year, books, cfg)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_array_equal(s1, s2)
        fileid = years[year].fileid
        np.testing.assert_array_equal(
            models.select(fileid, s1, m1, 40, True),
            models.select(fileid, s2, m2, 40, True),
        )

    def test_the_test_year_never_trains_its_own_model(
        self, years, library, monkeypatch
    ):
        """Guard against leakage: fit never sees the test year."""
        _, truth = library
        books = truth["years"]
        seen = []

        def spy(train, config):
            seen.append([y.year for y in train])
            return fit(train, config)

        fit = metrics.fit
        monkeypatch.setattr(metrics, "fit", spy)
        for year in books:
            metrics.blind_rank(years, year, books, variant("moment"))
        assert len(seen) == len(books)
        for year, names in zip(books, seen, strict=True):
            assert year not in names
            assert set(names) <= set(books)

    def test_planted_taste_passes(self, years, library):
        """Known truth: the planted taste beats the quality score.

        Measured on this generator: recall@2fav 0.80 and margin +0.36 for
        variant moment, 47 bursts. Bounds: margin >= the pass rule (0.10),
        recall shortfall at most about 2x the measured 0.20. The bursts are
        too few for the burst measure.
        """
        _, truth = library
        result = _check(years)
        assert result["decision"]["pass"]
        assert result["summary"]["model"]["recall@2fav"] >= 0.6
        assert result["book_years"] == truth["years"]
        assert set(result["summary"]) == {"model", "quality", "random", "time"}
        assert 0 < result["burst"]["bursts"] < metrics.BURST_MIN
        assert not result["burst"]["pass"]

    def test_feed_favorites_leave_training_and_test(self, years, monkeypatch):
        """No fit, pick, recall or burst sees a feed favorite; the rest stays."""
        marked = _mark(years, 3)
        gone = {int(f) for d in marked.values() for f in d.fileid[d.feed_favorite]}
        kept = {int(f) for d in marked.values() for f in d.fileid[~d.feed_favorite]}
        assert gone
        trained, ranked, liked, built = set(), set(), set(), set()

        def fit_spy(train, config):
            trained.update(int(f) for y in train for f in y.fileid)
            liked.update(int(f) for y in train for f in y.fileid[y.favorite])
            return fit(train, config)

        def select_spy(fileid, score, moment, k, per_moment, *rest):
            ranked.update(fileid.tolist())
            return select(fileid, score, moment, k, per_moment, *rest)

        def recall_spy(chosen, positives):
            liked.update(positives.tolist())
            return recall(chosen, positives)

        def structure_spy(target, score, kind, rule, feed_params):
            assert rule.home == (50.0, target.year / 100)
            built.update(target.fileid.tolist())
            return structure(target, score, kind, rule, feed_params)

        fit, select, recall = metrics.fit, metrics.select, metrics.recall
        structure = metrics.structure
        monkeypatch.setattr(metrics, "fit", fit_spy)
        monkeypatch.setattr(metrics, "select", select_spy)
        monkeypatch.setattr(metrics, "recall", recall_spy)
        monkeypatch.setattr(metrics, "structure", structure_spy)
        result = _check(marked)
        assert not (trained | ranked | liked | built) & gone
        assert trained == ranked == built == kept
        favorites = sum(int(d.favorite.sum()) for d in marked.values())
        assert len(liked) == favorites - len(gone)
        photos = sum(c["photos"] for c in result["coverage"].values())
        assert photos == len(kept) + sum(len(d.missing) for d in marked.values())

    def test_the_quality_score_decides(self, years, monkeypatch):
        """The margin is over the quality score; random and time only inform."""
        empty = np.zeros(0, np.int64)
        monkeypatch.setattr(metrics, "baseline_quality", lambda meta, m, k: empty)
        result = _check(years)
        summary = result["summary"]
        assert summary["quality"]["recall@2fav"] == 0
        assert summary["time"]["recall@2fav"] > 0
        assert result["decision"]["margin"] == pytest.approx(
            summary["model"]["recall@2fav"], abs=1e-4
        )

    def test_only_one_photo_per_moment_can_pass(self, years):
        """A variant without one photo per moment fails also with the margin."""
        config = variant("moment")
        config = {**config, "select": {**config["select"], "per_moment": False}}
        decision = _check(years, config)["decision"]
        assert decision["margin"] >= metrics.PASS_MARGIN
        assert (decision["per_moment"], decision["pass"]) == (False, False)

    def test_the_bursts_use_the_test_year_and_its_score(self, years, monkeypatch):
        """Each test year gives its bursts with the out-of-fold score."""
        found, hits = [], []
        ranks = metrics.blind_rank
        burst_hits = metrics.burst_hits

        def rank_spy(years_, year, books, config):
            out = ranks(years_, year, books, config)
            found.append((year, out[2]))
            return out

        def hits_spy(s):
            assert s.kind == "taste"
            assert s.target.year == found[-1][0]
            np.testing.assert_array_equal(s.score, found[-1][1])
            hits.append(burst_hits(s))
            return hits[-1]

        monkeypatch.setattr(metrics, "blind_rank", rank_spy)
        monkeypatch.setattr(metrics, "burst_hits", hits_spy)
        result = _check(years)
        assert [y for y, _ in found] == sorted(years)
        assert result["burst"] == metrics.burst_measure(hits)

    def test_k_counts_favorites_without_preview(self, years, library, monkeypatch):
        """K is the favorite count of the test year, with or without a preview."""
        _, truth = library
        year = truth["years"][-1]
        target = dataclasses.replace(
            years[year], missing_favorites=np.array([10**9, 10**9 + 1])
        )
        ks = []

        def spy(fileid, score, moment, k, per_moment, *rest):
            if np.array_equal(fileid, target.fileid):
                ks.append(k)
            return select(fileid, score, moment, k, per_moment, *rest)

        select = metrics.select
        monkeypatch.setattr(metrics, "select", spy)
        _check({**years, year: target})
        book = int(target.favorite.sum()) + 2
        assert sorted(set(ks)) == [book, 2 * book]

    def test_no_positives_stop_the_fit(self, years, library):
        """The fit checks its training years too."""
        _, truth = library
        blank = {
            y: dataclasses.replace(d, favorite=np.zeros_like(d.favorite))
            for y, d in years.items()
        }
        with pytest.raises(ValueError, match="need 2 years with favorites"):
            metrics.blind_rank(blank, truth["years"][-1], truth["years"][:-1],
                               variant("moment"))  # fmt: skip


def _result(per_moment: bool = True, passed: bool = True, bursts: bool = False):
    return {
        "book_years": [2022, 2023, 2024],
        "coverage": {},
        "summary": {
            "model": {"mrecall@fav": 0.1, "recall@fav": 0.2,
                      "mrecall@2fav": 0.3, "recall@2fav": 0.4},
        },
        "decision": {"metric": "recall@2fav", "per_moment": per_moment,
                     "margin": 0.2, "required": 0.1, "pass": passed},
        "burst": {"bursts": 125, "taste": 0.8, "quality": 0.7, "p": 0.0312,
                  "pass": bursts},
    }  # fmt: skip


class TestReport:
    """The report of the taste check for a person."""

    @pytest.mark.parametrize(
        ("per_moment", "passed"), [(True, True), (True, False), (False, False)]
    )
    def test_margin_line_ends_with_the_verdict(self, per_moment, passed):
        """The margin line names the quality score and ends with the verdict."""
        line = metrics.report("v", _result(per_moment, passed)).splitlines()[-2]
        assert line.startswith("margin recall@2fav: +0.200 over the quality score")
        assert line.endswith(": pass") == passed

    @pytest.mark.parametrize("bursts", [True, False])
    def test_last_line_holds_the_burst_measure(self, bursts):
        """The last line counts the bursts and ends with their verdict."""
        last = metrics.report("v", _result(bursts=bursts)).splitlines()[-1]
        assert last == (
            "bursts with an own favorite and another own photo: 125 (required 100); "
            "favorite on top: taste 0.800, quality 0.700; "
            "sign test p 0.0312 (required <= 0.05): " + ("pass" if bursts else "fail")
        )

    def test_decision_metric_first(self):
        """Columns: recall before moment recall, 2 x favorites before favorites."""
        lines = metrics.report("moment", _result()).splitlines()
        header = next(line for line in lines if line.lstrip().startswith("recall@"))
        assert header.split() == ["recall@2fav", "recall@fav", "mrecall@2fav",
                                  "mrecall@fav"]  # fmt: skip
