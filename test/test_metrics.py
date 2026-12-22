"""Tests of photosieve.metrics."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from conftest import variant

from photosieve import feed, metrics, models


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


class TestBacktestYears:
    """Choice of the test years and of their training years."""

    def test_assisted_years_are_not_tested(self):
        """Every book year is a test year except the assisted ones."""
        books = [2018, 2019, 2020, 2021, 2023]
        assert metrics.backtest_years(books, [2021]) == [2018, 2019, 2020, 2023]

    def test_two_book_years_train_on_each_other(self):
        """With 2 book years, each trains the model of the other."""
        books = [2024, 2025]
        assert metrics.backtest_years(books, []) == [2024, 2025]
        assert metrics.backtest_training(2024, books, [], 3) == [2025]
        assert metrics.backtest_training(2025, books, [], 3) == [2024]

    def test_nearest_year_wins_and_a_tie_takes_the_earlier(self):
        """One training year is the nearest; at equal distance the earlier."""
        books = [2022, 2023, 2024]
        assert metrics.backtest_training(2023, books, [], 1) == [2022]
        assert metrics.backtest_training(2024, books, [], 1) == [2023]
        assert metrics.backtest_training(2022, books, [], 1) == [2023]
        assert metrics.backtest_training(2023, books, [], 2) == [2022, 2024]

    def test_assisted_year_still_trains(self):
        """An assisted year is no test year but trains later test years."""
        books = [2022, 2023, 2024]
        assert metrics.backtest_years(books, [2023]) == [2022, 2024]
        assert metrics.backtest_training(2024, books, [2023], 1) == [2023]
        assert metrics.backtest_training(2024, books, [], 2) == [2022, 2023]

    def test_assisted_year_later_than_the_test_year_does_not_train(self):
        """Its favorites echo a model that saw the labels of the test year."""
        books = [2022, 2023, 2024]
        assert metrics.backtest_training(2022, books, [2024], 2) == [2023]
        assert metrics.backtest_training(2023, books, [2024], 2) == [2022]

    @pytest.mark.parametrize(
        ("books", "assisted"),
        [([2024], []), ([2023, 2024], [2024]), ([2022, 2023, 2024], [2023, 2024])],
    )
    def test_fewer_than_two_test_years_fail(self, books, assisted):
        """Fewer than 2 test years raise the error that run turns into exit 2."""
        with pytest.raises(ValueError, match="need at least 2 test years, have"):
            metrics.check_backtest(books, assisted)


@pytest.mark.slow
class TestBacktest:
    """Leave-one-year-out backtest on the synthetic library."""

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
        _, m1, s1 = metrics.blind_rank(years, year, books, [], cfg)
        _, m2, s2 = metrics.blind_rank(shuffled, year, books, [], cfg)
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
            metrics.blind_rank(years, year, books, [], variant("moment"))
        assert len(seen) == len(books)
        for year, names in zip(books, seen, strict=True):
            assert year not in names
            assert set(names) <= set(books)

    def test_later_assisted_year_never_trains_an_earlier_test_year(
        self, years, library, monkeypatch
    ):
        """Guard the wiring: backtest passes the assisted years to blind_rank."""
        _, truth = library
        books = truth["years"]
        assisted = books[-1]
        seen = []

        def spy(train, config):
            seen.append([y.year for y in train])
            return fit(train, config)

        fit = metrics.fit
        monkeypatch.setattr(metrics, "fit", spy)
        cfg = variant("moment")
        cfg["train"]["n_years"] = len(books)
        metrics.backtest(years, books, [assisted], cfg)
        assert len(seen) == len(books) - 1
        assert all(assisted not in names for names in seen)

    def test_planted_taste_passes(self, years, library):
        """Known truth: the planted taste beats every baseline.

        Measured on this generator: recall@2fav 0.79 and margin +0.34 for
        variant moment. Bounds: margin >= the pass rule (0.10), recall
        shortfall at most about 2x the measured 0.21.
        """
        _, truth = library
        result = metrics.backtest(years, truth["years"], [], variant("moment"))
        assert result["decision"]["pass"]
        assert result["summary"]["model"]["recall@2fav"] >= 0.6
        assert result["test_years"] == truth["years"]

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
        metrics.backtest({**years, year: target}, truth["years"], [], variant("moment"))
        book = int(target.favorite.sum()) + 2
        assert sorted(set(ks)) == [book, 2 * book]

    def test_needs_two_test_years(self, years, library):
        """Fewer than 2 test years fail."""
        _, truth = library
        with pytest.raises(ValueError, match="2 test years"):
            metrics.backtest(
                years, truth["years"][:2], truth["years"][:1], variant("moment")
            )

    def test_no_positives_stop_the_backtest_fit(self, years, library):
        """The backtest fit checks its training years too."""
        _, truth = library
        blank = {
            y: dataclasses.replace(d, favorite=np.zeros_like(d.favorite))
            for y, d in years.items()
        }
        with pytest.raises(ValueError, match="need 2 years with favorites"):
            metrics.blind_rank(blank, truth["years"][-1], truth["years"][:-1],
                               [], variant("moment"))  # fmt: skip


def _result(per_moment: bool = True, passed: bool = True) -> dict:
    return {
        "test_years": [2023, 2024],
        "coverage": {},
        "summary": {
            "model": {"mrecall@fav": 0.1, "recall@fav": 0.2,
                      "mrecall@2fav": 0.3, "recall@2fav": 0.4},
        },
        "decision": {"metric": "recall@2fav", "per_moment": per_moment,
                     "margin": 0.2, "required": 0.1, "pass": passed},
    }  # fmt: skip


class TestReport:
    """The printed backtest table."""

    @pytest.mark.parametrize(
        ("per_moment", "passed"), [(True, True), (True, False), (False, False)]
    )
    def test_last_line_ends_with_the_verdict(self, per_moment, passed):
        """The adapter's run script reads a pass only from a last line ': pass'."""
        last = metrics.report("v", _result(per_moment, passed)).splitlines()[-1]
        assert last.endswith(": pass") == passed

    def test_decision_metric_first(self):
        """Columns: recall before moment recall, 2 x favorites before favorites."""
        lines = metrics.report("moment", _result()).splitlines()
        header = next(line for line in lines if line.lstrip().startswith("recall@"))
        assert header.split() == ["recall@2fav", "recall@fav", "mrecall@2fav",
                                  "mrecall@fav"]  # fmt: skip
