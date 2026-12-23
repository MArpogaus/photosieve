"""Tests of photosieve.models."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from conftest import merging_motive, plan, true_inputs, variant

from photosieve import metrics, models


def _meta(epoch, dhash):
    return pd.DataFrame({"epoch": epoch, "dhash": np.asarray(dhash, np.uint64)})


def test_variants_differ_only_in_selection():
    """The variants share training and moments, so the backtest compares picks."""
    topk, moment = variant("topk"), variant("moment")
    assert topk["select"] != moment["select"]
    assert {**topk, "select": None} == {**moment, "select": None}


class TestMoments:
    """Moment labels from a join rule."""

    def test_joins_close_and_similar(self):
        """Only close and similar neighbours join.

        Photos 0 and 1 are close with a similar hash. Photos 1 and 2 are far
        apart. Photos 2 and 3 are close, but neither the hash (64 bits) nor
        the cosine (0) is similar.
        """
        meta = _meta([0, 5, 100, 104], [0, 1, 0, 2**64 - 1])
        emb = np.tile(np.eye(1, 4, dtype=np.float32), (4, 1))
        emb[3] = np.eye(1, 4, 3)
        rule = models.MomentRule(gap_s=10, max_hamming=2, min_cos=0.99)
        np.testing.assert_array_equal(models.moments(meta, emb, rule), [0, 0, 1, 2])

    def test_no_join(self):
        """NO_JOIN puts every photo in its own moment."""
        meta = _meta([0, 1, 2], [0, 0, 0])
        emb = np.ones((3, 2), np.float32) / np.sqrt(2)
        labels = models.moments(meta, emb, models.NO_JOIN)
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_rule_recovers_planted_moments(self, years, library):
        """Known truth: the fitted rule rebuilds the generator's moments.

        The partition is the same: a label changes exactly where the planted
        label changes.
        """
        _, truth = library
        cfg = variant("moment")["moments"]
        train = [years[y] for y in truth["years"][:4]]
        rule = models.fit_moment_rule(train, cfg["grid"], cfg["max_fav_share"])
        for y in years.values():
            labels = models.moments(y.meta, y.emb, rule)
            planted = np.array([truth["moment_of"][str(i)] for i in y.fileid])
            np.testing.assert_array_equal(np.diff(labels) != 0, np.diff(planted) != 0)


class TestTrainingMask:
    """Positive-unlabeled training rows."""

    def test_siblings_of_favorites_are_no_negatives(self):
        """Siblings of a favorite are left out; other photos are negatives."""
        fav = np.array([False, True, False, False])
        moment = np.array([0, 0, 0, 1])
        mask = models.training_mask(fav, moment)
        np.testing.assert_array_equal(mask, [False, True, False, True])


class TestTrainingYears:
    """Choice of the training years."""

    def test_never_the_year_itself(self):
        """The ranked year and later years never train."""
        assert models.training_years(2024, [2020, 2022, 2024, 2025], 4) == [
            2020,
            2022,
        ]

    def test_latest_n(self):
        """Only the N latest earlier book years train."""
        assert models.training_years(2030, list(range(2015, 2030)), 4) == [
            2026,
            2027,
            2028,
            2029,
        ]


class TestSelect:
    """Selection by score."""

    fileid = np.array([10, 11, 12, 13, 14])
    score = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    moment = np.array([0, 0, 1, 1, 2])

    def test_top_k(self):
        """Variant (i) takes the K best scores."""
        got = models.select(self.fileid, self.score, self.moment, 3, False)
        np.testing.assert_array_equal(got, [10, 11, 12])

    def test_one_per_moment(self):
        """Variant (ii) takes at most one photo per moment."""
        got = models.select(self.fileid, self.score, self.moment, 3, True)
        np.testing.assert_array_equal(got, [10, 12, 14])

    def test_kept_photos_count_and_take_their_moment(self):
        """Kept favorites come first, count toward K and block their moment."""
        keep = np.array([13])
        got = models.select(self.fileid, self.score, self.moment, 3, True, keep)
        np.testing.assert_array_equal(got, [13, 10, 14])

    def test_kept_photos_appear_once(self):
        """A kept photo is not picked a second time by its score."""
        keep = np.array([11])
        got = models.select(self.fileid, self.score, self.moment, 3, False, keep)
        np.testing.assert_array_equal(got, [11, 10, 12])

    def test_ties_by_fileid(self):
        """Equal scores are ordered by fileid."""
        got = models.select(self.fileid[::-1], np.zeros(5), self.moment, 2, False)
        np.testing.assert_array_equal(got, [10, 11])


@pytest.mark.slow
class TestSuggest:
    """Suggestions for one year."""

    def test_only_year_ids_at_most_k(self, years, library):
        """At most K distinct photos of the year, trained on earlier years."""
        _, truth = library
        year = truth["years"][-1]
        ids, info, _ = plan(years, year, truth["years"][:-1], variant("moment"), 25)
        assert len(ids) <= 25
        assert len(set(ids)) == len(ids)
        assert set(ids) <= set(years[year].fileid)
        assert info["training_years"] == truth["years"][-5:-1]

    def test_event_variant_fits_and_reports_its_exponent(self, years, library):
        """Variant event fits b on the training years and reports the trips."""
        _, truth = library
        year, books = truth["years"][-1], truth["years"][:-1]
        cfg = variant("event")
        ids, info, _ = plan(years, year, books, cfg, 40)
        train = [years[y] for y in info["training_years"]]
        assert info["exponent"] == models.event_exponent(train, cfg)
        assert info["exponent"] is not None
        assert info["trips"] == []
        assert info["outside_trips"]["suggested"] == len(ids)
        json.dumps(info)

    def test_keeps_favorites_of_the_year(self, years, library):
        """Favorites already in the year stay in the result."""
        _, truth = library
        year = truth["years"][-1]
        ids, info, _ = plan(years, year, truth["years"][:-1], variant("moment"), 40)
        favorites = years[year].fileid[years[year].favorite]
        assert set(favorites) <= set(ids)
        assert info["kept_favorites"] == len(favorites)

    def test_no_positives_stops(self, years, library):
        """Training years without favorites stop the engine."""
        _, truth = library
        blank = {
            y: dataclasses.replace(d, favorite=np.zeros_like(d.favorite))
            for y, d in years.items()
        }
        with pytest.raises(ValueError, match="need 2 years with favorites"):
            plan(blank, truth["years"][-1], truth["years"][:-1],
                           variant("moment"), 10)  # fmt: skip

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

    def test_year_without_previews_trains(self, years, library):
        """A training year without any preview adds no rows and no crash."""
        _, truth = library
        first = years[truth["years"][-5]]
        empty = dataclasses.replace(
            first,
            meta=first.meta.iloc[:0],
            emb=first.emb[:0],
            favorite=first.favorite[:0],
            missing=first.fileid,
            missing_favorites=first.fileid[first.favorite],
        )
        ids, info, _ = plan(
            {**years, first.year: empty}, truth["years"][-1], truth["years"][:-1],
            variant("moment"), 20,
        )  # fmt: skip
        assert len(ids) == 20
        assert first.year in info["training_years"]

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("name", ["event", "motive", "moment"])
    def test_target_without_previews_plans_nothing(self, years, library, name):
        """A target year with no preview gives an empty plan for each variant."""
        _, truth = library
        year = truth["years"][-1]
        last = years[year]
        empty = dataclasses.replace(
            last,
            meta=last.meta.iloc[:0],
            emb=last.emb[:0],
            favorite=last.favorite[:0],
            missing=last.fileid,
            missing_favorites=last.fileid[last.favorite],
        )
        ids, info, table = plan(
            {**years, year: empty}, year, truth["years"][:-1], variant(name), 20
        )
        assert len(ids) == 0
        assert info["selected"] == 0
        assert sorted(table["fileid"]) == sorted(last.fileid)
        assert set(table["slot"]) == {"empty"}

    @pytest.mark.parametrize("index", [0, 1])
    def test_needs_two_earlier_book_years(self, years, library, index):
        """A year with fewer than 2 earlier book years fails."""
        _, truth = library
        year = truth["years"][index]
        with pytest.raises(ValueError, match="need 2 book years"):
            plan(years, year, truth["years"], variant("moment"))


@pytest.mark.parametrize("name", ["event", "motive"])
def test_plan_picks_with_the_true_events(trip_years, trip_library, name):
    """The picks of plan are those of the true events, not of one event."""
    _, truth = trip_library
    year, books = truth["years"][-1], truth["years"][:-1]
    cfg = merging_motive() if name == "motive" else variant(name)
    t = true_inputs(trip_years, year, books, cfg)
    target = t["target"]
    keep = target.fileid[target.favorite]
    ids, _, table = plan(trip_years, year, books, cfg, 40)
    ranker, meta, score = t["ranker"], target.meta, t["score"]
    same = models.choose(
        ranker, meta, score, t["group"], t["event"], 40, cfg, keep, year
    )
    zeros = models.choose(
        ranker, meta, score, t["zero_group"], t["zero"], 40, cfg, keep, year
    )
    one = models.choose(ranker, meta, score, t["group"], t["zero"], 40, cfg, keep, year)
    np.testing.assert_array_equal(ids, same)
    assert not np.array_equal(ids, zeros)
    assert not np.array_equal(ids, one)
    shown = table.set_index("fileid").loc[target.fileid, "event"]
    np.testing.assert_array_equal(shown, t["event"])


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("topk", "per_moment", True),
        ("moment", "per_moment", False),
        ("topk", "events", True),
    ],
)
def test_select_keys_change_the_plan(years, library, name, key, value):
    """The plan reads the select keys of its variant."""
    _, truth = library
    year, books = truth["years"][-1], truth["years"][:-1]
    config = variant(name)
    other = {**config, "select": {**config["select"], key: value}}
    ids, _, _ = plan(years, year, books, config, 40)
    changed, _, _ = plan(years, year, books, other, 40)
    assert list(ids) != list(changed)
