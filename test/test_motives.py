"""Tests of photosieve.motives and the motive variant."""

import numpy as np
import pytest
from conftest import plan, variant
from sklearn.cluster import AgglomerativeClustering

from photosieve import metrics, models, motives
from photosieve.trips import TripRule, detect, events


def _unit(degrees):
    rad = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)


class TestMotives:
    """Complete-linkage clusters inside an event."""

    def test_complete_linkage_splits_a_chain(self):
        """A chain A-B-C with A and C far apart is no single motive.

        A-B and B-C have a cosine of 0.94, A-C of 0.77. Single linkage joins
        all three at tau 0.9. Complete linkage keeps A and C apart.
        """
        emb = _unit([0, 20, 40])
        label = motives.motives(np.array([1, 2, 3]), emb, np.zeros(3, int), 0.9, 1.0)
        assert len(set(label)) == 2
        assert label[0] != label[2]

    def test_id_is_the_smallest_fileid(self):
        """Every row carries the smallest fileid of its motive."""
        emb = _unit([0, 1, 90, 91])
        label = motives.motives(np.array([9, 4, 7, 2]), emb, np.zeros(4, int), 0.9, 1.0)
        np.testing.assert_array_equal(label, [4, 4, 2, 2])

    def test_copies_in_two_events_merge(self):
        """Copies of one vector in two events are one motive."""
        label = motives.motives(
            np.array([5, 2]), _unit([0, 0]), np.array([0, 1]), 0.9, 0.95
        )
        np.testing.assert_array_equal(label, [2, 2])

    def test_unlike_photos_in_two_events_stay_apart(self):
        """Photos of two events below the copy bound stay two motives."""
        label = motives.motives(
            np.array([5, 2]), _unit([0, 20]), np.array([0, 1]), 0.9, 0.95
        )
        np.testing.assert_array_equal(label, [5, 2])

    def test_chain_over_three_events_merges(self):
        """A-B and B-C are copies, A-C is not: all three are one motive."""
        emb = _unit([0, 15, 30])
        fileid, event = np.array([7, 3, 9]), np.array([0, 1, 2])
        label = motives.motives(fileid, emb, event, 0.9, 0.95)
        np.testing.assert_array_equal(label, [3, 3, 3])

    def test_copy_does_not_change_one_event(self):
        """Inside one event the complete-linkage rule holds at any copy."""
        emb = _unit([0, 20, 40])
        fileid, event = np.array([1, 2, 3]), np.zeros(3, int)
        for copy in (0.01, 0.5, 1.0):
            label = motives.motives(fileid, emb, event, 0.9, copy)
            assert label[0] != label[2]

    def test_cosine_equal_to_copy_merges(self):
        """The copy bound is inclusive."""
        emb = np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
        fileid, event = np.array([1, 2]), np.array([0, 1])
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.9, 0.5), [1, 1]
        )
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.9, 0.51), [1, 2]
        )

    def test_float32_copies_across_events_merge_at_one(self):
        """Float32 copies of one vector in two events merge at copy 1.0."""
        rng = np.random.default_rng(0)
        fileid, event = np.array([4, 5]), np.array([0, 1])
        for _ in range(200):
            v = rng.normal(size=64).astype(np.float32)
            emb = np.tile(v / np.linalg.norm(v), (2, 1))
            np.testing.assert_array_equal(
                motives.motives(fileid, emb, event, 0.9, 1.0), [4, 4]
            )

    def test_blocks_give_the_same_labels(self, monkeypatch):
        """A copy pair across a block border still merges."""
        monkeypatch.setattr(motives, "BLOCK", 2)
        emb = _unit([40, 0, 80, 0, 120])
        fileid, event = np.arange(5, 0, -1), np.arange(5)
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.9, 0.95), [5, 2, 3, 2, 1]
        )

    def test_pair_beyond_the_first_block_merges(self, monkeypatch):
        """A copy pair with both rows after the first block merges."""
        monkeypatch.setattr(motives, "BLOCK", 2)
        emb = _unit([0, 40, 80, 120, 80])
        fileid, event = np.arange(5, 0, -1), np.arange(5)
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.9, 0.95), [5, 4, 1, 2, 1]
        )

    def test_float32_copies_merge_at_no_merge(self):
        """Copies of one float32 vector are one motive, also at tau 1.0."""
        rng = np.random.default_rng(0)
        fileid, event = np.array([4, 5, 6]), np.zeros(3, int)
        for _ in range(200):
            v = rng.normal(size=64).astype(np.float32)
            emb = np.tile(v / np.linalg.norm(v), (3, 1))
            label = motives.motives(fileid, emb, event, 1.0, 1.0)
            np.testing.assert_array_equal(label, [4, 4, 4])

    def test_two_unlike_photos_stay_apart(self):
        """Two photos with a low cosine are two motives; alike ones are one."""
        fileid = np.array([3, 8])
        event = np.zeros(2, int)
        apart = motives.motives(fileid, _unit([0, 90]), event, 0.9, 1.0)
        np.testing.assert_array_equal(apart, [3, 8])
        joined = motives.motives(fileid, _unit([0, 1]), event, 0.9, 1.0)
        np.testing.assert_array_equal(joined, [3, 3])

    def test_cosine_equal_to_tau_merges(self):
        """The threshold is inclusive: a pair with cosine tau is one motive."""
        emb = np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
        fileid, event = np.array([1, 2]), np.zeros(2, int)
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.5, 1.0), [1, 1]
        )
        np.testing.assert_array_equal(
            motives.motives(fileid, emb, event, 0.51, 1.0), [1, 2]
        )

    def test_labels_equal_sklearn_on_the_library(self, years, library):
        """Every grid tau gives the partition of sklearn's complete linkage."""
        _, truth = library
        rule = TripRule.from_config(variant("motive"))
        for tau in [0.95, 0.9, 0.8, 0.6]:
            for name in truth["years"]:
                y = years[name]
                event = events(y.meta, detect(y.meta, rule))
                got = motives._labels(y.fileid, motives._trees(y.emb, event), tau)
                assert (got == _reference(y, event, tau)).all()


def _reference(y, event, tau):
    out = np.zeros(len(y.fileid), dtype=np.int64)
    for e in np.unique(event):
        rows = np.flatnonzero(event == e)
        emb = y.emb[rows]
        label = np.zeros(len(rows), dtype=np.int64)
        if len(rows) > 1:
            model = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="complete",
                distance_threshold=1.0 - tau,
            )
            label = model.fit_predict(np.clip(1.0 - emb @ emb.T, 0.0, None))
        for c in np.unique(label):
            mine = rows[label == c]
            out[mine] = y.fileid[mine].min()
    return out


class TestVariant:
    """The motive variant on the synthetic library."""

    def test_differs_from_event_by_the_motives_block(self):
        """Motive is the event variant plus a motives block and surprise."""
        motive, event = variant("motive"), variant("event")
        assert "motives" in motive
        extra = {"surprise": 0.2, "scene_gap_s": 600, "per_scene": 2}
        assert motive["select"] == {**event["select"], **extra}
        drop = {"motives": None, "select": None}
        assert {**motive, **drop} == {**event, **drop}

    def test_picks_use_motives(self, years, library):
        """The config tau is stored and the picks hold one photo per motive."""
        _, truth = library
        year, books = truth["years"][-1], truth["years"][:-1]
        ids, info, _ = plan(years, year, books, variant("motive"), 40)
        target = years[year]
        assert info["tau"] == variant("motive")["motives"]["tau"] == 0.9
        assert info["copy"] == variant("motive")["motives"]["copy"] == 0.95
        assert info["motives"] > 0
        keep = target.fileid[target.favorite]
        label = dict(zip(target.fileid, _group(years, year, books), strict=True))
        picked = [label[i] for i in ids if i not in set(keep)]
        assert len(picked) == len(set(picked))
        assert not {label[i] for i in keep} & set(picked)

    def test_plan_and_backtest_read_the_config_tau(self, years, library):
        """A changed ``motives.tau`` changes the tau of the plan and the backtest."""
        _, truth = library
        year, books = truth["years"][-1], truth["years"][:-1]
        counts = {}
        for tau in (1.0, 0.01):
            config = variant("motive")
            config["motives"].update(tau=tau, copy=1.0)
            _, info, _ = plan(years, year, books, config, 40)
            ranker, _, _ = metrics.blind_rank(years, year, books, [], config)
            assert info["tau"] == ranker.tau == tau
            counts[tau] = info["motives"]
        assert counts[0.01] < counts[1.0]


def test_plan_and_backtest_read_the_config_copy(years, library):
    """A changed ``motives.copy`` changes the copy of the plan and the backtest."""
    _, truth = library
    year, books = truth["years"][-1], truth["years"][:-1]
    counts = {}
    for copy in (1.0, 0.01):
        config = variant("motive")
        config["motives"]["copy"] = copy
        _, info, _ = plan(years, year, books, config, 40)
        ranker, _, _ = metrics.blind_rank(years, year, books, [], config)
        assert info["copy"] == ranker.copy == copy
        counts[copy] = info["motives"]
    assert counts[0.01] < counts[1.0]


def _group(years, year, books):
    config = variant("motive")
    names = models.training_years(year, books, int(config["train"]["n_years"]))
    ranker = models.fit([years[n] for n in names], config)
    target = years[year]
    moment, _ = ranker.score(target.meta, target.emb)
    event = events(target.meta, detect(target.meta, TripRule.from_config(config)))
    return models.groups(ranker, target.fileid, target.emb, moment, event)


@pytest.mark.parametrize("name", ["moment", "event", "topk"])
def test_other_variants_have_no_tau(years, library, name):
    """Variants without a motives block report no tau."""
    _, truth = library
    year, books = truth["years"][-1], truth["years"][:-1]
    _, info, _ = plan(years, year, books, variant(name), 40)
    assert "tau" not in info
    assert "copy" not in info
