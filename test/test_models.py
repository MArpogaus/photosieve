"""Tests of photosieve.models."""

import numpy as np
import pandas as pd
from conftest import variant

from photosieve import models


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
