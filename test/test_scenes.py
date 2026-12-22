"""Tests of the scene cap (photosieve.scenes) in the selection."""

import numpy as np
import pandas as pd
import pytest
from conftest import variant

from photosieve import metrics
from photosieve.models import Ranker, choose_slots, select, select_events
from photosieve.scenes import scene_ids
from photosieve.surprise import surprise
from photosieve.trips import TripRule, detect, events

PLAIN = Ranker(rule=None, pipeline=None, years=[])
EVENTS = Ranker(rule=None, pipeline=None, years=[], exponent=1.0)
BASE = pd.Timestamp("2024-01-01 08:00").timestamp()


def _year(sizes=(6, 6, 6, 6), spacing=3000):
    epoch, scene = [], []
    for s, size in enumerate(sizes):
        epoch += [s * spacing + i * 60 for i in range(size)]
        scene += [s] * size
    n = len(epoch)
    fileid = np.arange(1, n + 1)
    meta = pd.DataFrame(
        {
            "fileid": fileid,
            "epoch": epoch,
            "datetaken": pd.to_datetime(np.asarray(epoch) + BASE, unit="s"),
            "lat": np.nan,
            "lon": np.nan,
            "place": "",
            "sharpness": 10.0,
        }
    )
    return meta, 100.0 - fileid, np.asarray(scene)


def _config(per_scene=2, surprise_share=0, gap=600):
    select_keys = {"per_moment": True, "surprise": surprise_share}
    if per_scene is not None:
        select_keys.update(scene_gap_s=gap, per_scene=per_scene)
    return {"select": select_keys, "train": {"seed": 3}}


def _pick(ranker, k, config, keep=None, year=None):
    meta, score, scene = year or _year()
    event = events(meta, detect(meta, TripRule()))
    group = meta["fileid"].to_numpy()
    ids, slots = choose_slots(ranker, meta, score, group, event, k, config, keep, 2024)
    return ids, slots, scene[ids - 1]


class TestSceneIds:
    """Scene labels from the gaps in time."""

    def test_gap_at_exactly_the_limit_joins(self):
        """A gap of 600 s joins and 601 s splits; the id is the smallest fileid."""
        epoch = np.array([0, 600, 1201, 1801, 2401, 3002])
        fileid = np.array([5, 3, 9, 8, 7, 1])
        got = scene_ids(fileid, epoch, 600)
        np.testing.assert_array_equal(got, [3, 3, 7, 7, 7, 1])

    def test_empty_year(self):
        """No photos give no scenes."""
        assert len(scene_ids(np.array([], np.int64), np.array([]), 600)) == 0


@pytest.mark.parametrize("ranker", [PLAIN, EVENTS], ids=["plain", "events"])
class TestCap:
    """At most ``per_scene`` picks per scene."""

    def test_cap_holds_and_freed_places_refill_elsewhere(self, ranker):
        """The best scene gives 2 picks; the other places go to the next scenes."""
        ids, slots, scene = _pick(ranker, 8, _config())
        assert len(ids) == 8
        assert np.bincount(scene).max() == 2
        assert set(slots) == {"exploit"}
        np.testing.assert_array_equal(ids[:2], [1, 2])

    def test_kept_over_the_cap_stay_and_block(self, ranker):
        """3 kept photos in a scene stay; no further pick lands there."""
        keep = np.array([4, 5, 6])
        ids, slots, scene = _pick(ranker, 8, _config(), keep)
        assert set(keep) <= set(ids)
        assert (scene == 0).sum() == 3
        assert len(ids) == 8
        assert (slots == "kept").sum() == 3

    def test_kept_count_toward_the_cap(self, ranker):
        """One kept photo leaves one place of the scene to the model."""
        ids, _, scene = _pick(ranker, 6, _config(), np.array([6]))
        assert (scene == 0).sum() == 2
        assert 6 in ids
        assert 1 in ids
        assert 2 not in ids

    def test_surprise_respects_the_cap(self, ranker):
        """Surprise picks also stop at the cap, and the count stays k."""
        for seed_year in (2024, 2025):
            meta, score, scene = _year()
            event = events(meta, detect(meta, TripRule()))
            ids, slots = choose_slots(
                ranker,
                meta,
                score,
                meta["fileid"].to_numpy(),
                event,
                8,
                _config(surprise_share=0.5),
                None,
                seed_year,
            )
            assert (slots == "surprise").sum() > 0
            assert len(ids) == 8
            assert np.bincount(scene[ids - 1]).max() <= 2

    def test_no_keys_leave_the_picks_unchanged(self, ranker):
        """A missing cap and a cap above every scene give the same picks."""
        year = _year()
        free, _, _ = _pick(ranker, 8, _config(None), year=year)
        wide, _, _ = _pick(ranker, 8, _config(10**6), year=year)
        np.testing.assert_array_equal(free, wide)
        assert np.bincount(year[2][free - 1]).max() > 2


def test_select_functions_without_cap_ignore_the_scene_arguments():
    """``scene`` without ``per_scene`` caps nothing."""
    meta, score, scene = _year()
    fileid = meta["fileid"].to_numpy()
    event = np.zeros(len(fileid), np.int64)
    plain = select(fileid, score, fileid, 8, True)
    np.testing.assert_array_equal(
        select(fileid, score, fileid, 8, True, None, scene), plain
    )
    wide = select_events(fileid, score, fileid, event, 8, 1.0)
    got = select_events(fileid, score, fileid, event, 8, 1.0, None, scene)
    np.testing.assert_array_equal(got, wide)


def test_surprise_skips_full_scenes_and_takes_the_next_key():
    """With 1 pick in a scene and a cap of 2, one draw fits there."""
    meta, score, scene = _year()
    fileid = meta["fileid"].to_numpy()
    event = np.zeros(len(fileid), np.int64)
    quality = np.full(len(fileid), 10.0)
    args = (fileid, score, fileid, event, quality, np.array([1]), 20, 3, 2024)
    got = surprise(*args, scene, 2)
    assert (scene[got - 1] == 0).sum() == 1
    assert np.bincount(scene[got - 1], minlength=4)[1:].min() == 2
    assert len(got) == 7
    assert len(surprise(*args)) == 20


def test_capped_surprise_stops_at_the_budget():
    """More free candidates than places: the draw takes the budget, not all."""
    ids, slots, _ = _pick(PLAIN, 6, _config(surprise_share=0.5))
    assert (slots == "surprise").sum() == 3
    assert len(ids) == 6


class TestWiring:
    """The backtest reads the scene keys."""

    def test_backtest_reads_the_cap(self, years, library):
        """A cap of 1 in one scene for the year changes the backtest picks."""
        _, truth = library
        free = variant("motive")
        free["motives"].update(tau=1.0, copy=1.0)
        capped = variant("motive")
        capped["motives"].update(tau=1.0, copy=1.0)
        capped["select"].update(scene_gap_s=10**9, per_scene=1)
        a = metrics.backtest(years, truth["years"], [], free)
        b = metrics.backtest(years, truth["years"], [], capped)
        assert a["rows"] != b["rows"]
