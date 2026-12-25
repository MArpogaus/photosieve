"""Tests of photosieve.feed: the scopes, the scores, the views and the files."""

import json
import re
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import REPO

from photosieve import data, feed
from photosieve.scopes import LIBRARY, Scope
from photosieve.trips import locate

FEED = yaml.safe_load((REPO / "params" / "feed.yaml").read_text())


def _where(target):
    """Return the trips and places of the photos of one year."""
    return locate(target.meta.assign(preview="p"), 1)


def _structure(target, score=None):
    kind = "quality" if score is None else "taste"
    score = feed.quality_score(target.meta) if score is None else score
    return feed.structure(target, score, kind, _where(target), FEED)


class TestQualityScore:
    """The quality score needs no favorites."""

    def test_sharp_face_and_exposure_count(self):
        """A sharper photo, a face and a good exposure each raise the score."""
        meta = pd.DataFrame(
            {
                "sharpness": [1.0, 2.0, 2.0, 2.0],
                "dark": [0.0, 0.0, 0.0, 0.9],
                "bright": [0.0, 0.0, 0.0, 0.0],
                "faces": [0, 0, 1, 1],
            }
        )
        score = feed.quality_score(meta)
        assert score[0] < score[1] < score[2]
        assert score[3] < score[2]
        assert ((score >= 0) & (score <= 1 + feed.FACE_BONUS)).all()

    def test_a_face_does_not_beat_a_sharp_photo(self):
        """A face adds a small bonus: the blurriest face loses to a sharp photo."""
        n = 1000
        meta = pd.DataFrame(
            {
                "sharpness": np.arange(n, dtype=float),
                "dark": np.zeros(n),
                "bright": np.zeros(n),
                "faces": np.r_[1, np.zeros(n - 1, int)],
            }
        )
        score = feed.quality_score(meta)
        assert score.argmax() == n - 1
        assert score[0] == pytest.approx(0.5 * (1 + 1 / n) + feed.FACE_BONUS)

    def test_empty_year(self):
        """A year without photos has no scores."""
        meta = pd.DataFrame({c: [] for c in ("sharpness", "dark", "bright", "faces")})
        assert feed.quality_score(meta).shape == (0,)


class TestOpen:
    """A result is open while a later run can still add photos to it."""

    TODAY = date(2026, 12, 22)

    @pytest.mark.parametrize(
        ("result", "found"),
        [
            ({"by": "year", "year": 2026, "key": "2026"}, True),
            ({"by": "year", "year": 2025, "key": "2025"}, False),
            ({"by": "place", "year": 2026, "key": "2026-ab"}, True),
            ({"by": "place", "year": 2025, "key": "2025-ab"}, False),
            (
                {"by": "trip", "year": 2026, "key": "2026-12-15", "end": "2026-12-19"},
                True,
            ),
            (
                {"by": "trip", "year": 2026, "key": "2026-12-15", "end": "2026-12-18"},
                False,
            ),
        ],
    )
    def test_each_period(self, result, found):
        """A trip stays open 3 days after its last day."""
        assert feed.is_open(result, self.TODAY) is found


class TestStructure:
    """Bursts lie inside motives, and the views split each part."""

    def test_each_burst_lies_in_one_motive(self, years):
        """A burst never spans two motives."""
        s = _structure(years[max(years)])
        pairs = pd.DataFrame({"burst": s.burst, "motive": s.motive})
        assert (pairs.groupby("burst")["motive"].nunique() == 1).all()

    def test_views_split_the_part(self, years):
        """Each photo is a burst top, a favorite or a delete candidate."""
        target = years[max(years)]
        s = _structure(target)
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, np.ones(len(target.fileid), dtype=bool), scope)
        delete = set(found["delete"].tolist())
        assert not delete & set(target.fileid[target.favorite].tolist())
        assert not delete & set(found["best"].tolist())
        tops = target.fileid[
            feed._top(np.arange(len(target.fileid)), s.burst, s.target, s.quality)
        ]
        assert delete | set(tops.tolist()) | set(
            target.fileid[target.favorite].tolist()
        ) == set(target.fileid.tolist())

    def test_best_is_one_per_motive_and_favorite_first(self, years):
        """Best holds one photo per motive; a liked motive shows a favorite."""
        target = years[max(years)]
        s = _structure(target)
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, np.ones(len(target.fileid), dtype=bool), scope)
        row = pd.Series(np.arange(len(target.fileid)), index=target.fileid)
        rows = row.loc[found["best"]].to_numpy()
        assert len(np.unique(s.motive[rows])) == len(rows) == len(np.unique(s.motive))
        liked = np.unique(s.motive[target.favorite])
        shown = s.motive[rows][target.favorite[rows]]
        assert set(liked.tolist()) == set(shown.tolist())
        assert (np.diff(s.score[rows]) <= 0).all()

    def test_a_shared_top_keeps_the_best_own_photo(self, years):
        """A shared photo is no delete candidate and keeps no own photo out."""
        target = years[max(years)]
        s = _structure(target)
        rows = np.arange(len(target.fileid))
        size = np.bincount(s.burst)
        top = next(
            t
            for t in feed._top(rows, s.burst, s.target, s.quality)
            if size[s.burst[t]] >= 2
            and not target.favorite[s.burst == s.burst[t]].any()
        )
        own = np.ones(len(rows), dtype=bool)
        own[top] = False
        shared = _structure(replace(target, meta=target.meta.assign(own=own)))
        scope = Scope("year", "year", 1, 30)
        found = feed.views(shared, np.ones(len(rows), dtype=bool), scope)
        burst = set(target.fileid[s.burst == s.burst[top]].tolist())
        kept = burst - set(found["delete"].tolist())
        assert target.fileid[top] in kept
        assert len(kept) == 2

    def test_each_delete_candidate_names_the_top_own_photo(self, years):
        """The keeper of a delete candidate is the top own photo of its burst."""
        target = years[max(years)]
        s = _structure(target)
        rows = np.arange(len(target.fileid))
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, np.ones(len(rows), dtype=bool), scope)
        assert len(found["keeper"]) == len(found["delete"]) > 0
        row = pd.Series(rows, index=target.fileid)
        tops = feed._top(rows, s.burst, s.target, s.quality)
        top_of = pd.Series(target.fileid[tops], index=s.burst[tops])
        bursts = s.burst[row.loc[found["delete"]].to_numpy()]
        assert (found["keeper"] == top_of.loc[bursts].to_numpy()).all()
        assert not set(found["keeper"].tolist()) & set(found["delete"].tolist())

    def test_the_quality_score_picks_the_top_of_a_burst(self, years):
        """A taste score in reverse order changes no keeper of a burst."""
        target = years[max(years)]
        s = _structure(target)
        rows = np.arange(len(target.fileid))
        scope = Scope("year", "year", 1, 30)
        everything = np.ones(len(rows), dtype=bool)
        taste = _structure(target, score=-s.quality)
        found = feed.views(taste, everything, scope)
        before = feed.views(s, everything, scope)
        assert len(found["keeper"]) > 0
        assert set(found["keeper"].tolist()) == set(before["keeper"].tolist())
        assert set(found["delete"].tolist()) == set(before["delete"].tolist())
        assert not (found["delete"] == before["delete"]).all()
        assert not set(found["best"].tolist()) & set(found["delete"].tolist())

    def test_the_taste_picks_the_top_of_a_burst_when_asked(self, years):
        """With taste_bursts the score, not the quality score, picks each burst top."""
        target = years[max(years)]
        s = _structure(target)
        rows = np.arange(len(target.fileid))
        everything = np.ones(len(rows), dtype=bool)
        scope = Scope("year", "year", 1, 30)
        reverse = -s.quality
        taste = feed.structure(target, reverse, "taste", _where(target), FEED, True)
        found = feed.views(taste, everything, scope)
        tops = feed._top(rows, s.burst, target, reverse)
        top_of = pd.Series(target.fileid[tops], index=s.burst[tops])
        row = pd.Series(rows, index=target.fileid)
        bursts = s.burst[row.loc[found["delete"]].to_numpy()]
        assert len(found["keeper"]) > 0
        assert (found["keeper"] == top_of.loc[bursts].to_numpy()).all()
        assert set(found["best"].tolist()) <= set(top_of.tolist())
        before = feed.views(s, everything, scope)
        assert set(found["keeper"].tolist()) != set(before["keeper"].tolist())

    def test_best_and_picks_never_hold_a_delete_candidate(self, years):
        """The taste top of a motive inside a burst yields to the burst top."""
        s = _structure(years[max(years)])
        rows = np.arange(len(s.target.fileid))
        burst = np.flatnonzero(np.bincount(s.burst) >= 2)[0]
        motive = s.motive == s.motive[s.burst == burst][0]
        target = replace(s.target, favorite=s.target.favorite & ~motive)
        s = _structure(target)
        top = feed._top(rows[s.burst == burst], s.burst, s.target, s.quality)[0]
        member = next(r for r in rows[s.burst == burst] if r != top)
        score = s.quality.copy()
        score[member] = score.max() + 1.0
        taste = _structure(target, score=score)
        scope = Scope("year", "year", 1, 30)
        found = feed.views(taste, np.ones(len(rows), dtype=bool), scope)
        assert target.fileid[member] in found["delete"]
        assert target.fileid[member] not in found["best"]
        assert not set(found["best"].tolist()) & set(found["delete"].tolist())
        assert not set(found["picks"].tolist()) & set(found["delete"].tolist())

    @staticmethod
    def _burst_without_favorites(years, size):
        """Return a structure, the rows of a burst and its quality order."""
        s = _structure(years[max(years)])
        burst = np.flatnonzero(np.bincount(s.burst) >= size)[0]
        motive = s.motive == s.motive[s.burst == burst][0]
        s = _structure(replace(s.target, favorite=s.target.favorite & ~motive))
        members = np.flatnonzero(s.burst == burst)
        return s, members, members[np.argsort(-s.quality[members], kind="stable")]

    def test_a_smaller_copy_goes_and_names_the_larger(self, years):
        """The top of a burst with a larger copy beside it is a delete candidate.

        It goes also when the score ranks it first, so it is no best photo.
        """
        s, members, order = self._burst_without_favorites(years, 2)
        top = order[0]
        larger = top + 1 if top + 1 in members else top - 1
        meta, emb = s.target.meta.copy(), s.target.emb.copy()
        meta.iloc[larger, meta.columns.get_loc("epoch")] = meta["epoch"].iloc[top]
        emb[larger] = emb[top]
        meta.iloc[top, [meta.columns.get_loc("w"), meta.columns.get_loc("h")]] = [
            2000,
            1500,
        ]
        score = s.quality.copy()
        score[top] = score.max() + 1.0
        s = _structure(replace(s.target, meta=meta, emb=emb), score=score)
        keeper = s.keeper[top]
        assert keeper >= 0
        assert s.keeper[keeper] < 0
        pixels = meta["w"].to_numpy() * meta["h"].to_numpy()
        assert pixels[top] < pixels[keeper]
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, np.ones(len(s.target.fileid), dtype=bool), scope)
        fileid = s.target.fileid
        delete = dict(
            zip(found["delete"].tolist(), found["keeper"].tolist(), strict=True)
        )
        assert delete[fileid[top]] == fileid[keeper]
        assert fileid[top] not in found["best"]
        assert fileid[top] not in found["picks"]

    @pytest.mark.parametrize("change", ["direct", "chain", "favorite", "shared"])
    def test_a_copy_names_the_larger_copy_or_its_keeper(
        self, years, monkeypatch, change
    ):
        """A smaller copy goes with the larger copy, or with its keeper.

        The copy lies in another burst, so the rule of the burst alone gives
        another keeper. A favorite stays, and a shared larger copy counts not.
        """
        s, members, order = self._burst_without_favorites(years, 3)
        larger = order[0] if change == "direct" else order[1]
        meta, favorite = s.target.meta.copy(), s.target.favorite.copy()
        own = meta["own"].to_numpy(bool)
        small = next(r for r in np.flatnonzero(own & ~favorite) if r not in members)
        meta.iloc[small, [meta.columns.get_loc("w"), meta.columns.get_loc("h")]] = [
            2000,
            1500,
        ]
        if change == "favorite":
            favorite[small] = True
        if change == "shared":
            meta.iloc[larger, meta.columns.get_loc("own")] = False
        fileid = s.target.fileid
        calls = []

        def found(meta, emb, cos):
            calls.append((meta["fileid"].tolist(), len(emb), cos))
            ids = meta["fileid"].tolist()
            keeper = np.full(len(ids), -1)
            if fileid[larger] in ids:
                keeper[ids.index(fileid[small])] = ids.index(fileid[larger])
            return keeper

        monkeypatch.setattr(feed, "copies", found)
        s = _structure(replace(s.target, meta=meta, favorite=favorite))
        mine = fileid[meta["own"].to_numpy(bool)].tolist()
        assert calls == [(mine, len(mine), FEED["copies"]["cos"])]
        expected = {
            "direct": larger,
            "chain": order[0],
            "favorite": -1,
        }
        if change == "shared":
            assert s.keeper[small] != order[0]
        else:
            assert s.keeper[small] == expected[change]

    def test_a_part_shows_the_verdicts_of_the_year(self, years):
        """A part without the top of a burst keeps the members as candidates."""
        s = _structure(years[max(years)])
        rows = np.arange(len(s.target.fileid))
        burst = np.flatnonzero(np.bincount(s.burst) >= 3)[0]
        motive = s.motive == s.motive[s.burst == burst][0]
        s = _structure(replace(s.target, favorite=s.target.favorite & ~motive))
        top = feed._top(rows[s.burst == burst], s.burst, s.target, s.quality)[0]
        part = rows != top
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, part, scope)
        members = s.target.fileid[(s.burst == burst) & part]
        assert set(members) <= set(found["delete"].tolist())
        assert not set(members) & set(found["best"].tolist())
        assert not set(members) & set(found["picks"].tolist())
        keeper = dict(
            zip(found["delete"].tolist(), found["keeper"].tolist(), strict=True)
        )
        assert {keeper[m] for m in members.tolist()} == {s.target.fileid[top]}

    def test_a_photo_with_more_pixels_than_its_keeper_stays(self, years):
        """A candidate never has more pixels than its keeper; equal is fine."""
        target = years[max(years)]
        s = _structure(target)
        scope = Scope("year", "year", 1, 30)
        everything = np.ones(len(target.fileid), dtype=bool)
        found = feed.views(s, everything, scope)
        row = pd.Series(np.arange(len(target.fileid)), index=target.fileid)
        larger, equal = row.loc[found["delete"][:2]].to_numpy()
        meta = target.meta.copy()
        meta.iloc[larger, meta.columns.get_loc("w")] += 1
        bigger = _structure(replace(target, meta=meta))
        after = feed.views(bigger, everything, scope)
        assert target.fileid[larger] not in after["delete"]
        assert target.fileid[equal] in after["delete"]
        assert len(after["delete"]) == len(found["delete"]) - 1

    @pytest.mark.parametrize("sides", [["w"], ["h"], ["w", "h"]])
    def test_a_photo_with_an_unknown_size_is_no_candidate(self, years, sides):
        """A width or height of 0 means that the photo may be the larger one."""
        s, _, order = self._burst_without_favorites(years, 3)
        assert (s.keeper[order[1:]] == order[0]).all()
        meta = s.target.meta.copy()
        meta.loc[order[1], sides] = 0
        after = _structure(replace(s.target, meta=meta))
        assert after.keeper[order[1]] == -1
        assert (after.keeper[order[2:]] == order[0]).all()

    def test_a_photo_with_an_unknown_size_is_no_keeper(self, years):
        """It keeps no other shot of its burst and no strict copy."""
        s, members, order = self._burst_without_favorites(years, 2)
        top = order[0]
        copy = top + 1 if top + 1 in members else top - 1
        meta, emb = s.target.meta.copy(), s.target.emb.copy()
        meta.loc[copy, "epoch"] = meta["epoch"].iloc[top]
        meta.loc[copy, ["w", "h"]] = [2000, 1500]
        meta.loc[top, ["w", "h"]] = 0
        emb[copy] = emb[top]
        s = _structure(replace(s.target, meta=meta, emb=emb))
        assert (s.keeper[members] == -1).all()

    def test_a_second_favorite_of_a_burst_is_no_delete_candidate(self, years):
        """Two favorites of one burst both stay out of the view delete."""
        target = years[max(years)]
        rows = np.arange(len(target.fileid))
        s = _structure(target)
        size = np.bincount(s.burst)
        burst = next(
            b
            for b in np.flatnonzero(size >= 3)
            if not target.favorite[s.burst == b].any()
        )
        members = rows[s.burst == burst]
        favorite = target.favorite.copy()
        favorite[members[:2]] = True
        liked = _structure(replace(target, favorite=favorite))
        scope = Scope("year", "year", 1, 30)
        found = feed.views(liked, np.ones(len(rows), dtype=bool), scope)
        delete = set(found["delete"].tolist())
        assert not delete & set(target.fileid[members[:2]].tolist())
        assert delete & set(target.fileid[members[2:]].tolist())

    def test_delete_is_worst_first(self, years):
        """The delete view starts with the lowest score."""
        target = years[max(years)]
        s = _structure(target)
        scope = Scope("year", "year", 1, 30)
        found = feed.views(s, np.ones(len(target.fileid), dtype=bool), scope)
        score = pd.Series(s.score, index=target.fileid).loc[found["delete"]]
        assert (np.diff(score.to_numpy()) >= 0).all()

    @staticmethod
    def _bursts(years):
        """Return a year whose bursts are its motives."""
        s = _structure(years[max(years)])
        return replace(s, motive=s.burst)

    @staticmethod
    def _picks(s, share, by="year"):
        everything = np.ones(len(s.target.fileid), dtype=bool)
        found = feed.views(s, everything, Scope("s", by, 1, share))
        row = pd.Series(np.arange(len(everything)), index=s.target.fileid)
        return row.loc[found["picks"]].to_numpy(), row.loc[found["best"]].to_numpy()

    @pytest.mark.parametrize("by", ["year", "trip"])
    def test_picks_are_a_share_of_the_motives_in_time_order(self, years, by):
        """25 percent, rounded up, one photo per motive, each of them in best."""
        s = self._bursts(years)
        picks, best = self._picks(s, 25, by)
        assert len(best) > 4 * feed.MIN_PICKS
        assert len(picks) == int(np.ceil(len(best) / 4))
        shares = {len(self._picks(s, p, by)[0]) * 100 - p * len(best) for p in (31, 47)}
        assert all(0 <= rest < 100 for rest in shares)
        assert shares != {0}
        assert set(picks) <= set(best)
        assert (np.diff(picks) > 0).all()

    def test_a_small_result_has_at_least_10_picks(self, years):
        """1 percent gives 10 picks, or each motive when there are fewer."""
        s = self._bursts(years)
        assert len(self._picks(s, 1)[0]) == feed.MIN_PICKS == 10
        few = replace(s, motive=s.motive % 3)
        assert len(self._picks(few, 1)[0]) == 3

    def test_picks_stop_at_the_largest_number(self, years, monkeypatch):
        """No result has more than K_MAX picks."""
        monkeypatch.setattr(feed, "K_MAX", 12)
        assert len(self._picks(self._bursts(years), 100)[0]) == 12

    @pytest.mark.parametrize("by", ["year", "trip"])
    def test_favorites_are_picks_before_better_photos(self, years, by):
        """The favorites have the lowest score and win; the best of too many stay."""
        target = years[max(years)]
        base = _structure(target)
        score = (
            np.where(target.favorite, -1.0, 1.0) + np.arange(len(target.fileid)) / 1e6
        )
        day = np.where(target.favorite, "2024-05-01", "2024-05-02")
        s = replace(base, motive=base.burst, score=score, day=day)
        liked = np.flatnonzero(target.favorite)
        assert len(liked) > feed.MIN_PICKS
        picks, _ = self._picks(s, 1, by)
        np.testing.assert_array_equal(picks, liked[-feed.MIN_PICKS :])
        assert set(liked) <= set(self._picks(s, 100, by)[0])

    def test_each_day_of_a_trip_has_a_pick(self, years):
        """One day holds the best scores; a trip still shows its other days."""
        target = years[max(years)]
        target = replace(target, favorite=np.zeros(len(target.fileid), dtype=bool))
        base = _structure(target)
        n = len(target.fileid)
        day = np.asarray([f"2024-05-0{1 + i * 5 // n}" for i in range(n)])
        s = replace(base, motive=base.burst, score=-np.arange(n, dtype=float), day=day)
        assert set(day[self._picks(s, 1, "trip")[0]]) == set(day)
        assert set(day[self._picks(s, 1, "year")[0]]) == {day[0]}


def _shots(*rows):
    """A year of own photos of one scene: second, sharpness, place and width."""
    table = pd.DataFrame(rows, columns=["epoch", "sharpness", "place", "w"])
    n = len(table)
    meta = table.assign(
        fileid=np.arange(1, n + 1),
        etag="e",
        datetaken=pd.Timestamp("2024-05-01 10:00")
        + pd.to_timedelta(table["epoch"], unit="s"),
        h=3000,
        lat=np.nan,
        lon=np.nan,
        faces=0,
        face_max_area=0.0,
        own=True,
        country="",
        dhash=np.zeros(n, np.uint64),
        dark=0.0,
        bright=0.0,
    )
    emb = np.tile(np.array([1, 0], np.float32), (n, 1))
    none, liked = np.zeros(0, np.int64), np.zeros(n, dtype=bool)
    return data.YearData(2024, meta, emb, liked, liked, none, none)


def _views(s, scope=None):
    """Return the fileids per view of each place, or of the whole year."""
    scope = scope or Scope("s", "year", 1, 100)
    place = s.target.meta["place"].to_numpy(str)
    return {
        p: {
            name: feed.views(s, place == p, scope)[name].tolist() for name in feed.VIEWS
        }
        for p in sorted(set(place) - {""})
    }


class TestPool:
    """A part picks among its photos without the candidates, and their keepers."""

    def test_a_keeper_outside_the_part_is_best_and_pick(self):
        """The sharpest shot of a burst has no place; the place still shows it."""
        s = _structure(
            _shots((0, 3, "", 4000), (2, 2, "Rom", 4000), (4, 1, "Rom", 4000))
        )
        assert _views(s) == {"Rom": {"picks": [1], "best": [1], "delete": [3, 2]}}

    def test_a_copy_after_a_shared_photo_names_its_larger_photo(self):
        """The rows of the own photos are not the rows of the year."""
        t = _shots((0, 5, "Rom", 4000), (1000, 1, "Rom", 4000), (1001, 9, "Rom", 2000))
        t.meta.loc[0, "own"] = False
        t.meta.loc[2, "h"] = 1500
        assert _structure(t).keeper.tolist() == [-1, -1, 1]

    def test_a_sharp_small_copy_is_no_keeper_of_its_burst(self):
        """The sharpest shot has a larger copy: the burst keeps the larger one."""
        target = _shots((0, 9, "Rom", 2000), (1, 3, "Rom", 4000), (4, 1, "Rom", 4000))
        target.meta.loc[0, "h"] = 1500
        assert _structure(target).keeper.tolist() == [1, -1, 1]

    def test_each_part_of_a_motive_shows_its_own_best_photo(self):
        """Two bursts of one motive lie in two places: each place has a best photo."""
        s = _structure(
            _shots(
                (0, 9, "Paris", 4000),
                (1000, 1, "Rom", 4000),
                (1002, 2, "Rom", 4000),
                (2000, 3, "Rom", 4000),
            )
        )
        assert len(np.unique(s.motive)) == 1
        assert len(np.unique(s.burst)) == 3
        found = _views(s)
        assert found == {
            "Paris": {"picks": [1], "best": [1], "delete": []},
            "Rom": {"picks": [4], "best": [4], "delete": [2]},
        }
        whole = feed.views(s, np.ones(4, dtype=bool), Scope("s", "year", 1, 100))
        assert whole["best"].tolist() == whole["picks"].tolist() == [1]
        assert whole["delete"].tolist() == [2]

    @pytest.mark.parametrize(("taste_bursts", "best"), [(False, 1), (True, 2)])
    def test_the_quality_picks_the_top_of_a_burst_in_the_pool(self, taste_bursts, best):
        """A larger photo is no candidate; the burst top follows taste_bursts."""
        target = _shots((0, 3, "Rom", 4000), (2, 1, "Rom", 5000))
        score = np.array([0.0, 1.0])
        where = _where(target)
        s = feed.structure(target, score, "taste", where, FEED, taste_bursts)
        found = _views(s)
        assert found["Rom"]["best"] == found["Rom"]["picks"] == [best]

    def test_the_score_picks_the_top_of_a_motive_in_the_pool(self):
        """Two bursts of a motive: the score, not the quality, ranks their tops."""
        target = _shots((0, 3, "Rom", 4000), (1000, 1, "Rom", 4000))
        s = _structure(target, score=np.array([0.0, 1.0]))
        found = _views(s)
        assert found["Rom"] == {"picks": [2], "best": [2], "delete": []}


class TestParts:
    """A scope splits a year by its grouping."""

    def test_trips_and_places_split_the_year(self, trip_years):
        """Each photo with a position lies in one part; a small part goes."""
        s = _structure(trip_years[max(trip_years)])
        trips = feed.parts(s, Scope("s", "trip", 1, 10))
        places = feed.parts(s, Scope("s", "place", 1, 10))
        found = np.sum([mask for _, mask, _ in trips + places], axis=0)
        known = (s.where["trip"] != "") | s.target.meta["lat"].notna().to_numpy()
        assert (found == known.to_numpy()).all()
        sizes = [int(mask.sum()) for _, mask, _ in trips]
        cut = Scope("s", "trip", max(sizes), 10)
        assert len(feed.parts(s, cut)) == sizes.count(max(sizes))

    def test_a_result_counts_the_favorites_of_its_part(self, trip_years):
        """The favorites of a trip and a place result are those of the part only."""
        target = trip_years[max(trip_years)]
        s = _structure(target)
        scopes = [Scope("trips", "trip", 1, 10), Scope("places", "place", 1, 10)]
        counts = [r["favorites"] for r in feed.make_results(s, scopes)[0]]
        masks = [mask for scope in scopes for _, mask, _ in feed.parts(s, scope)]
        assert counts == [int((mask & target.favorite).sum()) for mask in masks]
        assert max(counts) > 0

    @pytest.mark.parametrize("by", ["year", "place"])
    def test_keys_stay_when_photos_go(self, trip_years, by):
        """Removing photos of a part keeps the key of the part."""
        target = trip_years[max(trip_years)]
        scope = Scope("s", by, 1, 10)
        ((key, mask, _),) = feed.parts(_structure(target), scope)
        rows = np.flatnonzero(mask)
        keep = np.ones(len(mask), dtype=bool)
        keep[rows[1::2]] = False
        after = feed.parts(_structure(target.take(keep)), scope)
        assert [k for k, _, _ in after] == [key]

    def test_places_have_a_hashed_key(self, trip_years):
        """The key holds the year and a hash of the town."""
        target = trip_years[max(trip_years)]
        scope = Scope("s", "place", 1, 10)
        keys = set()
        for town in ("Rom", "Paris"):
            meta = target.meta.assign(place=town)
            ((key, _, extra),) = feed.parts(
                _structure(replace(target, meta=meta)), scope
            )
            assert re.fullmatch(rf"{target.year}-[0-9a-f]{{12}}", key)
            assert extra == {"place": town}
            keys.add(key)
        assert len(keys) == 2


def _with_people(target, every, names):
    """Say that every n-th photo of the year shows these people."""
    people = np.full(len(target.meta), "[]", dtype=object)
    people[::every] = json.dumps(names)
    return replace(target, meta=target.meta.assign(people=people))


class TestPeople:
    """The scope people takes the photos of all years that show a group."""

    def _joined(self, years, shows):
        return feed.join(
            [
                _structure(_with_people(t, *shows.get(y, (1, []))))
                for y, t in years.items()
            ]
        )

    def test_a_group_needs_each_of_its_people(self, years):
        """A photo of Ada alone counts for Ada and not for Ada and Bo."""
        first, second = sorted(years)[:2]
        s = self._joined(years, {first: (1, ["Ada"]), second: (2, ["Bo", "Ada"])})
        groups = (("Ada",), ("Ada", "Bo"), ("Cy",))
        found = feed.parts(s, Scope("people", "people", 1, 10, groups))
        assert [extra["people"] for _, _, extra in found] == ["Ada", "Ada, Bo"]
        both = (len(years[second].meta) + 1) // 2
        counts = [int(mask.sum()) for _, mask, _ in found]
        assert counts == [len(years[first].meta) + both, both]
        cut = Scope("people", "people", both + 1, 10, groups)
        assert len(feed.parts(s, cut)) == 1

    def test_the_key_does_not_depend_on_the_order(self, years):
        """The same people give the same id."""
        s = self._joined(years, {min(years): (1, ["Ada", "Bo"])})
        keys = {
            feed.parts(s, Scope("people", "people", 1, 10, (group,)))[0][0]
            for group in (("Ada", "Bo"), ("Bo", "Ada"))
        }
        assert len(keys) == 1
        assert re.fullmatch("[0-9a-f]{12}", keys.pop())

    def test_the_years_share_the_picks(self, years):
        """A year with few photos gets as many picks as one with many."""
        few, many = sorted(years)[:2]
        s = self._joined(years, {few: (8, ["Ada"]), many: (1, ["Ada"])})
        s = replace(s, motive=s.burst)
        scope = Scope("people", "people", 1, 1, (("Ada",),))
        ((result,), table) = feed.make_results(s, [scope])
        picks = table[table["view"] == "picks"]
        assert picks["taken"].str[:4].value_counts().to_dict() == {
            str(few): feed.MIN_PICKS // 2,
            str(many): feed.MIN_PICKS // 2,
        }
        assert result["views"]["delete"] == 0
        assert set(table["view"]) == {"picks", "best"}

    def test_the_library_holds_the_weak_shots_of_all_years(self, years):
        """The library has each weak shot once; the results of years have none."""
        single = {y: _structure(t) for y, t in years.items()}
        weak = sum(int((s.keeper >= 0).sum()) for s in single.values())
        scopes = [Scope("year", "year", 1, 30), LIBRARY]
        results, table = feed.make_results(feed.join(list(single.values())), scopes)
        delete = table[table["view"] == "delete"]
        assert set(delete["result"]) == {"library:all"}
        assert len(delete) == delete["fileid"].nunique() == weak > 0
        assert not set(delete["keeper"]) & set(delete["fileid"])
        assert [r["views"]["delete"] for r in results] == [0] * len(years) + [weak]
        assert results[-1]["photos"] == sum(len(t.fileid) for t in years.values())
        assert feed.is_open(results[-1], date(2099, 1, 1))

    def test_the_years_take_turns_in_the_library(self, years):
        """Each round of the best photos has one photo of each year."""
        s = feed.join([_structure(t) for t in years.values()])
        _, table = feed.make_results(replace(s, motive=s.burst), [LIBRARY])
        best = table[table["view"] == "best"]
        rounds = best["taken"].str[:4].head(3 * len(years))
        assert rounds.value_counts().to_dict() == {str(y): 3 for y in years}
        picks = table.loc[table["view"] == "picks", "fileid"]
        assert set(picks) == set(best["fileid"].head(feed.K_MAX))

    def test_an_empty_library_makes_no_result(self, years):
        """Years without an indexed photo give no result."""
        target = next(iter(years.values()))
        s = _structure(target.take(np.zeros(len(target.meta), dtype=bool)))
        assert feed.make_results(s, [LIBRARY])[0] == []

    def test_favorites_come_first_in_each_year(self, years):
        """Each year gives its favorite, then its best photos, in equal turns."""
        n, size = 3, 40
        chosen = list(years.values())[:n]
        s = feed.join([_structure(_with_people(t, 1, ["Ada"])) for t in chosen])
        first = np.cumsum([0, *(len(t.meta) for t in chosen[:-1])])
        rows = (first[:, None] + np.arange(size)).ravel()
        score = np.tile(np.arange(size)[::-1] / size, n)
        liked = np.tile(np.arange(size) == size - 1, n)
        meta = s.target.meta.iloc[rows].reset_index(drop=True)
        target = replace(s.target, meta=meta, favorite=liked)
        alone = np.arange(n * size)
        s = replace(
            s, target=target, score=score, inner=score, motive=alone, burst=alone,
            day=s.day[rows], keeper=np.full(n * size, -1),
        )  # fmt: skip
        scope = Scope("people", "people", 1, 18, (("Ada",),))
        ((_, mask, _),) = feed.parts(s, scope)
        best = {0: 7, 1: 6, 2: 6}
        want = [y * size + i for y in best for i in (*range(best[y]), size - 1)]
        assert feed.views(s, mask, scope)["picks"].tolist() == [
            s.target.fileid[row] for row in want
        ]

    def test_each_photo_shows_the_group(self, years):
        """A better shot without the person does not take the place of a photo."""
        s = _structure(next(iter(years.values())))
        weak = int(np.flatnonzero(s.keeper >= 0)[0])
        people = np.full(len(s.score), "[]", dtype=object)
        people[weak] = '["Ada"]'
        scope = Scope("people", "people", 1, 100, (("Ada",),))
        for names, shown in (("[]", weak), ('["Ada"]', int(s.keeper[weak]))):
            people[s.keeper[weak]] = names
            meta = s.target.meta.assign(people=people)
            alone = replace(s, target=replace(s.target, meta=meta))
            ((_, mask, _),) = feed.parts(alone, scope)
            found = feed.views(alone, mask, scope)
            assert found["best"].tolist() == [s.target.fileid[shown]]
            assert found["picks"].tolist() == found["best"].tolist()


class TestJoin:
    """The years of a library in one structure."""

    def test_each_year_keeps_its_results(self, years):
        """The year results of the joined years are those of each year alone."""
        alone = [_structure(y) for y in years.values()]
        scopes = [Scope("year", "year", 1, 10)]
        results, table = feed.make_results(feed.join(alone), scopes)
        single = [feed.make_results(s, scopes) for s in alone]
        assert results == [r for found, _ in single for r in found]
        pd.testing.assert_frame_equal(table, feed.photo_table([t for _, t in single]))

    def test_a_trip_over_new_year_is_one_result(self, years):
        """The result has the days of both years and the year of its end."""
        first, second = (years[y] for y in sorted(years)[:2])
        held = []
        for target, rows in ((first, slice(-9, None)), (second, slice(9))):
            s = _structure(target)
            trip = np.full(len(s.score), "", dtype=object)
            trip[np.argsort(s.day, kind="stable")[rows]] = "a"
            held.append(replace(s, where=s.where.assign(trip=trip, name="Farland")))
        scope = Scope("trips", "trip", 1, 100)
        ((result,), table) = feed.make_results(feed.join(held), [scope])
        assert (result["photos"], result["year"]) == (18, second.year)
        assert result["start"][:4] == str(first.year)
        assert result["end"][:4] == str(second.year)
        shown = set(table["fileid"])
        assert shown & set(first.fileid)
        assert shown & set(second.fileid)
