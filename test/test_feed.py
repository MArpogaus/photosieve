"""Tests of photosieve.feed: the scopes, the scores, the views and the files."""

import json
import re
import shutil
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import MODEL, REPO, load_years, variant

from photosieve import data, feed, index, run
from photosieve.feed import Scope, read_scopes
from photosieve.trips import locate

YEAR = {"name": "year", "by": "year", "min_photos": 1, "share": 30}
FEED = yaml.safe_load((REPO / "params" / "feed.yaml").read_text())
TEMPLATE = yaml.safe_load((REPO / "scopes.yaml").read_text())


def _content(*entries):
    return {"scopes": list(entries)}


def _where(target):
    """Return the trips and places of the photos of one year."""
    return locate(target.meta.assign(preview="p"), 1)


def _structure(target, score=None):
    kind = "quality" if score is None else "taste"
    score = feed.quality_score(target.meta) if score is None else score
    return feed.structure(target, score, kind, _where(target), FEED)


@pytest.fixture
def home(state, library, tmp_path):
    """A copy of the session state, with params for all years of the library."""
    root = tmp_path / "state"
    shutil.copytree(state, root)
    years = library[1]["years"]
    params = {"years": list(years), "window": {}, "variant": "moment"}
    return root, params, years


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


TODAY = date(2026, 12, 22)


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
    return run.make_feed(
        root,
        manifest,
        config,
        FEED,
        states,
        where,
        training,
        MODEL,
        scopes,
        today,
        verdict,
    )


PASS = {"decision": {"pass": True}}


def _drop(target, keep):
    return replace(
        target,
        meta=target.meta[keep].reset_index(drop=True),
        emb=target.emb[keep],
        favorite=target.favorite[keep],
        feed_favorite=target.feed_favorite[keep],
    )


class TestReadScopes:
    """The scopes of a user are checked before any work."""

    def test_template_parses(self):
        """The template scopes.yaml of the repository holds 4 valid scopes."""
        found = read_scopes(yaml.safe_load((REPO / "scopes.yaml").read_text()))
        assert [s.by for s in found] == ["year", "trip", "place", "people"]

    def test_entry_parses(self):
        """An entry parses into its fields."""
        assert read_scopes(_content(YEAR)) == [Scope("year", "year", 1, 30)]

    def test_long_name_and_large_minimum_parse(self):
        """A name of 32 characters and any minimum of photos pass."""
        entry = {**YEAR, "name": "a" * 32, "min_photos": 10**9}
        assert read_scopes(_content(entry))[0].min_photos == 10**9

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"by": "week"}, "by of scope year must be year, trip, place or"),
            ({"by": None}, "by of scope year must be year, trip, place or"),
            ({"share": 0}, r"share of scope year must be in 1\.\.100"),
            ({"share": 101}, r"share of scope year must be in 1\.\.100"),
            ({"share": True}, r"share of scope year must be in 1\.\.100"),
            ({"share": 2.0}, r"share of scope year must be in 1\.\.100"),
            ({"min_photos": 0}, "min_photos of scope year must be 1 or more"),
            ({"min_photos": True}, "min_photos of scope year must be 1 or more"),
            ({"name": "Year"}, "bad scope name 'Year'"),
            ({"name": "a:b"}, "bad scope name 'a:b'"),
            ({"name": 2024}, "bad scope name 2024"),
            ({"name": "a" * 33}, "name of scope a+ must have at most 32 characters"),
        ],
    )
    def test_bad_entry_fails(self, change, message):
        """Each field is checked: name, by, min_photos and share."""
        with pytest.raises(ValueError, match=message):
            read_scopes(_content({**YEAR, **change}))

    @pytest.mark.parametrize(
        ("entry", "has"),
        [
            ({**YEAR, "extra": 1}, "by, extra, min_photos, name, share"),
            ({"name": "year"}, "name"),
            ("year", "none"),
        ],
    )
    def test_wrong_keys_fail(self, entry, has):
        """An entry needs exactly the 4 keys."""
        with pytest.raises(ValueError, match=f"it has {has}$"):
            read_scopes(_content(entry))

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (None, "scopes.yaml takes only the keys"),
            ([YEAR], "scopes.yaml takes only the keys"),
            ({"scopes": [YEAR], "x": 1}, "scopes.yaml takes only the keys"),
            ({"scopes": []}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": YEAR}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": [YEAR] * 51}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": [YEAR, YEAR]}, "two scopes have the name 'year'"),
        ],
    )
    def test_bad_file_fails(self, content, message):
        """The file holds one list of 1 to 50 entries with unique names."""
        with pytest.raises(ValueError, match=message):
            read_scopes(content)


GOLDEN = json.loads((REPO / "test" / "golden" / "scopes.json").read_text())


class TestSharedRules:
    """The cases of test/golden/scopes.json; rueckschau checks the same cases."""

    def test_the_template_is_a_case(self):
        """The first case holds the template, so the app knows the defaults."""
        assert GOLDEN[0]["content"] == TEMPLATE

    @pytest.mark.parametrize("case", GOLDEN, ids=lambda case: case["case"])
    def test_case(self, tmp_path, case):
        """A case marked ok passes; each other case fails."""
        (tmp_path / "scopes.yaml").write_text(json.dumps(case["content"]))
        if case["ok"]:
            assert run._scopes(tmp_path, REPO)
        else:
            with pytest.raises(ValueError, match=r"^scopes\.yaml: "):
                run._scopes(tmp_path, REPO)


HOST = {
    "years": [2025],
    "variant": "moment",
    "window": {2025: ["2025-06-01", "2025-06-30"]},
}


class TestUserParams:
    """The run reads the file of the user before the targets that use it."""

    def test_missing_file_gives_the_template(self, tmp_path):
        """Without scopes.yaml the user has the template scopes."""
        assert run._scopes(tmp_path, REPO) == read_scopes(TEMPLATE)

    @pytest.mark.parametrize("text", ["", "{}"])
    def test_empty_file_gives_the_template(self, tmp_path, text):
        """A scopes.yaml without a key gives the template scopes."""
        (tmp_path / "scopes.yaml").write_text(text)
        assert run._scopes(tmp_path, REPO) == read_scopes(TEMPLATE)

    def test_own_scopes_replace_the_template(self, tmp_path):
        """The user gets the scopes of the own file only."""
        (tmp_path / "scopes.yaml").write_text(json.dumps(_content(YEAR)))
        assert run._scopes(tmp_path, REPO) == [Scope("year", "year", 1, 30)]

    def test_own_people_keep_the_template_scopes(self, tmp_path):
        """Only the scope people of the template gets the groups of the user."""
        (tmp_path / "scopes.yaml").write_text("people: [[Ada, Bo], [Ada]]")
        found = {s.by: s.people for s in run._scopes(tmp_path, REPO)}
        assert found.pop("people") == (("Ada", "Bo"), ("Ada",))
        assert found == {"year": (), "trip": (), "place": ()}

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[1]", "scopes.yaml: must hold a mapping"),
            ("scopes: [", "scopes.yaml: while parsing"),
            ("scopes: []", "scopes.yaml: scopes must be a list"),
        ],
    )
    def test_broken_file_fails(self, tmp_path, text, message):
        """A broken file names scopes.yaml in the error."""
        (tmp_path / "scopes.yaml").write_text(text)
        with pytest.raises(ValueError, match=message):
            run._scopes(tmp_path, REPO)

    def test_the_file_drops_the_window(self, tmp_path):
        """With scopes.yaml the window of params.yaml does not apply."""
        (tmp_path / "scopes.yaml").write_text("")
        assert run._with_user(HOST, tmp_path) == {
            "years": [2025],
            "variant": "moment",
            "window": {},
        }

    def test_no_file_keeps_the_params(self, tmp_path):
        """A state without scopes.yaml keeps the values of params.yaml."""
        assert run._with_user(HOST, tmp_path) == HOST

    def test_the_run_drops_the_window(self, home, library, monkeypatch):
        """The target feed of a user gets no values of the host user."""
        root, params, years = home
        window = {years[0]: ["2000-01-01", "2000-12-31"]}
        host = {**params, "window": window}
        (root / "params.yaml").write_text(yaml.safe_dump(host))
        (root / "scopes.yaml").write_text("")
        monkeypatch.setattr(run, "_feed", lambda *args: args[1])
        args = SimpleNamespace(target="feed", check=False)
        assert run.run(args, REPO, root) == {**params, "window": {}}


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
                fileids = data.year_rows(manifest, year)["fileid"]
                con.executemany(
                    "DELETE FROM photo WHERE fileid = ?", [(int(f),) for f in fileids]
                )
            con.commit()

    def test_a_lost_index_keeps_the_last_feed(self, home, library, capsys):
        """Without its index the feed exits 1, names the counts and writes nothing."""
        root, params, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        args = (manifest, params, REPO, root, MODEL, _scopes(), False)
        assert run._feed(*args) == 0
        before = self._files(root)
        capsys.readouterr()
        (root / index.FILE).unlink()
        (root / "params.yaml").write_text(yaml.safe_dump(params))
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
        root, _, years = home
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
        root, _, years = home
        self._forget(root, years[:1])
        missing = {years[0]: 100}
        months = [*_scopes(), Scope("m", "year", 1, 5)]
        assert _make(root, years, months, missing=missing) == 0
        before = self._files(root)
        assert _make(root, years, missing=missing) == 0
        assert self._files(root) != before

    def test_a_growing_index_adds_years_each_night(self, home):
        """A new user gets the feed of each night, from no file or an empty one."""
        root, _, years = home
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
        root, _, years = home
        self._forget(root, years[:3])
        missing = dict.fromkeys(years[:3], 100)
        assert _make(root, years, missing=missing) == 0
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none], missing=missing) == 0
        assert json.loads(self._files(root)[0]) == {"results": []}

    def test_a_deleted_year_leaves_the_feed_during_the_first_index(self, home):
        """A year without photos in the manifest does not keep the last feed."""
        root, _, years = home
        self._forget(root, years[:3])
        missing = dict.fromkeys(years[:3], 100)
        assert _make(root, years, missing=missing) == 0
        assert _make(root, years[:-1], missing=missing) == 0
        results = json.loads(self._files(root)[0])["results"]
        assert {r["year"] for r in results} == set(years[3:-1])

    def test_more_years_do_not_hide_a_lost_year(self, home):
        """The feed of a new index with other scopes replaces no lost year."""
        root, _, years = home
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
        root, _, years = home
        assert _make(root, years) == 0
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none]) == 0
        assert json.loads(self._files(root)[0]) == {"results": []}

    @pytest.mark.parametrize("text", ["", "[]", '{"results": [1]}', "{}"])
    def test_a_broken_file_is_no_last_feed(self, home, text):
        """A results.json that holds no results does not stop the feed."""
        root, _, years = home
        (root / "feed").mkdir()
        (root / "feed" / "results.json").write_text(text)
        self._forget(root, years)
        assert _make(root, years, missing=dict.fromkeys(years, 100)) == 0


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
        after = feed.parts(_structure(_drop(target, keep)), scope)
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

    def test_a_run_makes_an_open_result_of_a_person(self, home):
        """The feed of the driver holds the people of the metadata."""
        root, _, years = home
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
        manifest.loc[manifest["year"] == years[0], "people"] = '["Ada"]'
        scope = Scope("people", "people", 1, 10, (("Ada",),))
        assert (
            _make(root, years, [scope], missing={years[1]: 1}, manifest=manifest) == 0
        )
        text = (root / "feed" / "results.json").read_text()
        (result,) = json.loads(text)["results"]
        assert (result["people"], result["open"]) == ("Ada", True)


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


class TestMakeFeed:
    """The target feed writes results.json and photos.tsv."""

    def test_quality_without_a_passed_check(self, home, capsys):
        """Without a passed taste check every year has the quality score."""
        root, _, years = home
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
        root, _, years = home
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
        root, _, years = home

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
        root, _, years = home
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
        root, params, years = home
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
        assert run._feed(manifest, params, src, root, MODEL, _scopes(), False) == 0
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
        root, params, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        fed = manifest["year"].isin(years[-2:]) & manifest["favorite"]
        manifest = manifest.assign(feed_favorite=fed)
        tested, trained = [], []

        def verdict(state, manifest, name, config, feed, years, where, books, *rest):
            tested.append(books)
            return PASS

        fit = run.fit
        monkeypatch.setattr(run, "taste", verdict)
        monkeypatch.setattr(
            run,
            "fit",
            lambda train, config: trained.append(train) or fit(train, config),
        )
        assert run._feed(manifest, params, src, root, MODEL, _scopes(), False) == 0
        n_years = variant("moment")["train"]["n_years"]
        assert tested == [years[:-2]]
        assert [[t.year for t in train] for train in trained] == [years[-n_years:]]
        assert all(t.favorite.any() for t in trained[0])

    def test_a_book_year_outside_the_window_is_no_book_year(
        self, home, src, library, monkeypatch
    ):
        """A book year that its window empties neither trains nor is tested."""
        root, params, years = home
        seen, trained = [], []

        def spy(state, manifest, name, config, feed, years, where, books, *rest):
            seen.append((name, books, rest[-1]))
            return PASS

        def fit(train, config):
            trained.extend(t.year for t in train)
            raise ValueError("no favorites")

        monkeypatch.setattr(run, "taste", spy)
        monkeypatch.setattr(run, "fit", fit)
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        window = {years[-2]: ["1999-01-01", "1999-01-01"]}
        params = {**params, "window": window}
        assert run._feed(manifest, params, src, root, MODEL, _scopes(), True) == 0
        rest = [y for y in years if y != years[-2]]
        assert seen == [("moment", rest, True)]
        assert trained == rest[-variant("moment")["train"]["n_years"] :]

    def test_the_check_loads_book_years_with_a_missing_index_row(
        self, home, monkeypatch
    ):
        """A photo without an index row leaves the check of its year."""
        root, _, years = home
        loaded = []

        def check(found, config, feed_params, where):
            loaded.extend(found.values())
            return {"decision": {"pass": False}}

        monkeypatch.setattr(run, "taste_check", check)
        monkeypatch.setattr(run, "report", lambda name, result: "report")
        manifest = data.read_manifest(root / "export" / "manifest.tsv")
        target = index.load_year(root, data.year_rows(manifest, years[0]), MODEL)
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute("DELETE FROM photo WHERE fileid = ?", (int(target.fileid[0]),))
            con.commit()
        states = _states(years, {years[0]: 1})
        where = pd.DataFrame()
        run.taste(
            root, manifest, "moment", {}, FEED, states, where, years[:3], MODEL,
            TODAY, True,
        )  # fmt: skip
        assert [y.year for y in loaded] == years[:3]
        assert target.fileid[0] in loaded[0].missing

    def test_years_without_results_keep_the_types(self, home):
        """A year without a part leaves the file ids of photos.tsv whole."""
        root, _, years = home
        sizes = {y: len(f.fileid) for y, f in load_years(root).items()}
        big = Scope("big", "year", max(sizes.values()), 5)
        assert _make(root, years, [big]) == 0
        text = (root / "feed" / "photos.tsv").read_text()
        assert text.startswith("\t".join(feed.PHOTO_COLUMNS) + "\n")
        photos = pd.read_csv(root / "feed" / "photos.tsv", sep="\t")
        assert (photos[["fileid", "keeper"]].dtypes == np.int64).all()
        rows = [line.split("\t") for line in text.splitlines()[1:]]
        assert all(r[3].isdigit() and r[5].isdigit() for r in rows)
        delete = photos["view"] == "delete"
        assert delete.any()
        assert (photos.loc[delete, "keeper"] != photos.loc[delete, "fileid"]).all()
        assert (photos.loc[delete, "keeper"] > 0).all()
        assert (photos.loc[~delete, "keeper"] == 0).all()

    def test_a_delete_row_holds_the_etags_of_the_manifest(self, home, library):
        """A row of delete holds the etags of the photo and its keeper; others none."""
        root, _, years = home
        assert _make(root, years) == 0
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        etag = manifest.set_index("fileid")["etag"]
        path = root / "feed" / "photos.tsv"
        photos = pd.read_csv(path, sep="\t", keep_default_na=False)
        delete = photos[photos["view"] == "delete"]
        assert len(delete)
        assert delete["etag"].tolist() == etag.loc[delete["fileid"]].tolist()
        assert delete["keeper_etag"].tolist() == etag.loc[delete["keeper"]].tolist()
        rest = photos.loc[photos["view"] != "delete", ["etag", "keeper_etag"]]
        assert (rest == "").all(axis=None)
        when = manifest.set_index("fileid")["datetaken"].loc[photos["fileid"]]
        assert photos["taken"].tolist() == [str(value)[:19] for value in when]

    def test_no_result_writes_the_header(self, home):
        """A feed without results still has the columns of photos.tsv."""
        root, _, years = home
        none = Scope("none", "year", 10**9, 5)
        assert _make(root, years, [none]) == 0
        text = (root / "feed" / "photos.tsv").read_text()
        assert text == "\t".join(feed.PHOTO_COLUMNS) + "\n"
        assert json.loads((root / "feed" / "results.json").read_text()) == {
            "results": []
        }

    def test_failed_check_keeps_quality(self, home):
        """A failed taste check leaves the quality score."""
        root, _, years = home
        assert _make(root, years, verdict={"decision": {"pass": False}}) == 0
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["score"] for r in summary["results"]} == {"quality"}

    def test_a_result_of_a_period_that_has_not_ended_is_open(self, home):
        """In June, the result of the year is open; the years before are not."""
        root, _, years = home
        last = max(years)
        scopes = [Scope("year", "year", 1, 30)]
        assert _make(root, years, scopes, date(last, 6, 15)) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert [r["year"] for r in results if r["open"]] == [last]
        assert len(results) == len(years)

    def test_a_result_of_a_year_with_missing_index_rows_is_open(self, home):
        """A later run can add the photos that the index lacks; other years stay."""
        root, _, years = home
        scopes = [Scope("year", "year", 1, 30), Scope("more", "year", 1, 60)]
        assert _make(root, years, scopes, missing={years[1]: 1}) == 0
        results = json.loads((root / "feed" / "results.json").read_text())["results"]
        assert len(results) == 2 * len(years)
        assert all(r["open"] is (r["year"] == years[1]) for r in results)

    def test_files_follow_the_golden_lists(self, home):
        """photos.tsv and results.json hold the columns and keys of golden/."""
        root, _, years = home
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
        root, _, years = home
        _make(root, years)
        first = (root / "feed" / "results.json").read_text()
        _make(root, years)
        assert (root / "feed" / "results.json").read_text() == first

    def test_driver_checks_the_index(self, home, library):
        """The driver counts the photos without an index row, then makes the feed."""
        root, params, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        params = {**params, "years": [years[-1]]}
        assert run._feed(manifest, params, REPO, root, MODEL, _scopes(), False) == 0
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)

    def test_a_photo_without_an_index_row_drops_out(self, home, library, capsys):
        """A photo without an index row drops out; its year keeps its results."""
        root, params, years = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        rows = manifest[(manifest["year"] == years[0]) & (manifest["preview"] != "")]
        first = rows["fileid"].tolist()
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute(f"DELETE FROM photo WHERE fileid = {int(first[0])}")
            con.commit()
        assert run._feed(manifest, params, REPO, root, MODEL, _scopes(), False) == 0
        assert f"feed: {years[0]} leaves out 1 photo without an index row" in (
            capsys.readouterr().out
        )
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)
        assert {r["year"] for r in summary["results"] if r["open"]} == {years[0]}
        photos = pd.read_csv(root / "feed" / "photos.tsv", sep="\t")
        assert int(first[0]) not in set(photos["fileid"])
        assert set(first[1:]) & set(photos["fileid"])

    def test_an_unreadable_photo_keeps_no_result_open(self, home, library, capsys):
        """The index has a row for a preview that it cannot read, so none is missing."""
        root, params, _ = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        first = manifest.loc[manifest["preview"] != "", "fileid"].iloc[0]
        with closing(sqlite3.connect(root / index.FILE)) as con:
            con.execute(f"UPDATE photo SET embedding = NULL WHERE fileid = {first}")
            con.commit()
        assert run._feed(manifest, params, REPO, root, MODEL, _scopes(), False) == 0
        assert "without an index row" not in capsys.readouterr().out
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert not any(r["open"] for r in summary["results"])

    def test_the_feed_and_the_check_share_the_trips_of_the_manifest(
        self, trip_library, src, tmp_path, monkeypatch
    ):
        """Both get the trips of the manifest of all years, also without an index."""
        lib, truth = trip_library
        manifest = data.read_manifest(lib / "manifest.tsv")
        found = []
        monkeypatch.setattr(run, "MAX_MISSING", 1.0)
        monkeypatch.setattr(run, "report", lambda name, result: "report")
        monkeypatch.setattr(
            run, "taste_check", lambda y, c, f, where: found.append(where) or {}
        )
        build = run.structure
        monkeypatch.setattr(
            run, "structure", lambda *args: found.append(args[3]) or build(*args)
        )
        params = {"window": {}, "variant": "moment"}
        scopes = [Scope("trips", "trip", 1, 25)]
        assert run._feed(manifest, params, src, tmp_path, MODEL, scopes, True) == 0
        assert len(found) == 1 + len(truth["years"])
        assert all(where is found[0] for where in found)
        starts = {t["start"] for t in truth["trips"]}
        assert set(found[0]["trip"]) - {""} == starts

    def test_index_in_another_directory(self, home, library, tmp_path, monkeypatch):
        """PHOTOSIEVE_INDEX_DIR moves the index out of the state directory."""
        root, params, years = home
        shared = tmp_path / "shared"
        shared.mkdir()
        (root / index.FILE).rename(shared / index.FILE)
        monkeypatch.setenv("PHOTOSIEVE_INDEX_DIR", str(shared))
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        assert run._feed(manifest, params, REPO, root, MODEL, _scopes(), False) == 0
        assert not (root / index.FILE).exists()
        summary = json.loads((root / "feed" / "results.json").read_text())
        assert {r["year"] for r in summary["results"]} == set(years)

    def test_driver_rejects_a_bad_variant(self, home, library, capsys):
        """A variant name outside the name rule stops the target."""
        root, params, _ = home
        manifest = data.read_manifest(library[0] / "manifest.tsv")
        params = {**params, "variant": "../x"}
        assert run._feed(manifest, params, REPO, root, MODEL, _scopes(), False) == 2
        assert "bad variant name" in capsys.readouterr().err
