"""Tests of photosieve.collection: the entries of params.yaml and the picks."""

from dataclasses import replace

import numpy as np
import pytest
import yaml
from conftest import REPO, variant

from photosieve import models, trips
from photosieve.collection import Collection, find, pick

YEAR = {"name": "year", "filter": "year", "size": 30, "spread": "variant"}
TRIPS = {"name": "trips", "filter": "trips", "size": 12, "spread": "days"}


def _params(*entries):
    return {"collections": list(entries)}


class TestFind:
    """The collections block is checked before any work."""

    def test_template_holds_the_year_and_the_trips(self):
        """The params.yaml template holds the year and the trips."""
        params = yaml.safe_load((REPO / "params.yaml").read_text())
        assert find(params, "year") == Collection("year", "year", 500, "variant")
        assert find(params, "trips") == Collection("trips", "trips", 40, "days")

    def test_entries_parse(self):
        """Both filters parse into their fields."""
        params = _params(YEAR, TRIPS)
        assert find(params, "year") == Collection("year", "year", 30, "variant")
        assert find(params, "trips") == Collection("trips", "trips", 12, "days")

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"filter": {"year": 2024}}, "filter of collection year must be year or"),
            ({"filter": "trip"}, "filter of collection year must be year or trips"),
            ({"filter": None}, "filter of collection year must be year or trips"),
            ({"size": 0}, r"size of collection year must be in 1\.\.500"),
            ({"size": 501}, r"size of collection year must be in 1\.\.500"),
            ({"size": -1}, r"size of collection year must be in 1\.\.500"),
            ({"size": 1.5}, r"size of collection year must be in 1\.\.500"),
            ({"size": True}, r"size of collection year must be in 1\.\.500"),
            ({"spread": "even"}, "spread of collection year must be variant or days"),
            ({"name": "Year"}, "bad collection name 'Year'"),
            ({"name": "../x"}, r"bad collection name '\.\./x'"),
        ],
    )
    def test_bad_entry_fails(self, change, message):
        """Each field is checked: name, filter, size and spread."""
        with pytest.raises(ValueError, match=message):
            find(_params({**YEAR, **change}), YEAR.get("name"))

    @pytest.mark.parametrize(
        ("entry", "has"),
        [({**YEAR, "extra": 1}, "extra, filter, name, size, spread"),
         ({**YEAR, "output": "2024"}, "filter, name, output, size, spread"),
         ({"name": "year"}, "name")],
    )  # fmt: skip
    def test_entry_needs_exactly_the_fields(self, entry, has):
        """An entry with a missing or an unknown key fails and names its keys."""
        message = (
            "collection 'year' needs exactly the keys name, filter, size, spread; "
            f"it has {has}"
        )
        with pytest.raises(ValueError, match=f"^{message}$"):
            find(_params(entry), "year")

    def test_entry_that_is_no_mapping_fails(self):
        """An entry that is no mapping fails and has no keys."""
        with pytest.raises(ValueError, match=r"collection None needs .*; it has none$"):
            find(_params("year"), "year")

    @pytest.mark.parametrize("block", [None, [], {"year": YEAR}])
    def test_block_must_be_a_list(self, block):
        """No list of entries fails."""
        with pytest.raises(ValueError, match="collections must be a list"):
            find({"collections": block}, "year")

    def test_names_are_unique(self):
        """Two entries may not share a name."""
        with pytest.raises(ValueError, match="two collections have the name 'year'"):
            find(_params(YEAR, {**TRIPS, "name": "year"}), "year")

    def test_unknown_name_lists_the_known_ones(self):
        """A name that no entry has fails with the names of the entries."""
        with pytest.raises(ValueError, match="the collections are year, trips"):
            find(_params(YEAR, TRIPS), "x")


@pytest.fixture(scope="module")
def setting(trip_years, trip_library):
    """Return the years with trips, the book years, the year and its trips."""
    truth = trip_library[1]
    books, year = truth["years"][:-1], truth["years"][-1]
    config = variant("moment")
    target = trip_years[year]
    found = trips.detect(target.meta, trips.TripRule.from_config(config))
    assert len(found) > 1
    return trip_years, books, year, config, found


def _trip(years, year, found):
    return trips.trip_of(years[year].meta, found)


class TestPick:
    """A collection ranks the whole year and picks in each part of its filter."""

    def test_year_keeps_its_favorites(self, setting):
        """The year picks at most its size and keeps every favorite of the year."""
        years, books, year, config, _ = setting
        target = years[year]
        ids, summary, table = pick(
            years, year, Collection("y", "year", 30, "variant"), books, config
        )
        favorite = set(target.fileid[target.favorite])
        assert 0 < len(ids) <= 30
        assert favorite <= set(ids)
        assert summary["kept_favorites"] == summary["favorites"] == len(favorite)
        assert len(table) == len(target.fileid) + len(target.missing)
        assert set(table.loc[table["slot"] != "empty", "fileid"]) == set(ids)

    def test_trips_pick_in_each_trip(self, setting):
        """Each trip gets at most the size; every pick lies in a trip."""
        years, books, year, config, found = setting
        trip = _trip(years, year, found)
        ids, summary, table = pick(
            years, year, Collection("t", "trips", 4, "days"), books, config
        )
        of = dict(zip(years[year].fileid, trip, strict=True))
        counts = np.bincount([of[i] for i in ids], minlength=len(found))
        assert all(0 < n <= 4 for n in counts)
        assert [t["suggested"] for t in summary["trips"]] == counts.tolist()
        assert summary["outside_trips"]["suggested"] == 0
        assert summary["ranked"] == len(table) == int((trip >= 0).sum())
        assert (table["trip"] >= 0).all()
        assert set(table.loc[table["slot"] != "empty", "fileid"]) == set(ids)

    def test_each_day_gets_its_share(self, setting):
        """With one place per day and no favorites, every day of a trip gets one."""
        years, books, year, config, found = setting
        target = years[year]
        blank = {**years, year: replace(target, favorite=target.favorite & False)}
        day, trip = trips.day_of(target.meta), _trip(years, year, found)
        shot = sorted(set(day[trip == 0]))
        collection = Collection("t", "trips", len(shot), "days")
        ids, _, _ = pick(blank, year, collection, books, config)
        assert sorted(day[np.isin(target.fileid, ids) & (trip == 0)]) == shot

    def test_favorites_of_each_trip_stay(self, setting):
        """Favorites inside the trips are kept and count toward each size."""
        years, books, year, config, found = setting
        target = years[year]
        inside = target.fileid[target.favorite & (_trip(years, year, found) >= 0)]
        ids, summary, table = pick(
            years, year, Collection("t", "trips", 12, "days"), books, config
        )
        assert summary["kept_favorites"] == summary["favorites"] == len(inside)
        assert set(inside) <= set(ids)
        assert (table[table["fileid"].isin(inside)]["slot"] == "kept").all()

    @pytest.mark.parametrize("filter_", ["year", "trips"])
    def test_more_favorites_than_size_pick_among_them(self, setting, filter_):
        """A filter with more favorites than its size picks favorites only."""
        years, books, year, config, found = setting
        target = years[year]
        order = np.argsort(models.rank(years, year, books, config).score)
        if filter_ == "trips":
            order = order[(_trip(years, year, found) >= 0)[order]]
        low = order[:40]
        favorite = np.isin(np.arange(len(target.fileid)), low)
        liked = {**years, year: replace(target, favorite=favorite)}
        ids, summary, table = pick(
            liked, year, Collection("c", filter_, 2, "variant"), books, config
        )
        assert set(ids) <= set(target.fileid[favorite])
        parts = 1 if filter_ == "year" else len(summary["trips"])
        assert 0 < len(ids) <= 2 * parts < len(low)
        assert summary["kept_favorites"] == summary["selected"] == len(ids)
        assert summary["favorites"] == len(low)
        picked = table[table["slot"] != "empty"]
        assert (picked["slot"] == "kept").all()

    @pytest.mark.parametrize(
        ("filter_", "spread"), [("year", "days"), ("trips", "variant")]
    )
    def test_other_combinations_pick(self, setting, filter_, spread):
        """The year with the days spread and the trips with the variant work too."""
        years, books, year, config, _ = setting
        ids, summary, _ = pick(
            years, year, Collection("c", filter_, 8, spread), books, config
        )
        assert len(ids) == summary["selected"] > 0

    def test_year_without_trips_picks_nothing(self, setting):
        """The trips of a year without trips give no picks and no error."""
        years, books, year, config, _ = setting
        far = {**config, "trips": {"away_km": 1e7}}
        ids, summary, table = pick(
            years, year, Collection("t", "trips", 5, "days"), books, far
        )
        assert len(ids) == summary["selected"] == summary["ranked"] == len(table) == 0
        assert summary["trips"] == []

    def test_both_filters_write_the_same_summary_keys(self, setting):
        """The summary of each filter has the same keys."""
        years, books, year, config, _ = setting
        keys = [
            set(pick(years, year, Collection("c", f, 8, "days"), books, config)[1])
            for f in ("year", "trips")
        ]
        assert keys[0] == keys[1]
        assert {"collection", "filter", "year", "favorites", "kept_favorites"} <= keys[
            0
        ]
