"""Tests of photosieve.trips."""

import numpy as np
import pandas as pd
import pytest
import simulations

from photosieve import data, trips

HOME = (50.0, 10.0)
AWAY = (41.15, -8.6)


def _meta(days: list[tuple[str, tuple[float, float] | None, int]]) -> pd.DataFrame:
    rows = []
    for date, pos, n in days:
        for i in range(n):
            lat, lon = pos if pos is not None else (np.nan, np.nan)
            rows.append(
                {
                    "fileid": len(rows) + 1,
                    "datetaken": pd.Timestamp(date) + pd.Timedelta(hours=10, minutes=i),
                    "lat": lat,
                    "lon": lon,
                    "place": "Porto" if pos == AWAY else "",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """Generate a year with 5 planted trips; 10 % of home photos lack GPS."""
    path = tmp_path_factory.mktemp("trips")
    truth = simulations.warm_taste(
        path, seed=5, years=(2023,), moments_per_year=80, trips_per_year=5
    )
    return data.read_manifest(path / "manifest.tsv"), truth


class TestDistance:
    """Haversine distances."""

    def test_known_distance(self):
        """One degree of latitude is about 111.2 km."""
        assert trips.distance_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.01)

    def test_same_point(self):
        """A point is 0 km from itself."""
        assert trips.distance_km(*HOME, *HOME) == 0

    def test_the_180th_meridian_is_no_gap(self):
        """Two positions on both sides of the meridian are close."""
        assert trips.distance_km(-16.0, 179.95, -16.0, -179.95) < 11


class TestConfig:
    """The trip rule from a variant config and params.yaml."""

    def test_params_override_the_variant(self):
        """Keys of params.yaml win; the others keep the variant's values."""
        config = {"select": {}, "trips": {"away_km": 50, "min_days": 2}}
        merged = trips.with_overrides(config, {"trips": {"home_months": 4}})
        rule = trips.TripRule.from_config(merged)
        assert rule == trips.TripRule(away_km=50, min_days=2, home_months=4)
        assert config["trips"] == {"away_km": 50, "min_days": 2}

    def test_no_block_keeps_the_defaults(self):
        """Without trips blocks the rule has its defaults."""
        merged = trips.with_overrides({"select": {}}, {"years": [2024]})
        assert trips.TripRule.from_config(merged) == trips.TripRule()


class TestHome:
    """The home estimate."""

    def test_most_days_wins_over_most_photos(self):
        """A cell on 3 days beats a cell with more photos on 2 days."""
        meta = _meta(
            [
                ("2024-01-01", HOME, 1),
                ("2024-01-05", HOME, 1),
                ("2024-01-09", HOME, 1),
                ("2024-06-01", AWAY, 20),
                ("2024-06-02", AWAY, 20),
            ]
        )
        ((lat, lon),) = trips.homes(meta, trips.TripRule())
        assert trips.distance_km(lat, lon, *HOME) < 1

    def test_months_beat_a_long_holiday(self):
        """Home photos in 3 months beat 14 holiday days in one month."""
        home_days = [(f"2024-{m:02d}-0{d}", HOME, 1) for m in (1, 5, 9) for d in (1, 2)]
        holiday = [(f"2024-07-{d:02d}", AWAY, 3) for d in range(1, 15)]
        ((lat, lon),) = trips.homes(_meta(home_days + holiday), trips.TripRule())
        assert trips.distance_km(lat, lon, *HOME) < 1

    def test_tie_goes_to_more_photos(self):
        """Same months and days: the cell with more photos is home."""
        meta = _meta([("2024-01-01", HOME, 2), ("2024-01-02", AWAY, 3)])
        ((lat, lon),) = trips.homes(meta, trips.TripRule())
        assert trips.distance_km(lat, lon, *AWAY) < 1

    def test_no_gps(self):
        """Without positions there is no home."""
        assert trips.homes(_meta([("2024-01-01", None, 3)]), trips.TripRule()) == ()

    def test_a_second_home_needs_enough_months(self):
        """A cell far away is a home with photos in 6 of the 12 months, not in 5."""
        for months, n in ((5, 1), (6, 2)):
            days = _monthly(2024, HOME) + _monthly(2024, AWAY, range(1, months + 1), 20)
            found = trips.homes(_meta(days), trips.TripRule())
            assert len(found) == n
            assert trips.distance_km(*found[0], *HOME) < 1

    def test_a_cell_next_to_a_home_is_no_second_home(self):
        """Photos in 12 months 20 km away belong to the home."""
        near = (HOME[0] + 0.18, HOME[1])
        days = _monthly(2024, HOME) + _monthly(2024, near, day=20)
        assert len(trips.homes(_meta(days), trips.TripRule())) == 1

    def test_planted_home(self, planted):
        """The generator's home is found within a few km."""
        meta, truth = planted
        ((lat, lon),) = trips.homes(meta, trips.TripRule())
        assert trips.distance_km(lat, lon, *truth["home"]) < 3


def _manifest(days, own=True):
    meta = _meta(days)
    return meta.assign(year=meta["datetaken"].dt.year, own=own)


def _monthly(year, pos, months=range(1, 13), day=15):
    return [(f"{year}-{m:02d}-{day}", pos, 1) for m in months]


class TestYearRule:
    """The home of a year: 12 months up to its last own GPS photo."""

    RULE = trips.TripRule(max_gap_days=3)
    HOLIDAY = tuple((f"2024-01-0{d}", AWAY, 5) for d in range(1, 7))

    def _home(self, manifest, year=2024):
        rule = trips.year_rule(manifest, year, self.RULE)
        assert rule.max_gap_days == 3
        if not rule.homes:
            return None
        return min((HOME, AWAY), key=lambda p: trips.distance_km(*rule.homes[0], *p))

    def test_a_holiday_in_january_is_no_home(self):
        """The photos of the year before outweigh a year that starts away."""
        manifest = _manifest([*_monthly(2023, HOME), *self.HOLIDAY])
        assert self._home(manifest[manifest["year"] == 2024]) == AWAY
        assert self._home(manifest) == HOME
        rule = trips.year_rule(manifest, 2024, self.RULE)
        found = trips.detect(manifest[manifest["year"] == 2024], rule)
        assert found["start"].tolist() == ["2024-01-01"]

    def test_older_photos_do_not_count(self):
        """12 months before the last photo the old home is over."""
        old = _monthly(2022, AWAY) + _monthly(2023, AWAY, range(1, 7), 14)
        new = _monthly(2023, HOME, range(7, 13)) + _monthly(2024, HOME, range(1, 7), 14)
        assert self._home(_manifest(old + new)) == HOME
        assert self._home(_manifest(old + new), 2023) == AWAY

    @pytest.mark.parametrize(
        ("day", "found"), [("2023-06-15", AWAY), ("2023-06-16", HOME)]
    )
    def test_the_time_is_exactly_12_months(self, day, found):
        """A photo exactly 12 months before the last one does not count."""
        days = [(day, HOME, 1), ("2024-06-01", HOME, 1), ("2024-06-15", AWAY, 1)]
        assert self._home(_manifest(days)) == found

    def test_later_years_do_not_count(self):
        """The home of a year does not follow a later move."""
        manifest = _manifest(_monthly(2024, HOME, (10, 11)) + _monthly(2025, AWAY))
        assert self._home(manifest) == HOME
        assert self._home(manifest, 2025) == AWAY

    def test_shared_photos_do_not_count(self):
        """A shared photo gives no home and does not move the 12 months."""
        own = _manifest(_monthly(2023, HOME, range(1, 7)) + _monthly(2024, HOME, [1]))
        shared = _manifest(_monthly(2024, AWAY), own=False)
        assert self._home(pd.concat([own, shared])) == HOME
        assert self._home(shared) is None

    def test_a_year_without_positions_has_no_home(self):
        """The photos of other years give no home when the year has no position."""
        manifest = _manifest([*_monthly(2023, HOME), ("2024-02-01", None, 3)])
        assert self._home(manifest) is None


class TestDetect:
    """Trip detection."""

    def test_recovers_planted_trips(self, planted):
        """Start and end of every planted trip, nothing else."""
        meta, truth = planted
        rule = trips.year_rule(meta, 2023, trips.TripRule())
        found = trips.detect(meta, rule)
        days = pd.to_datetime(found["end"]) - pd.to_datetime(found["start"])
        got = list(zip(found["start"], days.dt.days + 1, strict=True))
        assert got == [(t["start"], t["days"]) for t in truth["trips"]]

    def test_gap_without_gps_joins(self):
        """A day without GPS photos between away days stays in the trip."""
        meta = _meta(
            [
                ("2024-01-01", HOME, 5),
                ("2024-03-01", AWAY, 4),
                ("2024-03-02", None, 3),
                ("2024-03-03", AWAY, 4),
                ("2024-03-10", HOME, 5),
            ]
        )
        found = trips.detect(meta, trips.TripRule(homes=(HOME,)))
        assert found.to_dict("records") == [
            {"start": "2024-03-01", "end": "2024-03-03"}
        ]

    def test_long_gap_splits(self):
        """More than max_gap_days without photos ends the trip."""
        meta = _meta(
            [
                ("2024-03-01", AWAY, 2),
                ("2024-03-02", AWAY, 2),
                ("2024-03-05", AWAY, 2),
                ("2024-03-06", AWAY, 2),
            ]
        )
        found = trips.detect(meta, trips.TripRule(homes=(HOME,)))
        assert found["start"].tolist() == ["2024-03-01", "2024-03-05"]

    def test_home_day_splits(self):
        """A home day between away days ends the trip."""
        meta = _meta(
            [
                ("2024-03-01", AWAY, 2),
                ("2024-03-02", AWAY, 2),
                ("2024-03-03", HOME, 2),
                ("2024-03-04", AWAY, 2),
                ("2024-03-05", AWAY, 2),
            ]
        )
        found = trips.detect(meta, trips.TripRule(homes=(HOME,)))
        assert found["end"].tolist() == ["2024-03-02", "2024-03-05"]

    def test_day_uses_the_median_distance(self):
        """One far photo on a home day does not make the day away."""
        meta = _meta(
            [
                ("2024-03-01", AWAY, 2),
                ("2024-03-02", HOME, 3),
                ("2024-03-02", AWAY, 1),
                ("2024-03-03", AWAY, 2),
            ]
        )
        assert trips.detect(meta, trips.TripRule(homes=(HOME,))).empty

    def test_single_day_is_no_trip(self):
        """An outing of one day is shorter than min_days."""
        meta = _meta([("2024-01-01", HOME, 3), ("2024-03-01", AWAY, 9)])
        assert trips.detect(meta, trips.TripRule(homes=(HOME,))).empty

    def test_no_gps_no_trips(self):
        """Without positions there are no trips."""
        meta = _meta([("2024-03-01", None, 4)])
        assert trips.detect(meta, trips.TripRule(homes=(HOME,))).empty

    def test_no_home_no_trips(self):
        """Without a home there are no trips, also with positions."""
        meta = _meta([("2024-01-01", HOME, 3), ("2024-03-01", AWAY, 2),
                      ("2024-03-02", AWAY, 2)])  # fmt: skip
        assert len(trips.detect(meta, trips.TripRule(homes=(HOME,)))) == 1
        assert trips.detect(meta, trips.TripRule()).empty


class TestEvents:
    """Event labels."""

    def test_trips_first_then_days(self):
        """Trip rows share a label; days outside trips get one label each."""
        meta = _meta(
            [
                ("2024-01-01", HOME, 2),
                ("2024-03-01", AWAY, 2),
                ("2024-03-02", AWAY, 2),
                ("2024-05-01", None, 1),
            ]
        )
        found = trips.detect(meta, trips.TripRule(homes=(HOME,)))
        np.testing.assert_array_equal(trips.events(meta, found), [1, 1, 0, 0, 0, 0, 2])


class TestSecondHome:
    """Days at a second home are no trip."""

    RULE = trips.TripRule(homes=(HOME, AWAY))
    FAR = (13.75, 100.5)

    def test_a_trip_ends_at_the_second_home(self):
        """The days at the second home after a trip do not extend it."""
        meta = _meta(
            [
                ("2024-05-24", HOME, 2),
                ("2024-05-25", self.FAR, 2),
                ("2024-05-26", self.FAR, 2),
                ("2024-05-27", AWAY, 2),
                ("2024-05-28", AWAY, 2),
            ]
        )
        found = trips.detect(meta, self.RULE)
        assert found.to_numpy().tolist() == [["2024-05-25", "2024-05-26"]]
        one = trips.detect(meta, trips.TripRule(homes=(HOME,)))
        assert one.to_numpy().tolist() == [["2024-05-25", "2024-05-28"]]

    def _homes(self, days, own=True, homes=(HOME, AWAY)):
        meta = _meta(days).assign(own=own)
        trip = trips.trip_of(meta, trips.detect(meta, self.RULE))
        return trips.home_of(meta, trip, homes).tolist()

    def test_each_day_outside_trips_has_one_home(self):
        """Trip days have none; a day without GPS takes the home of the day before."""
        days = [
            ("2024-05-01", None, 1),
            ("2024-05-02", AWAY, 1),
            ("2024-05-03", None, 1),
            ("2024-05-04", self.FAR, 1),
            ("2024-05-05", self.FAR, 1),
            ("2024-05-06", None, 1),
            ("2024-05-07", HOME, 1),
        ]
        assert self._homes(days) == [1, 1, 1, -1, -1, 1, 0]

    def test_an_outing_and_a_split_day_belong_to_the_nearest_home(self):
        """A single far day is no trip; most photos decide on a travel day."""
        outing = (AWAY[0] + 2, AWAY[1])
        days = [("2024-05-01", outing, 1), ("2024-05-03", HOME, 3)]
        assert self._homes([*days, ("2024-05-03", AWAY, 2)]) == [1, 0, 0, 0, 0, 0]

    def test_without_own_positions_there_is_no_home(self):
        """Shared photos and a year without homes give no home."""
        days = [("2024-05-01", HOME, 1)]
        assert self._homes(days, own=False) == [-1]
        assert self._homes(days, homes=()) == [-1]

    def test_only_trips_with_positions_give_no_home(self):
        """The photos of a trip do not name the home of the other days."""
        days = [
            ("2024-05-01", self.FAR, 1),
            ("2024-05-02", self.FAR, 1),
            ("2024-05-09", None, 1),
        ]
        assert self._homes(days) == [-1, -1, -1]
