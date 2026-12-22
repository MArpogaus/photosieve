"""Tests of photosieve.trips and the event selection."""

import numpy as np
import pandas as pd
import pytest

from photosieve import data, simulations, trips
from photosieve.models import Ranker, choose, select, select_events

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


class TestConfig:
    """The trip rule from a variant config and params.yaml."""

    def test_params_override_the_variant(self):
        """Keys of params.yaml win; the others keep the variant's values."""
        config = {"select": {}, "trips": {"away_km": 50, "min_days": 2}}
        merged = trips.with_overrides(config, {"trips": {"home": [47.1, 8.2]}})
        rule = trips.TripRule.from_config(merged)
        assert rule == trips.TripRule(away_km=50, min_days=2, home=(47.1, 8.2))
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
        lat, lon = trips.home(meta, 0.1)
        assert trips.distance_km(lat, lon, *HOME) < 1

    def test_months_beat_a_long_holiday(self):
        """Home photos in 3 months beat 14 holiday days in one month."""
        home_days = [(f"2024-{m:02d}-0{d}", HOME, 1) for m in (1, 5, 9) for d in (1, 2)]
        holiday = [(f"2024-07-{d:02d}", AWAY, 3) for d in range(1, 15)]
        lat, lon = trips.home(_meta(home_days + holiday), 0.1)
        assert trips.distance_km(lat, lon, *HOME) < 1

    def test_tie_goes_to_more_photos(self):
        """Same months and days: the cell with more photos is home."""
        meta = _meta([("2024-01-01", HOME, 2), ("2024-01-02", AWAY, 3)])
        lat, lon = trips.home(meta, 0.1)
        assert trips.distance_km(lat, lon, *AWAY) < 1

    def test_no_gps(self):
        """Without positions there is no home."""
        assert trips.home(_meta([("2024-01-01", None, 3)]), 0.1) is None

    def test_planted_home(self, planted):
        """The generator's home is found within a few km."""
        meta, truth = planted
        lat, lon = trips.home(meta, 0.1)
        assert trips.distance_km(lat, lon, *truth["home"]) < 3


class TestDetect:
    """Trip detection."""

    def test_recovers_planted_trips(self, planted):
        """Start, days and place of every planted trip, nothing else."""
        meta, truth = planted
        found = trips.detect(meta, trips.TripRule())
        got = list(zip(found["start"], found["days"], found["place"], strict=True))
        want = [(t["start"], t["days"], t["place"]) for t in truth["trips"]]
        assert got == want
        assert (found["km"] >= 190).all()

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
        found = trips.detect(meta, trips.TripRule(home=HOME))
        assert found[["start", "end", "days", "photos"]].values.tolist() == [
            ["2024-03-01", "2024-03-03", 3, 11]
        ]
        assert found.loc[0, "place"] == "Porto"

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
        found = trips.detect(meta, trips.TripRule(home=HOME))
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
        found = trips.detect(meta, trips.TripRule(home=HOME))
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
        assert trips.detect(meta, trips.TripRule(home=HOME)).empty

    def test_km_is_the_median_distance(self):
        """The trip distance ignores one far photo and the 180th meridian."""
        east, west = (-16.0, 179.95), (-16.0, -179.95)
        meta = _meta([("2024-03-01", east, 2), ("2024-03-02", west, 2)])
        found = trips.detect(meta, trips.TripRule(home=(-17.7, 178.0), away_km=10))
        assert 180 < found.loc[0, "km"] < 300

    def test_place_tie_goes_to_the_first_name(self):
        """Two places with the same count: the first in sort order wins."""
        meta = _meta([("2024-03-01", AWAY, 2), ("2024-03-02", AWAY, 2)])
        meta.loc[2:, "place"] = "Braga"
        assert trips.detect(meta, trips.TripRule(home=HOME)).loc[0, "place"] == "Braga"

    def test_single_day_is_no_trip(self):
        """An outing of one day is shorter than min_days."""
        meta = _meta([("2024-01-01", HOME, 3), ("2024-03-01", AWAY, 9)])
        assert trips.detect(meta, trips.TripRule(home=HOME)).empty

    def test_no_gps_no_trips(self):
        """Without positions there are no trips."""
        assert trips.detect(_meta([("2024-03-01", None, 4)]), trips.TripRule()).empty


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
        found = trips.detect(meta, trips.TripRule(home=HOME))
        np.testing.assert_array_equal(trips.events(meta, found), [1, 1, 0, 0, 0, 0, 2])


class TestQuotas:
    """Exponent fit and quotas."""

    @pytest.mark.parametrize("b", [0.3, 0.7, 1.0])
    def test_fit_recovers_planted_exponent(self, b):
        """Favorites drawn with share n^b give back b within one step."""
        rng = np.random.default_rng(0)
        sizes, favorites = [], []
        for _ in range(4):
            n = rng.integers(1, 400, size=150)
            p = n**b / (n**b).sum()
            sizes.append(n)
            favorites.append(rng.multinomial(400, p))
        assert trips.fit_exponent(sizes, favorites) == pytest.approx(b, abs=0.051)

    def test_flat_likelihood_gives_the_smallest_exponent(self):
        """Without favorites every exponent fits alike; the smallest wins."""
        assert trips.fit_exponent([np.array([1, 5, 20])], [np.zeros(3)]) == 0.0

    def test_quotas_round_the_share_up(self):
        """Uncapped quotas are the shares rounded up; they cover every slot."""
        sizes = np.array([1, 3, 10, 50, 200])
        got = trips.quotas(sizes, 37, 0.6, np.full(5, 100))
        share = 37 * sizes**0.6 / (sizes**0.6).sum()
        np.testing.assert_array_equal(got, np.ceil(share))
        assert got.sum() >= 37

    def test_exponent_zero_is_uniform(self):
        """With b = 0 every event gets the same share."""
        got = trips.quotas(np.array([1, 10, 100, 1000]), 8, 0.0, np.full(4, 9))
        np.testing.assert_array_equal(got, [2, 2, 2, 2])

    def test_cap(self):
        """No event gets more than its cap."""
        got = trips.quotas(np.array([1000, 1]), 10, 1.0, np.array([3, 5]))
        np.testing.assert_array_equal(got, [3, 1])


class TestSelectEvents:
    """Selection with per-event quotas."""

    def test_quota_spreads_picks(self):
        """A big event with high scores does not take every slot."""
        fileid = np.arange(10)
        score = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
        moment = np.arange(10)
        event = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])
        got = select_events(fileid, score, moment, event, 4, 0.0)
        np.testing.assert_array_equal(got, [0, 1, 6, 7])

    def test_fills_slots_left_by_caps(self):
        """Slots an event cannot use go to the best other moments."""
        fileid = np.arange(6)
        score = np.array([6, 5, 4, 3, 2, 1], dtype=float)
        moment = np.array([0, 1, 2, 3, 4, 4])
        event = np.array([0, 0, 0, 0, 1, 1])
        got = select_events(fileid, score, moment, event, 4, 0.0)
        np.testing.assert_array_equal(got, [0, 1, 2, 4])

    def test_kept_use_their_quota_and_moment(self):
        """A kept favorite fills its event's quota and blocks its moment."""
        fileid = np.arange(6)
        score = np.array([6, 5, 4, 3, 2, 1], dtype=float)
        moment = np.array([0, 1, 2, 3, 3, 4])
        event = np.array([0, 0, 0, 1, 1, 1])
        got = select_events(fileid, score, moment, event, 4, 0.0, keep=[4])
        np.testing.assert_array_equal(got, [4, 0, 1, 5])
        assert len(set(moment[got])) == len(got)

    def test_kept_shrink_the_room_of_their_event(self):
        """A kept photo of a big-score event leaves that event less room."""
        fileid = np.arange(8)
        score = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
        moment = np.arange(8)
        event = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        got = select_events(fileid, score, moment, event, 4, 0.0, keep=[0])
        np.testing.assert_array_equal(got, [0, 1, 4, 5])


class TestWiring:
    """The variant switch."""

    def _year(self):
        days = [("2024-01-01", HOME, 3), ("2024-01-02", HOME, 3)]
        days += [(f"2024-06-{d:02d}", AWAY, 4) for d in range(1, 6)]
        meta = _meta(days)
        score = np.where(meta["lat"] == AWAY[0], 10.0, 1.0) + meta["fileid"] / 1000
        moment = np.arange(len(meta))
        return meta, score.to_numpy(), moment

    def test_exponent_switches_to_event_limits(self):
        """With b = 0 each of 3 events may take 2 of 6; without b the trip takes 6."""
        meta, score, moment = self._year()
        config = {"select": {"per_moment": True}, "trips": {"home": list(HOME)}}
        plain = Ranker(rule=None, pipeline=None, years=[])
        limited = Ranker(rule=None, pipeline=None, years=[], exponent=0.0)
        ids = meta["fileid"].to_numpy()
        on_trip = set(ids[meta["lat"] == AWAY[0]])
        event = trips.events(
            meta, trips.detect(meta, trips.TripRule.from_config(config))
        )
        got_plain = choose(plain, meta, score, moment, event, 6, config)
        got_limited = choose(limited, meta, score, moment, event, 6, config)
        np.testing.assert_array_equal(got_plain, select(ids, score, moment, 6, True))
        assert set(got_plain) <= on_trip
        assert len(set(got_limited) & on_trip) == 2
        assert len(got_limited) == 6
