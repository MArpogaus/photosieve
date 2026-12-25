"""Tests of photosieve.trips."""

import numpy as np
import pandas as pd
import pytest

from photosieve import data, trips

HOME = (50.0, 10.0)
KM = 1 / 111.195
NAMES = {}


def _town(name, km, country="Homeland"):
    """Return a position ``km`` north of the home and remember its name."""
    pos = (HOME[0] + km * KM, HOME[1])
    NAMES[pos] = (name, country)
    return pos


HOMETOWN = _town("Hometown", 0)
WORK = _town("Work", 25)
ZOO = _town("Zoo", 100)
NEAR_A, NEAR_B = _town("Hill", 30), _town("Lake", -30)
SUBURB, OUTSKIRTS = _town("Suburb", 8), _town("Outskirts", -13)
PARTNER = _town("Partner", 200)
CITY = _town("City", 1500, "Farland")
ROUTE = [_town(f"Stop {i}", 1000 + 40 * i, "Farland") for i in range(80)]


def _span(first, days, pos, *, n=5, step=1, hour=10, own=True):
    """Take n photos on every step-th day, 5 minutes apart."""
    start = pd.Timestamp(first) + pd.Timedelta(hours=hour)
    place, country = NAMES.get(pos, ("", ""))
    lat, lon = pos or (np.nan, np.nan)
    return [
        {
            "datetaken": start + pd.Timedelta(days=d, minutes=5 * i),
            "lat": lat,
            "lon": lon,
            "place": place,
            "country": country,
            "own": own,
            "preview": "p",
        }
        for d in range(0, days, step)
        for i in range(n)
    ]


def _manifest(*spans):
    df = pd.DataFrame([row for span in spans for row in span])
    return df.assign(fileid=np.arange(1, len(df) + 1))


def _daily(first="2023-01-01", months=24):
    """Take photos at home on 2 days of each month."""
    starts = pd.date_range(first, periods=months, freq="MS")
    return [row for s in starts for row in _span(s, 2, HOMETOWN)]


def _found(*spans, min_photos=1):
    """Return the first day, last day and name of each trip, and its rows."""
    df = _manifest(*spans)
    out = df.join(trips.locate(df, min_photos), on="fileid")
    inside = out[out["trip"] != ""]
    day = inside["datetaken"].dt.strftime("%Y-%m-%d")
    found = [
        (key, day[rows.index].max(), rows["name"].iloc[0])
        for key, rows in inside.groupby("trip")
    ]
    return found, out


class TestDistance:
    """Haversine distances."""

    def test_known_distance(self):
        """One degree of latitude is about 111.2 km."""
        assert trips.distance_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.01)

    def test_the_180th_meridian_is_no_gap(self):
        """Two positions on both sides of the meridian are close."""
        assert trips.distance_km(-16.0, 179.95, -16.0, -179.95) < 11


def _road(first, days, stop=0):
    """Change the town each 2 days, from one stop of the route on."""
    starts = pd.date_range(first, periods=days // 2, freq="2D")
    return [r for i, s in enumerate(starts) for r in _span(s, 2, ROUTE[stop + i])]


WEEKENDS = pd.date_range("2023-02-04", periods=39, freq="7D")
SCENARIOS = {
    "commuter": ([_span("2023-01-05", 700, WORK, step=7)], []),
    "a day at the zoo": ([_span("2023-05-10", 1, ZOO)], []),
    "an outing from 4 to 16 o'clock": (
        [_span("2023-05-10", 1, ZOO, hour=4), _span("2023-05-10", 1, ZOO, hour=16)],
        [],
    ),
    "a party past midnight": ([_span("2023-05-10", 1, WORK, n=50, hour=21)], []),
    "two outings of one weekend": (
        [_span("2023-05-13", 1, NEAR_A), _span("2023-05-14", 1, NEAR_B)],
        [],
    ),
    "a night at home between two outings": (
        [
            _span("2023-05-13", 1, ZOO, hour=18),
            _span("2023-05-13", 1, HOMETOWN, n=1, hour=22),
            _span("2023-05-14", 1, ZOO, hour=9),
        ],
        [],
    ),
    "an outing the day before a far trip": (
        [_span("2023-05-09", 1, NEAR_A, hour=12), _span("2023-05-10", 7, CITY)],
        [("2023-05-10", "2023-05-16", "City")],
    ),
    "a week in one city": (
        [_span("2023-05-10", 7, CITY)],
        [("2023-05-10", "2023-05-16", "City")],
    ),
    "a weekend away": (
        [_span("2023-05-13", 2, ZOO)],
        [("2023-05-13", "2023-05-14", "Zoo")],
    ),
    "two stops on one day": (
        [_span("2023-05-10", 1, ZOO, n=9), _span("2023-05-10", 1, WORK, hour=15)],
        [("2023-05-10", "2023-05-10", "Zoo")],
    ),
    "a road trip over New Year with gaps": (
        [
            _road("2023-10-31", 40),
            _road("2023-12-13", 60, 20),
            _road("2024-02-14", 60, 50),
        ],
        [("2023-10-31", "2024-04-13", "Farland")],
    ),
    "two trips with a week at home in between": (
        [_road("2023-05-10", 10), _road("2023-05-27", 10)],
        [
            ("2023-05-10", "2023-05-19", "Farland"),
            ("2023-05-27", "2023-06-05", "Farland"),
        ],
    ),
    "each weekend with a partner for 3 months": (
        [_span(d, 2, PARTNER) for d in WEEKENDS[9:21]],
        [
            (str(d.date()), str(d.date() + pd.Timedelta(days=1)), "Partner")
            for d in WEEKENDS[9:21]
        ],
    ),
    "each weekend with a partner for 9 months": (
        [_span(d, 2, PARTNER) for d in WEEKENDS],
        [],
    ),
    "8 months in a city abroad": ([_span("2023-03-01", 240, CITY, step=3)], []),
}  # fmt: skip


class TestLocate:
    """Places and trips of planted lives with a home in each month."""

    @pytest.mark.parametrize("case", SCENARIOS)
    def test_scenario(self, case):
        """Each planted life gives its trips, and its other photos a town."""
        spans, truth = SCENARIOS[case]
        found, out = _found(_daily(), *spans)
        assert found == truth
        assert ((out["trip"] == "") == (out["town"] != "")).all()

    def test_photos_without_a_position_join_a_trip_by_time(self):
        """Without a trip at that time they have no place."""
        pathless = [_span("2023-05-12", 1, None), _span("2023-08-01", 1, None)]
        _, out = _found(_daily(), _span("2023-05-10", 7, CITY), *pathless)
        bare = out[out["lat"].isna()]
        assert bare["trip"].tolist() == ["2023-05-10"] * 5 + [""] * 5
        assert (bare["town"] == "").all()

    @pytest.mark.parametrize("own", [True, False])
    def test_a_photo_at_home_during_a_trip_stays_there(self, own):
        """A photo at home neither splits a far trip nor joins it."""
        guest = _span("2023-05-13", 1, HOMETOWN, n=1, own=own)
        found, out = _found(_daily(), _span("2023-05-10", 7, CITY), guest)
        assert found == [("2023-05-10", "2023-05-16", "City")]
        assert out.iloc[-1][["trip", "town"]].tolist() == ["", "Hometown"]

    def test_shared_photos_make_no_trip_and_no_place(self):
        """A shared photo joins a trip at its places and else a known place."""
        spans = [
            _span("2023-05-10", 7, CITY),
            _span("2023-05-12", 1, CITY, n=1, own=False),
            _span("2023-05-12", 1, PARTNER, n=1, own=False),
            _span("2023-08-10", 7, ZOO, own=False),
            _span("2023-08-10", 1, HOMETOWN, n=1, own=False),
        ]
        found, out = _found(_daily(), *spans)
        assert found == [("2023-05-10", "2023-05-16", "City")]
        shared = out[~out["own"]]
        assert shared["trip"].tolist() == ["2023-05-10"] + [""] * 37
        assert shared["town"].tolist() == [""] * 37 + ["Hometown"]

    def test_a_small_trip_goes_to_its_places(self):
        """Only the photos with a preview count for min_photos."""
        spans = _daily(), _span("2023-05-10", 2, CITY)
        assert len(_found(*spans, min_photos=10)[0]) == 1
        assert _found(*spans, min_photos=None)[0] == []
        found, out = _found(*spans, min_photos=11)
        assert found == []
        assert (out.loc[out["place"] == "City", "town"] == "City").all()
        spans[1][0]["preview"] = ""
        assert _found(*spans, min_photos=10)[0] == []

    def test_a_place_reaches_10_km(self):
        """An own photo farther away makes a place, a shared one does not."""
        near = _span("2023-05-10", 1, SUBURB)
        shared = _span("2023-05-10", 1, OUTSKIRTS, own=False)
        _, out = _found(_daily(), near, shared)
        assert out["town"].tolist()[-10:] == ["Hometown"] * 5 + [""] * 5
        _, out = _found(_daily(), _span("2023-05-10", 1, OUTSKIRTS))
        assert out["town"].iloc[-1] == "Outskirts"

    def test_trips_of_one_date_have_their_own_keys(self):
        """The second trip of a date gets the suffix -2."""
        spans = [
            _span("2023-05-10", 1, pos, hour=hour)
            for hour, pos in {
                0: NEAR_B, 2: NEAR_A, 5: HOMETOWN, 9: NEAR_B, 11: NEAR_A,
                14: HOMETOWN, 18: NEAR_B, 20: NEAR_A,
            }.items()
        ]  # fmt: skip
        found, _ = _found(_daily(), *spans)
        assert [key for key, _, _ in found] == [
            "2023-05-10",
            "2023-05-10-2",
            "2023-05-10-3",
        ]

    def test_later_photos_keep_the_keys(self):
        """A trip keeps its key while the library grows."""
        spans = [_road("2023-05-10", 10), _road("2023-09-01", 10)]
        rows = [*_daily(), *spans[0], *spans[1]]
        early = [r for r in rows if r["datetaken"] < pd.Timestamp("2023-09-20")]
        assert _found(early)[0] == _found(rows)[0]

    def test_a_sparse_library_has_one_regular_place(self):
        """Without a place of 6 months, the one with the most months is regular."""
        spans = [_daily(months=3), _span("2023-02-10", 14, CITY)]
        assert _found(*spans)[0] == [("2023-02-10", "2023-02-23", "City")]

    def test_a_trip_in_the_home_country_has_its_main_town(self):
        """The country names a trip only when no regular place lies there."""
        stops = [_span("2023-05-10", 2, ZOO), _span("2023-05-12", 3, PARTNER)]
        assert _found(_daily(), *stops)[0][0][2] == "Partner"

    def test_a_trip_has_the_name_of_each_country_with_a_fair_share(self):
        """The order is that of the visit; a stopover and the home stay out."""
        north = _span("2023-05-11", 6, _town("Port", 1900, "Northland"))
        spans = [
            _span("2023-05-10", 1, _town("Hub", 1200, "Midland")),
            north[:20],
            _span("2023-05-15", 7, CITY),
        ]
        assert _found(_daily(), *spans)[0][0][2] == "Northland, Farland"
        spans[0] = _span("2023-05-08", 3, ZOO)
        assert _found(_daily(), *spans)[0][0][2] == "Northland, Farland"

    def test_a_trip_without_a_town_has_its_country(self):
        """Memories knows no town for a remote position."""
        rows = _span("2023-05-10", 5, CITY)
        found, _ = _found(_daily(), [{**r, "place": ""} for r in rows])
        assert found[0][2] == "Farland"

    def test_a_place_keeps_its_name_in_a_closed_year(self):
        """The photos of a later year name the place of that year only."""
        rows = _daily(months=24)
        for row in rows[-70:]:
            row["place"] = "Suburb"
        _, out = _found(rows)
        assert out.groupby(out["datetaken"].dt.year)["town"].unique().map(
            list
        ).tolist() == [
            ["Hometown"],
            ["Suburb"],
        ]

    @pytest.mark.filterwarnings("error")
    def test_photos_without_any_name(self):
        """Without the places of Memories there is no town."""
        rows = [{**r, "place": "", "country": ""} for r in _daily()]
        _, out = _found(rows)
        assert (out["town"] == "").all()

    def test_without_own_positions_there_is_no_place(self):
        """No own photo has a position: nothing is found."""
        found, out = _found(
            _span("2023-05-10", 3, None), _span("2023-05-10", 3, CITY, own=False)
        )
        assert found == []
        assert (out["town"] == "").all()

    def test_an_empty_manifest(self):
        """A user without photos gets an empty table."""
        empty = _manifest(_span("2023-05-10", 1, HOMETOWN)).iloc[:0]
        assert trips.locate(empty, 1).empty

    def test_recovers_planted_trips(self, trip_library):
        """The synthetic library gives its planted trips."""
        lib, truth = trip_library
        where = trips.locate(data.read_manifest(lib / "manifest.tsv"), 1)
        assert set(where["trip"]) - {""} == {t["start"] for t in truth["trips"]}


class TestEvents:
    """The events of the motives."""

    def test_a_trip_month_or_a_day(self):
        """A trip gives one event per month, other photos one per day."""
        trip = np.array(["a", "a", "a", "", "", "b"])
        day = np.array(["2024-01-30", "2024-01-31", "2024-02-01"] * 2)
        assert trips.events(trip, day).tolist() == [0, 0, 1, 2, 3, 4]
