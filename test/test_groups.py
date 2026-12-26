"""The groups: planted groups, hard cases and the rules of all groups."""

import numpy as np
import pandas as pd
import pytest
from tables import table, vector

from photosieve.config import read_config
from photosieve.groups import GROUPS

CONFIG = read_config(None)["groups"]
HOME, AWAY = (50.0, 10.0), (40.0, 20.0)


def _group(name, rows):
    return GROUPS[name](table(rows), **CONFIG[name])


def _shot(second, degrees, **more):
    taken = pd.Timestamp("2020-01-01 12:00") + pd.Timedelta(seconds=second)
    return {"taken": taken, "embedding": vector(degrees), "motif": 1, **more}


def _labels(series):
    return [None if pd.isna(v) else v for v in series]


def test_scene_ends_at_a_gap_or_another_picture():
    shots = [(0, 0), (30, 5), (61, 5), (62, 50)]
    rows = [_shot(s, a, dhash=0 if a < 45 else -1) for s, a in shots]
    assert _labels(_group("scene", rows)) == [1, 1, 3, 4]


def test_scene_stays_inside_a_motif_and_needs_a_time():
    rows = [_shot(0, 0), _shot(1, 0, motif=2), _shot(2, 0, taken=pd.NaT)]
    assert _labels(_group("scene", rows)) == [1, 2, None]


def test_scene_goes_on_behind_a_shot_of_another_phone():
    rows = [_shot(0, 0), _shot(1, 80, motif=2, dhash=-1), _shot(2, 0)]
    assert _labels(_group("scene", rows)) == [1, 2, 1]


def test_motif_joins_look_alikes_of_a_day_and_near_copies_of_other_days():
    day = 86400
    rows = [_shot(0, 0), _shot(3600, 20), _shot(day, 21), _shot(2 * day, 80)]
    assert _labels(_group("motif", rows)) == [1, 1, 1, 4]


def test_motif_takes_undated_photos():
    rows = [
        _shot(0, 0),
        {"embedding": vector(10)},
        {"embedding": vector(60)},
        {"embedding": vector(62)},
        {"embedding": None},
    ]
    assert _labels(_group("motif", rows)) == [1, 1, 3, 3, None]


def test_duplicate_matches_the_original_directly():
    rows = [
        _shot(0, 0, width=2000.0, height=1500.0),
        _shot(1, 8),
        _shot(0, 16, width=1000.0, height=750.0),
        _shot(0, 8, width=1000.0, height=1000.0),
        {"embedding": vector(8), "width": 1000.0, "height": 750.0},
        _shot(500, 8, width=400.0, height=300.0),
        _shot(0, 8, dhash=-1),
    ]
    found = _group("duplicate", rows)
    assert _labels(found["duplicate"]) == [2, None, 2, None, 2, 2, None]
    source = ["time", None, "time", None, "undated", "other", None]
    assert _labels(found["duplicate_source"]) == source


def test_duplicate_forms_no_chain():
    widths = (4000.0, 2000.0, 1000.0)
    rows = [
        _shot(0, a, width=w, height=w * 3 / 4)
        for a, w in zip((0, 10, 20), widths, strict=True)
    ]
    assert _labels(_group("duplicate", rows)["duplicate"]) == [None, 1, None]


def test_the_photo_of_another_person_is_never_the_original():
    rows = [_shot(0, 0, own=False), _shot(0, 0, width=400.0, height=300.0)]
    assert _labels(_group("duplicate", rows)["duplicate"]) == [2, None]
    rows = [_shot(0, 0, own=False), _shot(0, 0, own=False)]
    assert _labels(_group("duplicate", rows)["duplicate"]) == [None, None]


def _year(trip_days):
    rows = []
    for day in range(0, 360, 3):
        lat, lon = AWAY if day in trip_days else HOME
        taken = pd.Timestamp("2020-01-01 12:00") + pd.Timedelta(days=day)
        rows += [
            {
                "taken": taken + pd.Timedelta(minutes=m),
                "lat": lat,
                "lon": lon,
                "embedding": vector(0),
            }
            for m in range(10)
        ]
    return rows


def _trips(rows):
    made = table(rows)
    made["place"] = GROUPS["place"](made, **CONFIG["place"])
    return GROUPS["trip"](made, **CONFIG["trip"])


def test_trip_is_the_time_away():
    found = _trips(_year({30, 33, 36}))
    assert found["trip"].value_counts().to_dict() == {"2020-01-31": 30}
    assert set(found["trip_source"].dropna()) == {"time"}


def test_a_trip_takes_photos_without_a_position_and_named_days():
    day = pd.Timestamp("2020-02-03")
    extra = [
        {"taken": day + pd.Timedelta(hours=15), "embedding": vector(0)},
        {"day": day, "embedding": vector(0)},
        {"day": pd.Timestamp("2020-03-20"), "embedding": vector(0)},
        {"embedding": vector(0)},
    ]
    found = _trips(_year({30, 33, 36}) + extra).tail(4)
    assert _labels(found["trip"]) == ["2020-01-31", "2020-01-31", None, None]
    assert _labels(found["trip_source"]) == ["time", "name", None, None]


def test_a_small_run_is_no_trip():
    assert _trips(_year({30}))["trip"].isna().all()


def test_planted_trips_come_back(library, rated):
    found = GROUPS["trip"](rated, **{**CONFIG["trip"], "min_photos": 1})
    assert set(found["trip"].dropna()) == {t["start"] for t in library[1]["trips"]}


def test_planted_scenes_come_back(library, rated):
    moment = pd.Series(library[1]["moment_of"]).rename(int)
    known = rated[rated["scene"].notna()]
    truth = moment.reindex(known.index)
    first = known.index.to_series().groupby(truth).transform("min")
    assert (known["scene"] == first).mean() >= 0.95


@pytest.mark.parametrize("name", GROUPS)
def test_rules_of_every_group(name, rated):
    before = rated.drop(columns=["quality", "shot", "best"])
    kept = before.copy()
    label = pd.DataFrame(GROUPS[name](before, **CONFIG[name]))
    pd.testing.assert_frame_equal(before, kept)
    mixed = before.sample(frac=1, random_state=0)
    again = pd.DataFrame(GROUPS[name](mixed, **CONFIG[name]))
    pd.testing.assert_frame_equal(again.sort_index(), label)
    empty = pd.DataFrame(GROUPS[name](before.head(0), **CONFIG[name]))
    assert list(empty.columns) == list(label.columns)
    assert empty.empty


@pytest.mark.parametrize("name", GROUPS)
def test_an_unrelated_photo_changes_no_label(name, rated):
    label = pd.DataFrame(GROUPS[name](rated, **CONFIG[name]))
    size = len(rated["embedding"].dropna().iloc[0])
    new = rated.tail(1).assign(
        taken=pd.Timestamp("1999-01-01 12:00"),
        day=pd.Timestamp("1999-01-01"),
        lat=np.nan,
        lon=np.nan,
        dhash=0x5555,
        embedding=[-np.eye(1, size, dtype=np.float32)[0]],
    )
    new.index = [10**6]
    more = pd.concat([rated, new])
    again = pd.DataFrame(GROUPS[name](more, **CONFIG[name]))
    pd.testing.assert_frame_equal(again.loc[label.index], label)


def test_near_copies_of_one_day_form_no_chain():
    rows = [_shot(60 * i, 15 * i) for i in range(6)]
    assert len(set(_labels(_group("motif", rows)))) > 1


def test_scene_does_not_depend_on_the_order_of_one_second():
    rows = table([_shot(0, a, dhash=d) for a, d in ((0, 0), (50, -1), (5, 0))])
    label = GROUPS["scene"](rows, **CONFIG["scene"])
    again = GROUPS["scene"](rows.iloc[[0, 2, 1]], **CONFIG["scene"])
    pd.testing.assert_series_equal(again.sort_index(), label)


def test_an_unknown_size_does_not_hide_a_copy():
    rows = [_shot(0, 0), _shot(0, 0, width=np.nan, height=np.nan)]
    assert _labels(_group("duplicate", rows)["duplicate"]) == [None, 1]


@pytest.mark.parametrize("name", ["motif", "scene", "duplicate"])
@pytest.mark.parametrize("missing", ["embedding", "dhash"])
def test_a_missing_feature_gives_no_label(name, missing, rated):
    bare = rated.assign(**{missing: None})
    label = pd.DataFrame(GROUPS[name](bare, **CONFIG[name]))
    assert label.isna().all(axis=None) or (name, missing) == ("motif", "dhash")


def test_two_trips_of_one_day_have_two_names():
    day, near = pd.Timestamp("2020-02-03"), (51.0, 10.0)
    spots = [
        (5, near),
        (6, (51.5, 10.0)),
        (7, near),
        (12, HOME),
        (22, AWAY),
        (30, AWAY),
    ]
    rows = [
        {
            "taken": day + pd.Timedelta(hours=h, minutes=m),
            "lat": spot[0],
            "lon": spot[1],
            "embedding": vector(0),
        }
        for h, spot in spots
        for m in range(20)
    ]
    found = _trips([r for r in _year(set()) if r["taken"].date() != day.date()] + rows)
    assert set(found["trip"].dropna()) == {"2020-02-03", "2020-02-03-2"}


def test_a_label_is_the_smallest_id_of_its_group(rated):
    undated = rated.index % 10 == 0
    table = rated.assign(
        day=rated["day"].mask(undated), taken=rated["taken"].mask(undated)
    )
    for name in ("motif", "scene"):
        label = GROUPS[name](table, **CONFIG[name]).dropna()
        first = label.index.to_series().groupby(label).transform("min")
        assert (label == first).all()


def test_undated_photos_that_stay_apart_get_their_own_label():
    rows = [{"embedding": vector(0)}, {"embedding": vector(8)}, _shot(0, -17)]
    assert _labels(_group("motif", rows)) == [1, 2, 1]


def test_place_belongs_to_the_own_photos():
    spots = [(50.0, False), (50.0, True), (50.0, True), (51.0, False)]
    rows = [
        {"taken": pd.Timestamp("2020-01-01"), "lat": lat, "lon": 10.0, "own": own}
        for lat, own in spots
    ]
    assert _labels(_group("place", rows)) == [2, 2, 2, None]


def test_one_day_at_one_place_is_no_trip():
    rows = [r for r in _year({30}) if r["lat"] == HOME[0]]
    away = [r for r in _year({30}) if r["lat"] == AWAY[0]] * 3
    assert _trips(rows + away)["trip"].isna().all()


def test_only_undated_photos_count_for_the_blocks(monkeypatch):
    monkeypatch.setitem(GROUPS["motif"].__globals__, "MAX_EVENT", 3)
    rows = [
        {"embedding": vector(0)},
        *[_shot(60 * i, 90) for i in range(4)],
        {"embedding": vector(23)},
    ]
    assert _labels(_group("motif", rows)) == [1, 2, 2, 2, 2, 1]
