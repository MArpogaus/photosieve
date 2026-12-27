"""The grades: 0 to 100, and missing when the input is missing."""

import numpy as np
import pandas as pd
import pytest
from tables import face, table

from photosieve.config import read_config
from photosieve.grades import GRADES
from photosieve.grades.weighted import weighted

CONFIG = read_config(None)["grades"]


def _grade(name, shots, **columns):
    """Return a grade of the shots of one scene; a shot is a list of faces."""
    value = [None if s is None else np.concatenate([np.zeros(0), *s]) for s in shots]
    rows = [{"faces": v, "scene": 1, **columns} for v in value]
    return GRADES[name](table(rows), **CONFIG[name]).tolist()


def test_smile_is_the_share_of_the_people_in_the_scene():
    glad, calm = face(smile=0.75), face(smile=0.74)
    assert _grade("smile", [[glad, glad], [glad, calm], [glad], []]) == [100, 50, 50, 0]


def test_open_eyes_look_at_the_camera():
    faces = [face(), face(blink=0.6, smile=1), face(yaw=26), face(yaw=-25, blink=0.5)]
    assert _grade("eyes", [faces]) == [50]


@pytest.mark.parametrize("name", ["eyes", "smile"])
def test_people_in_the_background_do_not_count(name):
    near, far = face(smile=1), face(width=0.03, height=0.03, yaw=90)
    assert _grade(name, [[near, far, far], [near]]) == [100, 100]


@pytest.mark.parametrize("name", ["eyes", "smile"])
def test_a_photo_without_a_scene_stands_alone(name):
    near = face(smile=1)
    assert _grade(name, [[near], [near, near]], scene=pd.NA) == [100, 100]


@pytest.mark.parametrize("name", ["eyes", "smile"])
@pytest.mark.parametrize("faces", [None, [], [face(yaw=np.nan)]])
def test_no_readable_face_gives_no_grade(name, faces):
    assert np.isnan(_grade(name, [faces])[0])


def test_a_photo_that_was_not_searched_has_no_grade():
    grade = _grade("smile", [[face(smile=1)], None])
    assert grade[0] == 100
    assert np.isnan(grade[1])


def test_weighted_leaves_out_missing_grades():
    rows = pd.DataFrame({"a": [100, 100, np.nan], "b": [0, np.nan, np.nan]})
    assert weighted(rows, {"a": 3, "b": 1}).tolist()[:2] == [75, 100]
    assert np.isnan(weighted(rows, {"a": 3, "b": 1})[2])


def test_weighted_within_a_group_needs_the_grade_of_all_its_photos():
    rows = pd.DataFrame(
        {
            "a": [80, 40, 80, 40, 10],
            "b": [0, np.nan, 0, 100, 10],
            "scene": [1, 1, 3, 3, pd.NA],
        }
    )
    grade = weighted(rows, {"a": 1, "b": 1}, within="scene")
    assert grade.tolist()[:4] == [80, 40, 40, 70]
    assert np.isnan(grade[4])


@pytest.mark.parametrize("name", GRADES)
def test_rules_of_every_grade(name, rated):
    options = CONFIG.get(name, {})
    given = rated.assign(
        sharpness=np.linspace(-9, 0, len(rated)),
        exposure=np.linspace(0, 1, len(rated)),
        faces=[face(smile=0.9), face(blink=0.9), None] * (len(rated) // 3)
        + [None] * (len(rated) % 3),
    )
    kept = given.copy()
    grade = GRADES[name](given, **options)
    pd.testing.assert_frame_equal(given, kept)
    assert grade.dropna().between(0, 100).all()
    assert grade.nunique() > 1
    mixed = GRADES[name](given.sample(frac=1, random_state=0), **options)
    pd.testing.assert_series_equal(mixed.sort_index(), grade)
    assert GRADES[name](given.head(0), **options).empty
    bare = given.assign(sharpness=np.nan, exposure=np.nan, faces=None)
    assert GRADES[name](bare, **options).isna().all()
