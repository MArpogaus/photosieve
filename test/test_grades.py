"""The grades: 0 to 100, and missing when the input is missing."""

import numpy as np
import pandas as pd
import pytest
from tables import table

from photosieve.config import read_config
from photosieve.grades import GRADES
from photosieve.grades.weighted import weighted

CONFIG = read_config(None)["grades"]


def _faces(name, faces):
    return GRADES[name](table([{"faces": faces}]), **CONFIG[name]).iloc[0]


def test_smile_is_the_share_of_the_readable_faces():
    faces = [[0.1, 0.75]] * 5 + [[0.1, 0.74]] * 5 + [None]
    assert _faces("smile", faces) == 50


def test_a_smiling_face_has_open_eyes():
    assert _faces("eyes", [[0.9, 0.9], [0.9, 0.1], [0.2, 0.1], [0.5, 0]]) == 75


@pytest.mark.parametrize("name", ["eyes", "smile"])
@pytest.mark.parametrize("faces", [None, np.nan, [], [None]])
def test_no_readable_face_gives_no_grade(name, faces):
    assert np.isnan(_faces(name, faces))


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
        faces=[[[0.1, 0.9]], [[0.9, 0.1]], None] * (len(rated) // 3)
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
