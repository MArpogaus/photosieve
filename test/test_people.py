"""The names of the faces."""

import numpy as np
import pandas as pd
from tables import face, table

from photosieve.config import read_config
from photosieve.main import people
from photosieve.photos import FACE, VECTOR

CONFIG = read_config(None)["people"]


def _name(shots, known):
    """Name the faces of shots, given as (scene, faces) with ids from 1."""
    rows = [
        {"scene": scene, "faces": np.concatenate([np.zeros(0), *faces])}
        for scene, faces in shots
    ]
    columns = ["id", "x", "y", "width", "height", "person"]
    known = pd.DataFrame(known, columns=columns)
    faces = people(table(rows), known, **CONFIG)[0]
    return faces.astype(object).where(faces.notna(), None)


def _tiny():
    return np.r_[face()[: len(FACE)], np.full(VECTOR, np.nan, np.float32)]


def _at(photo, person, x=0.0):
    return (photo, x, 0.0, 0.1, 0.1, person)


def test_a_known_face_keeps_its_person_at_the_same_place():
    faces = _name(
        [(1, [face(), face(x=0.5)])], [_at(1, "Ada", 0.52), _at(1, "Bo", 0.9)]
    )
    assert faces["person"].tolist() == [None, "Ada"]
    assert faces["source"].tolist() == [None, "known"]


def test_the_best_overlap_wins_and_a_name_is_used_once():
    known = [_at(1, "Ada", 0.01), _at(1, "Bo", 0.03)]
    faces = _name([(1, [face(), face(x=0.03)])], known)
    assert faces["person"].tolist() == ["Ada", "Bo"]


def test_a_person_keeps_the_name_through_a_scene():
    shots = [
        (1, [face(), face(x=0.5, angle=90)]),
        (1, [face(x=0.6, angle=80), face(angle=9)]),
    ]
    faces = _name(shots, [_at(1, "Ada")])
    assert faces["person"].tolist() == ["Ada", None, None, "Ada"]
    assert faces["source"].tolist() == ["known", None, None, "scene"]
    assert faces["track"].tolist() == [0, 1, 1, 0]


def test_two_faces_of_one_photo_are_two_people():
    faces = _name([(1, [face()]), (1, [face(angle=5), face(x=0.5)])], [_at(1, "Ada")])
    assert faces["person"].tolist() == ["Ada", "Ada", None]


def test_a_track_with_two_known_people_names_nobody_else():
    shots = [(1, [face()]), (1, [face()]), (1, [face()])]
    faces = _name(shots, [_at(1, "Ada"), _at(2, "Bo")])
    assert faces["person"].tolist() == ["Ada", "Bo", None]


def test_alike_faces_of_two_other_scenes_give_the_name():
    shots = [
        (1, [face()]),
        (2, [face(angle=5)]),
        (3, [face(angle=9)]),
        (4, [face(angle=80)]),
    ]
    faces = _name(shots, [_at(1, "Ada"), _at(2, "Ada")])
    assert faces["person"].tolist() == ["Ada", "Ada", "Ada", None]
    assert faces["source"].tolist() == ["known", "known", "alike", None]
    alone = _name(shots, [_at(1, "Ada")])
    assert alone["person"].tolist() == ["Ada", None, None, None]


def test_the_shots_of_one_scene_have_one_voice():
    shots = [(1, [face()]), (1, [face()]), (1, [face()]), (2, [face()])]
    faces = _name(shots, [_at(1, "Ada"), _at(2, "Ada"), _at(3, "Ada")])
    assert faces["person"].tolist() == ["Ada", "Ada", "Ada", None]


def test_a_doubtful_known_face_keeps_its_person_and_shows_the_vote():
    shots = [(n, [face(angle=n)]) for n in range(1, 5)]
    known = [_at(1, "Bo"), *(_at(n, "Ada") for n in (2, 3, 4))]
    faces = _name(shots, known)
    assert faces["person"].tolist() == ["Bo", "Ada", "Ada", "Ada"]
    assert faces["vote"][0] == "Ada"


def test_a_person_is_once_in_a_photo():
    shots = [(1, [face()]), (2, [face()]), (3, [face(angle=9), face(x=0.5, angle=3)])]
    faces = _name(shots, [_at(1, "Ada"), _at(2, "Ada")])
    assert faces["person"].tolist() == ["Ada", "Ada", None, "Ada"]


def test_faces_without_a_vector_have_no_person():
    """A library can have only tiny faces, and they get a position only."""
    faces = _name([(1, [_tiny()]), (1, [_tiny()])], [])
    assert faces["person"].tolist() == [None, None]
    assert faces["track"].tolist() == [0, 1]


def test_no_known_face_names_nobody():
    assert _name([(1, [face()]), (2, [face()])], [])["person"].isna().all()
