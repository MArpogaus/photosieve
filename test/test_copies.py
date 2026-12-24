"""Tests of photosieve.copies."""

import numpy as np
import pandas as pd
import pytest

from photosieve.copies import copies


def _unit(degrees):
    rad = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)


def _found(sizes, degrees=None, fileid=None, epoch=None):
    """Return the row of the keeper per photo; all photos show one picture."""
    w, h = np.array(sizes, dtype=int).reshape(-1, 2).T
    n = len(w)
    meta = pd.DataFrame(
        {
            "fileid": np.arange(1, n + 1) if fileid is None else np.array(fileid),
            "epoch": np.zeros(n, dtype=int) if epoch is None else np.array(epoch),
            "w": w,
            "h": h,
        }
    )
    emb = _unit(np.zeros(n) if degrees is None else degrees)
    return copies(meta, emb, 0.98).tolist()


BIG, MIDDLE, SMALL = (800, 600), (700, 525), (600, 450)


def test_pair_is_linked_and_the_larger_photo_keeps():
    """The smaller of two equal-aspect photos with cos 1 names the larger one."""
    assert _found([(400, 300), BIG]) == [1, -1]


@pytest.mark.parametrize(
    "sizes",
    [
        [(400, 300), (900, 600)],
        [(0, 0), (0, 0), (100, 100), (0, 50)],
        [(400, 300), (300, 400)],
        [(400, 300), (400, 300)],
    ],
    ids=["other aspect", "unknown size", "rotated", "equal pixels"],
)
def test_no_copy_by_size(sizes):
    """Another aspect, an unknown size, a rotation or equal pixels: no copy."""
    assert _found(sizes) == [-1] * len(sizes)


def test_aspect_within_one_percent_is_linked():
    """An aspect ratio that differs by less than 1 % links."""
    assert _found([(1000, 750), (1005, 750)]) == [1, -1]


@pytest.mark.parametrize(("seconds", "found"), [(2, 0), (3, -1)])
def test_other_shot_of_the_scene_is_not_linked(seconds, found):
    """A smaller photo taken 3 s after the keeper is another shot, no copy."""
    assert _found([BIG, (400, 300)], epoch=[0, seconds]) == [-1, found]


@pytest.mark.parametrize(("cos", "found"), [(0.979, -1), (0.981, 0)])
def test_the_bound_of_the_similarity(cos, found):
    """A pair at cos 0.979 stays apart at 0.98; a pair at 0.981 links."""
    degrees = [0, np.degrees(np.arccos(cos))]
    assert _found([BIG, (400, 300)], degrees) == [-1, found]


def test_a_copy_of_a_copy_far_in_time_from_the_keeper_is_left_out():
    """C links to the copy B within 2 s but is 4 s from the keeper A."""
    assert _found([BIG, MIDDLE, SMALL], epoch=[0, 2, 4]) == [-1, 0, -1]


def test_a_copy_of_a_copy_unlike_the_keeper_is_left_out():
    """C links to the copy B but is below the limit to the keeper A."""
    angle = np.degrees(np.arccos(0.985))
    assert _found([BIG, MIDDLE, SMALL], [0, angle, 2 * angle]) == [-1, 0, -1]


def test_a_copy_of_the_second_of_two_large_shots_names_that_shot():
    """The first shot is like the second one, but not like the copy of it."""
    angle = np.degrees(np.arccos(0.985))
    assert _found([BIG, BIG, SMALL], [0, angle, 2 * angle]) == [-1, -1, 1]


def test_larger_shot_later_does_not_take_the_keeper():
    """A larger photo 100 s later is no link, so the 1-s pair stays a pair."""
    assert _found([BIG, MIDDLE, (900, 675)], epoch=[0, 1, 100]) == [-1, 0, -1]


def test_each_run_of_photos_finds_its_own_copies():
    """Pairs with a gap between them get the rows of the whole year."""
    sizes = [SMALL, BIG, (900, 675), SMALL, BIG]
    assert _found(sizes, epoch=[0, 1, 50, 100, 102]) == [1, -1, -1, 4, -1]


def test_each_run_of_photos_compares_its_own_values():
    """A later run takes its own embeddings and its own aspect ratios."""
    late = [0, 1, 100, 101]
    assert _found([BIG, SMALL, SMALL, BIG], [0, 90, 0, 0], epoch=late) == [
        -1,
        -1,
        3,
        -1,
    ]
    assert _found([BIG, SMALL, (900, 600), (400, 300)], epoch=late) == [-1, 0, -1, -1]


def test_equal_keepers_go_by_the_smallest_fileid():
    """Of two largest photos the one with the smaller fileid is the keeper."""
    assert _found([BIG, BIG, SMALL], fileid=[9, 5, 1]) == [-1, -1, 1]
    assert _found([BIG, BIG, SMALL], fileid=[5, 9, 1]) == [-1, -1, 0]


def test_the_largest_of_two_larger_photos_is_the_keeper():
    """The two larger photos are not alike, so none of them is a copy."""
    angle = np.degrees(np.arccos(0.985))
    degrees = [0, 2 * angle, angle]
    assert _found([BIG, MIDDLE, SMALL], degrees, [9, 5, 1]) == [-1, -1, 0]


def test_two_pictures_stay_apart():
    """Two pictures at one time: each copy names the larger photo of its picture."""
    sizes = [(400, 300), (400, 300), BIG, BIG, (400, 300)]
    assert _found(sizes, [0, 90, 0, 90, 45]) == [2, 3, -1, -1, -1]


def test_empty_year_has_no_copies():
    """No photos, no rows."""
    assert _found([]) == []


def test_blocks_do_not_change_the_links(monkeypatch):
    """A block size of 2 gives the same keepers as one block."""
    angle = np.degrees(np.arccos(0.99))
    sizes, degrees = [(400 + i, 300) for i in range(5)], [0, 90, angle, 90 + angle, -20]
    whole = _found(sizes, degrees)
    monkeypatch.setattr("photosieve.motives.BLOCK", 2)
    assert _found(sizes, degrees) == whole
    assert whole == [2, 3, -1, -1, -1]
