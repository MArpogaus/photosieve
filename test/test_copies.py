"""Tests of photosieve.copies and its file in the yearly run."""

import numpy as np
import pandas as pd

from photosieve import copies
from photosieve.copies import COLUMNS


def _unit(degrees):
    rad = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)


def _meta(*sizes, fileid=None, epoch=None):
    w, h = np.array(sizes, dtype=int).reshape(-1, 2).T
    ids = np.arange(1, len(w) + 1) if fileid is None else np.array(fileid)
    when = np.zeros(len(w), dtype=int) if epoch is None else np.array(epoch)
    return pd.DataFrame({"fileid": ids, "epoch": when, "w": w, "h": h})


def test_pair_is_linked_and_the_larger_photo_keeps():
    """Two equal-aspect photos with cos 1 form one group; the larger is keeper."""
    out = copies.copies(_meta((400, 300), (800, 600)), _unit([0, 0]), 0.98)
    assert out["group"].tolist() == [2, 2]
    assert out["fileid"].tolist() == [2, 1]
    assert out["keeper"].tolist() == [1, 0]
    assert out["cos"].tolist() == [1.0, 1.0]
    assert list(out.columns) == list(COLUMNS)


def test_other_aspect_is_not_linked():
    """The same picture at 4:3 and at 3:2 is no strict copy."""
    assert copies.copies(_meta((400, 300), (900, 600)), _unit([0, 0]), 0.98).empty


def test_unknown_size_is_not_linked():
    """A photo with a width or height of 0 is never a strict copy."""
    out = copies.copies(
        _meta((0, 0), (0, 0), (100, 100), (0, 50)), _unit([0] * 4), 0.98
    )
    assert out.empty


def test_other_shot_of_the_scene_is_not_linked():
    """A smaller photo taken 3 s after the keeper is another shot, no copy."""
    sizes = ((800, 600), (400, 300))
    assert copies.copies(_meta(*sizes, epoch=[0, 3]), _unit([0, 0]), 0.98).empty
    assert len(copies.copies(_meta(*sizes, epoch=[0, 2]), _unit([0, 0]), 0.98)) == 2


def test_chain_member_far_in_time_from_the_keeper_is_left_out():
    """C links to B within 2 s but is 4 s from the keeper A: it is left out."""
    meta = _meta((800, 600), (700, 525), (600, 450), epoch=[0, 2, 4])
    out = copies.copies(meta, _unit([0, 0, 0]), 0.98)
    assert out["fileid"].tolist() == [1, 2]


def test_larger_shot_later_does_not_take_the_keeper():
    """A larger photo 100 s later is no link, so the 1-s pair keeps its group."""
    meta = _meta((800, 600), (700, 525), (900, 675), epoch=[0, 1, 100])
    out = copies.copies(meta, _unit([0, 0, 0]), 0.98)
    assert out["fileid"].tolist() == [1, 2]


def test_rotated_copy_is_not_linked():
    """A portrait and a landscape photo with the same pixels stay apart."""
    assert copies.copies(_meta((400, 300), (300, 400)), _unit([0, 0]), 0.98).empty


def test_aspect_within_one_percent_is_linked():
    """An aspect ratio that differs by less than 1 % links."""
    out = copies.copies(_meta((1000, 750), (1005, 750)), _unit([0, 0]), 0.98)
    assert len(out) == 2


def test_cos_just_below_the_bound_is_not_linked():
    """A pair at cos 0.979 stays apart at 0.98; a pair at 0.981 links."""
    sizes = _meta((400, 300), (401, 300))
    assert copies.copies(sizes, _unit([0, np.degrees(np.arccos(0.979))]), 0.98).empty
    assert (
        len(copies.copies(sizes, _unit([0, np.degrees(np.arccos(0.981))]), 0.98)) == 2
    )


def test_transitive_group_of_three_orders_members_by_cos():
    """A links to B and C; the members follow the keeper by falling cos."""
    emb = _unit([0, np.degrees(np.arccos(0.985)), np.degrees(np.arccos(0.99))])
    out = copies.copies(_meta((800, 600), (400, 300), (600, 450)), emb, 0.98)
    assert out["group"].tolist() == [1, 1, 1]
    assert out["fileid"].tolist() == [1, 3, 2]
    assert out["keeper"].tolist() == [1, 0, 0]
    assert out["cos"].tolist() == [1.0, 0.99, 0.985]


def test_chain_links_photos_that_are_far_apart():
    """C joins through B but is below the limit to the keeper A: it is left out."""
    angle = np.degrees(np.arccos(0.985))
    emb = _unit([0, angle, 2 * angle])
    out = copies.copies(_meta((800, 600), (700, 525), (600, 450)), emb, 0.98)
    assert out["group"].tolist() == [1, 1]
    assert out["fileid"].tolist() == [1, 2]
    assert (out["cos"] >= 0.98).all()


def test_equal_pixels_are_not_copies():
    """Two photos with equal w*h and cos 1 form no group."""
    out = copies.copies(
        _meta((400, 300), (400, 300), fileid=[9, 5]), _unit([0, 0]), 0.98
    )
    assert out.empty


def test_member_needs_fewer_pixels_than_the_keeper():
    """An equal-pixel photo next to a larger keeper is left out."""
    out = copies.copies(
        _meta((400, 300), (400, 300), (800, 600)), _unit([0, 0, 0]), 0.98
    )
    assert out["fileid"].tolist() == [3, 1, 2]
    out = copies.copies(
        _meta((800, 600), (800, 600), (400, 300)), _unit([0, 0, 0]), 0.98
    )
    assert out["fileid"].tolist() == [1, 3]


def test_groups_are_ordered_by_keeper_and_singles_are_left_out():
    """Two groups and one single photo: rows by group id, the single is absent."""
    emb = _unit([0, 90, 0, 90, 45])
    meta = _meta((400, 300), (400, 300), (800, 600), (800, 600), (400, 300))
    out = copies.copies(meta, emb, 0.98)
    assert out["group"].tolist() == [3, 3, 4, 4]
    assert out["fileid"].tolist() == [3, 1, 4, 2]


def test_empty_year_gives_an_empty_table():
    """No photos, no rows, the header stays."""
    out = copies.copies(_meta(), np.zeros((0, 2), np.float32), 0.98)
    assert out.empty
    assert list(out.columns) == list(COLUMNS)


def test_blocks_do_not_change_the_links(monkeypatch):
    """A block size of 2 gives the same groups as one block."""
    angle = np.degrees(np.arccos(0.99))
    emb = _unit([0, 90, angle, 90 + angle, -angle])
    meta = _meta(*[(400 + i, 300) for i in range(5)])
    whole = copies.copies(meta, emb, 0.98)
    monkeypatch.setattr("photosieve.motives.BLOCK", 2)
    assert copies.copies(meta, emb, 0.98).equals(whole)
    assert len(whole) == 4
