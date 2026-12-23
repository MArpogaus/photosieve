"""Tests of the photos table and the shown file."""

import dataclasses

import numpy as np
import pytest
from conftest import plan, variant

from photosieve import transparency

LOST = 10**9


def _plan(years, library, name):
    _, truth = library
    year, books = truth["years"][-1], truth["years"][:-1]
    target = dataclasses.replace(years[year], missing=np.array([LOST]))
    config = variant(name)
    if "motives" in config:
        config["motives"]["copy"] = 1.0
    return target, plan({**years, year: target}, year, books, config, 40)


def test_photos_table_covers_every_photo(years, library):
    """The table holds each ranked photo and each photo without preview once."""
    target, (ids, _, table) = _plan(years, library, "motive")
    assert list(table.columns) == list(transparency.PHOTO_COLUMNS)
    assert sorted(table["fileid"]) == sorted([*target.fileid, LOST])
    assert table["reason"].str.len().min() > 0
    slot = table.set_index("fileid")["slot"]
    assert set(slot.loc[ids]) <= {"kept", "exploit", "surprise"}
    assert (slot != "empty").sum() == len(ids)
    assert slot.loc[LOST] == "empty"


def test_table_names_the_favorites_and_the_draw(years, library):
    """Kept photos are the favorites; the motive variant has surprise picks."""
    target, (_, _, table) = _plan(years, library, "motive")
    slot = table.set_index("fileid")["slot"]
    assert set(slot[slot == "kept"].index) == set(target.fileid[target.favorite])
    assert (slot == "surprise").any()
    drawn = table[table["slot"] == "surprise"]
    assert drawn["reason"].str.contains("median").all()


def test_motive_column_only_with_motives(years, library):
    """A variant without motives leaves the column empty."""
    _, (_, _, motive) = _plan(years, library, "motive")
    _, (_, _, event) = _plan(years, library, "event")
    assert (motive["motive"].iloc[:-1] != "").all()
    assert (event["motive"] == "").all()


def test_shown_only_grows(tmp_path):
    """A second run adds new picks and leaves the old rows as they are."""
    path = tmp_path / "2026.shown.tsv"
    transparency.write_shown(
        path, np.array([5, 6]), np.array(["kept", "exploit"]), "d1"
    )
    first = path.read_text()
    assert first == "fileid\tfirst_date\tslot\n5\td1\tkept\n6\td1\texploit\n"
    ids, slots = np.array([6, 7]), np.array(["surprise", "surprise"])
    transparency.write_shown(path, ids, slots, "d2")
    assert path.read_text() == first + "7\td2\tsurprise\n"
    transparency.write_shown(path, ids, slots, "d3")
    assert path.read_text() == first + "7\td2\tsurprise\n"


def test_failed_write_keeps_the_shown_file(tmp_path, monkeypatch):
    """A write that fails before the replace leaves the old file as it was."""
    path = tmp_path / "2026.shown.tsv"
    transparency.write_shown(path, np.array([5]), np.array(["kept"]), "d1")
    first = path.read_text()

    def broken(self, target):
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        transparency.write_shown(path, np.array([6]), np.array(["kept"]), "d2")
    assert path.read_text() == first


def test_reasons_hold_no_tab_or_newline(years, library):
    """The reasons hold no tab or newline that would break the TSV."""
    _, (_, _, table) = _plan(years, library, "motive")
    assert not table["reason"].str.contains("[\t\n]").any()
