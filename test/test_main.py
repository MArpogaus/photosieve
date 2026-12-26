"""The commands: what gets computed again, and what the files hold."""

import json

import numpy as np
import pandas as pd
import pytest

from photosieve.cli import cli
from photosieve.features import FEATURES
from photosieve.learn import compare, fit
from photosieve.main import extract, rate, read_config, save
from photosieve.store import open_store

FIT = {"min_liked": 5, "min_years": 3, "min_gain": 0.1, "alpha": 100}


def test_extract_computes_only_what_is_missing(photos, tmp_path, monkeypatch):
    con, config, some = open_store(tmp_path / "s"), read_config(None), photos.head(40)
    seen = []
    load = FEATURES["exposure"].load
    monkeypatch.setattr(
        FEATURES["exposure"], "load", lambda: lambda p: seen.append(p.id) or load()(p)
    )
    readable = some.index[some["path"] != ""]
    extract(some, con, ["exposure"], config)
    assert sorted(seen) == list(readable)
    seen.clear()
    extract(some, con, ["exposure"], config)
    assert not seen
    changed = some.assign(version=some["version"].where(some.index != readable[3], "x"))
    extract(changed, con, ["exposure"], config)
    assert seen == [readable[3]]
    seen.clear()
    extract(some.assign(faces="[]"), con, ["exposure"], config)
    assert seen == [readable[3]]


def test_a_photo_that_fails_is_tried_again(photos, tmp_path):
    con, config = open_store(tmp_path / "s"), read_config(None)
    some = photos[photos["path"] != ""].head(3)
    broken = some.assign(path=[*some["path"][:2], str(tmp_path / "none.jpg")])
    assert extract(broken, con, ["dhash"], config) == 1
    assert rate(broken, con, config, None)["dhash"].notna().sum() == 2
    assert extract(some, con, ["dhash"], config) == 0


def test_an_own_config_replaces_entries(photos, store, tmp_path):
    path = tmp_path / "own.yaml"
    path.write_text("weighted: {portrait: {weights: {smile: 2, exposure: 1}}}")
    config = read_config(path)
    table = rate(photos, store, config, None)
    known = table["exposure"].notna()
    assert np.allclose(table["portrait"][known], table["exposure"][known])
    assert "quality" in table
    path.write_text("weights: {}")
    with pytest.raises(ValueError, match="unknown sections"):
        read_config(path)


def test_save_writes_labels_as_they_are(rated, tmp_path):
    save(rated, tmp_path / "grades.tsv")
    text = pd.read_csv(tmp_path / "grades.tsv", sep="\t", dtype=str).set_index("id")
    assert len(text) == len(rated)
    assert set(text.columns) == {
        "version", "place", "trip", "trip_source", "motif", "scene", "duplicate",
        "duplicate_source", "sharpness", "exposure", "eyes", "smile", "taste",
        "quality", "shot", "best",
    }  # fmt: skip
    assert text["scene"].dropna().isin(text.index).all()
    unread = text[rated["embedding"].isna().to_numpy()]
    assert len(unread)
    assert (
        unread[["motif", "scene", "duplicate", "quality", "best"]].isna().all(axis=None)
    )
    assert [p.name for p in tmp_path.iterdir()] == ["grades.tsv"]


def test_taste_finds_the_planted_taste(rated):
    model, report = fit(rated, **FIT)
    assert model
    assert (report["taste"] > report["quality"]).all()


def test_no_taste_without_enough_liked_photos(rated):
    model, report = fit(rated[rated["day"].dt.year < 2021], **FIT)
    assert model is None
    assert report.empty


def test_compare_counts_scenes_with_a_liked_photo(rated):
    counts = compare(rated, ["sharpness", "eyes"]).set_index("grade")
    assert counts.loc["sharpness", "wins"] >= 1.5 * counts.loc["sharpness", "chance"]
    assert counts.loc["sharpness", "used"] > 50
    assert counts.loc["eyes", "used"] == 0


def test_the_commands_work_together(library, tmp_path, capsys):
    (tmp_path / "own.yaml").write_text(json.dumps({"fit": FIT}))
    given = [str(library[0] / "photos.tsv"), "--store", str(tmp_path / "store")]
    given += ["--config", str(tmp_path / "own.yaml")]
    taste, out = tmp_path / "taste.json", tmp_path / "grades.tsv"
    assert cli(["extract", *given]) == 0
    assert cli(["fit", *given, "--out", str(taste)]) == 0
    assert set(json.loads(taste.read_text())) == {"mean", "scale", "weights"}
    assert cli(["rate", *given, "--taste", str(taste), "--out", str(out)]) == 0
    assert pd.read_csv(out, sep="\t")["taste"].notna().mean() > 0.9
    assert cli(["compare", *given]) == 0
    assert "sharpness" in capsys.readouterr().out


def test_an_error_is_one_line(tmp_path, capsys):
    assert cli(["extract", str(tmp_path / "none.tsv")]) == 1
    assert capsys.readouterr().err.count("\n") == 1


def test_empty_folder(tmp_path):
    given = [str(tmp_path), "--store", str(tmp_path / "store")]
    assert cli(["extract", *given]) == 0
    assert cli(["rate", *given, "--out", str(tmp_path / "grades.tsv")]) == 0
