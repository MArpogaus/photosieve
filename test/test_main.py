"""The commands: what gets computed again, and what the files hold."""

import base64
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from tables import face

from photosieve.cli import cli
from photosieve.config import read_config
from photosieve.features import FEATURES
from photosieve.grades.weighted import weighted
from photosieve.main import compare, extract, fit, rate, to_tsv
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
    extract(some, con, ["exposure"], config)
    assert seen == [readable[3]]


def test_a_photo_that_fails_is_tried_again(photos, tmp_path):
    con, config = open_store(tmp_path / "s"), read_config(None)
    some = photos[photos["path"] != ""].head(3)
    broken = some.assign(path=[*some["path"][:2], str(tmp_path / "none.jpg")])
    assert extract(broken, con, ["dhash"], config) == 1
    assert rate(broken, con, config, None)["dhash"].notna().sum() == 2
    assert extract(some, con, ["dhash"], config) == 0


def test_only_the_changed_input_recomputes(photos, tmp_path, monkeypatch):
    con, config, seen = open_store(tmp_path / "s"), read_config(None), []
    some, names = photos.head(5), ["exposure", "faces"]
    for name in names:
        monkeypatch.setattr(
            FEATURES[name],
            "load",
            lambda name=name, **_: lambda p: seen.append(name) or 1,
        )

    def computed(table, config=config):
        seen.clear()
        extract(table, con, names, config)
        return set(seen)

    assert computed(some) == set(names)
    assert computed(some.assign(taken=pd.NaT)) == set()
    models = config["features"]["faces"]
    moved = {
        **config,
        "features": {"faces": {**models, "read": "/else/face_landmarker.task"}},
    }
    assert computed(some, moved) == set()
    more = {**config, "features": {"faces": {**models, "identify": "/else/who.onnx"}}}
    assert computed(some, more) == {"faces"}
    monkeypatch.setattr(FEATURES["exposure"], "VERSION", 99)
    assert computed(some, more) == {"exposure"}


def test_a_huge_picture_does_not_stop_the_others(photos, tmp_path, monkeypatch):
    con = open_store(tmp_path / "s")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert extract(photos.head(3), con, ["dhash"], read_config(None)) == 3


def test_a_store_without_features_gives_no_grades(photos, tmp_path):
    with pytest.raises(ValueError, match="run extract first"):
        rate(photos, open_store(tmp_path / "s"), read_config(None), None)


def test_a_smile_wins_a_scene_only_when_all_shots_have_faces(photos, store):
    table = rate(photos, store, read_config(None), None)
    first = table["scene"].value_counts().index[0]
    scene = table[table["scene"] == first]
    worst = scene["quality"].idxmin()
    shot = read_config(None)["weighted"]["shot"]
    faces = scene.assign(eyes=100.0, smile=[100.0 * (i == worst) for i in scene.index])
    assert weighted(faces, **shot).idxmax() == worst
    faces.loc[scene["quality"].idxmax(), "smile"] = np.nan
    assert weighted(faces, **shot).idxmax() == scene["quality"].idxmax()
    assert table["shot"][table["scene"].isna()].isna().all()


def test_the_file_holds_labels_as_they_are(rated, tmp_path):
    (tmp_path / "grades.tsv").write_text(to_tsv(rated))
    text = pd.read_csv(tmp_path / "grades.tsv", sep="\t", dtype=str).set_index("id")
    assert len(text) == len(rated)
    assert set(text.columns) == {
        "version", "day", "place", "trip", "trip_source", "motif", "scene", "duplicate",
        "duplicate_source", "sharpness", "exposure", "eyes", "smile", "taste",
        "quality", "shot", "best",
    }  # fmt: skip
    assert text["scene"].dropna().isin(text.index).all()
    unread = text[rated["embedding"].isna().to_numpy()]
    assert len(unread)
    assert (
        unread[["motif", "scene", "duplicate", "quality", "best"]].isna().all(axis=None)
    )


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
    (tmp_path / "own.yaml").write_text(json.dumps({"fit": {"taste": FIT}}))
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


def test_people_writes_one_line_per_face(
    photos, library, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        FEATURES["faces"], "load", lambda **_: lambda p: np.r_[face(), face(x=0.5)]
    )
    con, some = open_store(tmp_path / "store"), photos[photos["path"] != ""].head(3)
    config = tmp_path / "own.yaml"
    config.write_text("features: {faces: {identify: who.onnx}}")
    extract(some, con, ["faces"], read_config(config))
    known = tmp_path / "known.tsv"
    known.write_text(
        f"id\tx\ty\twidth\theight\tperson\n{some.index[0]}\t0\t0\t0.1\t0.1\tAda\n"
    )
    given = [str(library[0] / "photos.tsv"), "--store", str(tmp_path / "store")]
    out = tmp_path / "faces.tsv"
    given += ["--known", str(known), "--out", str(out)]
    assert cli(["people", *given]) == 1
    assert "features.faces.identify" in capsys.readouterr().err
    given += ["--config", str(config)]
    assert cli(["people", *given]) == 0
    faces = pd.read_csv(out, sep="\t")
    assert len(faces) == 6
    named = faces[faces["id"] == some.index[0]].sort_values("face")
    assert named["person"].tolist()[0] == "Ada"
    vector = np.frombuffer(base64.b64decode(faces["vector"][0]), "<f4")
    assert vector[:2].tolist() == [1, 0]
    known.write_text("id\tx\n1\t0\n")
    assert cli(["people", *given]) == 1


def test_an_error_is_one_line(tmp_path, capsys):
    assert cli(["extract", str(tmp_path / "none.tsv")]) == 1
    assert capsys.readouterr().err.count("\n") == 1


def test_an_empty_folder_keeps_the_old_file(tmp_path):
    out = tmp_path / "grades.tsv"
    out.write_text("old")
    (tmp_path / "empty").mkdir()
    given = [str(tmp_path / "empty"), "--store", str(tmp_path / "store")]
    assert cli(["rate", *given, "--out", str(out)]) == 1
    assert out.read_text() == "old"


def test_compare_needs_a_liked_photo(photos, store, tmp_path, capsys, library):
    table = tmp_path / "photos.tsv"
    rows = pd.read_csv(library[0] / "photos.tsv", sep="\t", dtype=str)
    rows.assign(liked="0").to_csv(table, sep="\t", index=False)
    given = [str(table), "--store", str(library[0] / "store.sqlite")]
    assert cli(["compare", *given]) == 1
    assert "column liked" in capsys.readouterr().err


def test_a_tiny_picture_does_not_stop_the_others(tmp_path):
    for size in (2, 90, 91):
        Image.new("RGB", (size, size)).save(tmp_path / f"{size}.png")
    given = [str(tmp_path), "--store", str(tmp_path / "store"), "--features"]
    assert cli(["extract", *given, "sharpness"]) == 0
    values = open_store(tmp_path / "store").execute("SELECT id FROM feature").fetchall()
    assert sorted(values) == [("90.png",), ("91.png",)]


def test_extract_starts_with_the_newest_photos(photos, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        FEATURES["exposure"], "load", lambda: lambda p: seen.append(p.id) or 1
    )
    extract(photos, open_store(tmp_path / "s"), ["exposure"], read_config(None))
    assert photos["day"][seen].is_monotonic_decreasing


def test_fit_deletes_a_model_that_no_longer_wins(library, store, tmp_path):
    out = tmp_path / "taste.json"
    out.write_text("old")
    given = [
        str(library[0] / "photos.tsv"),
        "--store",
        str(library[0] / "store.sqlite"),
    ]
    assert cli(["fit", *given, "--out", str(out)]) == 0
    assert not out.exists()
