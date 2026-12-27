"""The photo table: names, dates, positions and defaults."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import ExifTags, Image

from photosieve.photos import read_image, read_photos


def _table(tmp_path, text):
    path = tmp_path / "photos.tsv"
    path.write_text(text)
    return read_photos(path)


@pytest.mark.parametrize(
    ("name", "day"),
    [
        ("IMG-20191224-WA0003.jpg", "2019-12-24"),
        ("2020-01-02 10.11.12.jpg", "2020-01-02"),
        ("PXL_20210305_101112345.jpg", "2021-03-05"),
        ("IMG_1234.jpg", None),
        ("20191332.jpg", None),
        ("20190231.jpg", None),
        ("120191224123.jpg", None),
    ],
)
def test_name_gives_the_day_without_a_time(tmp_path, name, day):
    photos = _table(tmp_path, f"path\tname\na.jpg\t{name}\n")
    assert photos["taken"].isna().all()
    assert photos["day"].iloc[0] == pd.Timestamp(day) or day is None
    assert photos["day"].isna().iloc[0] == (day is None)


def test_time_wins_over_the_name(tmp_path):
    photos = _table(
        tmp_path, "path\ttaken\nIMG-20191224-WA0003.jpg\t2018-05-06 07:08:09\n"
    )
    assert photos["day"].iloc[0] == pd.Timestamp("2018-05-06")


def test_table_needs_only_the_path(tmp_path):
    photos = _table(tmp_path, "path\textra\nsub/a.jpg\t1\n")
    row = photos.iloc[0]
    assert row["path"] == str(tmp_path / "sub/a.jpg")
    assert row["own"]
    assert not row["liked"]
    assert "extra" not in photos


@pytest.mark.parametrize(
    "text",
    [
        "id\n1\n",
        "path\tid\na.jpg\t1\nb.jpg\t1\n",
        "path\town\na.jpg\tyes\n",
        "path\ttaken\na.jpg\tlast week\n",
        "path\tlat\na.jpg\tnorth\n",
        "path\tlat\n",
    ],
)
def test_wrong_table_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match=r"\w"):
        _table(tmp_path, text)


def test_folder_reads_exif(tmp_path):
    img = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = (
        "2020:07:08 09:10:11"
    )
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    gps[ExifTags.GPS.GPSLatitudeRef], gps[ExifTags.GPS.GPSLatitude] = "S", (10, 30, 0)
    gps[ExifTags.GPS.GPSLongitudeRef], gps[ExifTags.GPS.GPSLongitude] = "E", (20, 0, 36)
    img.save(tmp_path / "a.jpg", exif=exif)
    img.save(tmp_path / "b.png")
    (tmp_path / "note.txt").write_text("no photo")
    photos = read_photos(tmp_path)
    assert len(photos) == 2
    first = photos.iloc[0]
    assert first["taken"] == pd.Timestamp("2020-07-08 09:10:11")
    assert (first["lat"], first["lon"]) == (-10.5, 20.01)
    assert pd.isna(photos["taken"].iloc[1])
    assert read_image(first["path"], 512).size == (20, 40)
    assert (first["width"], first["height"]) == (20, 40)
    assert list(photos.index) == ["a.jpg", "b.png"]


def test_a_broken_exif_time_is_unknown(tmp_path):
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = (
        "0000:00:00 00:00:00"
    )
    Image.new("RGB", (40, 20)).save(tmp_path / "a.jpg", exif=exif)
    (tmp_path / "broken.jpg").write_text("no picture")
    assert read_photos(tmp_path)["taken"].isna().all()


def test_a_strange_exif_position_stops_nothing(tmp_path):
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.GPSInfo)[ExifTags.GPS.GPSLatitude] = (1, 2)
    Image.new("RGB", (40, 20)).save(tmp_path / "a.jpg", exif=exif)
    assert read_photos(tmp_path)["lat"].isna().all()


def test_the_id_does_not_depend_on_the_folder_of_the_command(tmp_path, monkeypatch):
    first = _table(tmp_path, "path\nsub/a.jpg\n")
    monkeypatch.chdir(tmp_path)
    assert (
        list(first.index)
        == list(read_photos(Path("photos.tsv")).index)
        == ["sub/a.jpg"]
    )
