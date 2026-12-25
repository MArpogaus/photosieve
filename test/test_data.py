"""Tests of photosieve.data."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from photosieve import data


def _rel(fileid: int, name: str = "1024-768.jpg") -> str:
    digest = hashlib.md5(str(fileid).encode()).hexdigest()[:7]
    return "/".join([*digest, str(fileid), name])


ROW = [
    "5", "e1", "2024", "2024-05-01 12:00:00", "1714557600", "4000", "3000",
    "", "", "f", _rel(5), "0", "0", "", "t", "f", "", "[]",
]  # fmt: skip


def _write(path, rows):
    path.write_text("".join("\t".join(r) + "\n" for r in rows))
    return path


class TestReadManifest:
    """Parsing and validation of the export TSV."""

    def test_parses_types(self, tmp_path):
        """Fields get their types; ``t`` is a favorite, ``f`` a shared photo."""
        row = list(ROW)
        row[7:10] = ["47.5", "8.25", "t"]
        row[13:] = ["São Miguel", "f", "t", "Portugal", '["Ada"]']
        other = [_rel(6) if v == _rel(5) else v for v in ROW]
        other[0] = "6"
        df = data.read_manifest(_write(tmp_path / "m.tsv", [row, other]))
        assert df.loc[0, "fileid"] == 5
        assert df.loc[0, "favorite"]
        assert not df.loc[0, "own"]
        assert df["feed_favorite"].tolist() == [True, False]
        assert df.loc[0, "lat"] == 47.5
        assert df.loc[0, "place"] == "São Miguel"
        assert df["country"].tolist() == ["Portugal", ""]
        assert df["people"].tolist() == ['["Ada"]', "[]"]
        assert df.loc[0, "datetaken"] == pd.Timestamp("2024-05-01 12:00:00")

    def test_missing_values(self, tmp_path):
        """Empty fields become NaN or an empty preview."""
        row = list(ROW)
        row[10] = ""
        df = data.read_manifest(_write(tmp_path / "m.tsv", [row]))
        assert np.isnan(df.loc[0, "lat"])
        assert df.loc[0, "preview"] == ""
        assert df.loc[0, "place"] == ""

    def test_rejects_wrong_columns(self, tmp_path):
        """A row with a missing column fails."""
        with pytest.raises(ValueError, match="columns"):
            data.read_manifest(_write(tmp_path / "m.tsv", [ROW[:-1]]))

    def test_rejects_duplicate_fileid(self, tmp_path):
        """A repeated fileid fails."""
        with pytest.raises(ValueError, match="repeats"):
            data.read_manifest(_write(tmp_path / "m.tsv", [ROW, ROW]))

    @pytest.mark.parametrize(
        ("column", "name"), [(9, "favorite"), (14, "own"), (15, "feed_favorite")]
    )
    def test_rejects_bad_flag(self, tmp_path, column, name):
        """A favorite or an own flag other than t or f fails."""
        row = list(ROW)
        row[column] = "yes"
        with pytest.raises(ValueError, match=f"bad {name} value"):
            data.read_manifest(_write(tmp_path / "m.tsv", [row]))

    @pytest.mark.parametrize(
        "preview",
        [_rel(6), "../../etc/passwd", _rel(5, "1024-768.txt"), "/" + _rel(5)],
    )
    def test_rejects_foreign_preview(self, tmp_path, preview):
        """A preview path of another file or outside the root fails."""
        row = list(ROW)
        row[10] = preview
        with pytest.raises(ValueError, match="preview"):
            data.read_manifest(_write(tmp_path / "m.tsv", [row]))

    def test_an_empty_export_has_no_photos(self, tmp_path):
        """The export of a user without photos gives no row and each column."""
        df = data.read_manifest(_write(tmp_path / "m.tsv", []))
        assert len(df) == 0
        assert list(df.columns) == list(data.MANIFEST_COLUMNS)


class TestYearRows:
    """The rows of one year."""

    def test_only_the_year(self, library):
        """The rows are those of the year."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][1]
        rows = data.year_rows(manifest, year)
        assert len(rows) == int((manifest["year"] == year).sum()) > 0
        assert set(rows["year"]) == {year}

    def test_window_keeps_the_days(self, library):
        """A window keeps the photos of its days, both ends included."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][1]
        days = manifest.loc[manifest["year"] == year, "datetaken"].dt.strftime(
            "%Y-%m-%d"
        )
        first, last = sorted(days.unique())[1:3]
        rows = data.year_rows(manifest, year, (first, last))
        assert len(rows) == int(((days >= first) & (days <= last)).sum()) > 0
        kept = rows["datetaken"].dt.strftime("%Y-%m-%d")
        assert (kept.min(), kept.max()) == (first, last)


class TestLoadPreview:
    """Opening previews."""

    def test_rejects_traversal(self, tmp_path):
        """A relative path out of the preview root fails."""
        with pytest.raises(ValueError, match="not a preview path"):
            data.load_preview(tmp_path, "../x.jpg", 64)


class TestYearData:
    """The years of the synthetic library."""

    def test_rows_sorted_by_time(self, years):
        """Rows are in time order and all arrays align."""
        for y in years.values():
            assert np.all(np.diff(y.meta["epoch"].to_numpy()) >= 0)
            assert len(y.emb) == len(y.meta) == len(y.favorite)

    def test_missing_previews_are_listed(self, years, library):
        """Photos without a preview are reported as missing."""
        lib, _ = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        no_preview = set(manifest.loc[manifest["preview"] == "", "fileid"])
        missing = {int(i) for y in years.values() for i in y.missing}
        assert no_preview
        assert missing == no_preview
