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


class TestSplitYear:
    """The per-year files of the split step."""

    def test_row_order_gives_same_bytes(self, library, tmp_path):
        """Reordered manifest rows must not rerun the expensive steps (S5)."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][0]
        data.split_year(manifest, year, tmp_path / "a")
        data.split_year(manifest.iloc[::-1], year, tmp_path / "b")
        for name in (".list.tsv", ".meta.feather", ".labels.tsv"):
            a = (tmp_path / "a" / f"{year}{name}").read_bytes()
            assert a == (tmp_path / "b" / f"{year}{name}").read_bytes()

    def test_labels_hold_both_flags(self, library, tmp_path):
        """The labels hold the favorites and the feed favorites, by fileid."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][0]
        rows = manifest[manifest["year"] == year]
        liked = rows.loc[rows["favorite"], "fileid"].to_numpy()
        manifest.loc[manifest["fileid"] == liked[1], "feed_favorite"] = True
        data.split_year(manifest, year, tmp_path)
        labels = pd.read_csv(tmp_path / f"{year}.labels.tsv", sep="\t")
        assert list(labels.columns) == ["fileid", "favorite", "feed_favorite"]
        assert labels["fileid"].tolist() == sorted(rows["fileid"])
        assert labels.loc[labels["favorite"] == 1, "fileid"].tolist() == sorted(liked)
        assert labels.loc[labels["feed_favorite"] == 1, "fileid"].tolist() == [liked[1]]

    def test_only_the_year(self, library, tmp_path):
        """The list holds the photos of the year, sorted by fileid."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][1]
        n = data.split_year(manifest, year, tmp_path)
        files = data.read_list(tmp_path / f"{year}.list.tsv")
        assert n == len(files) == int((manifest["year"] == year).sum())
        assert files["fileid"].is_monotonic_increasing

    def test_window_keeps_the_days(self, library, tmp_path):
        """A window keeps the photos of its days, both ends included."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        year = truth["years"][1]
        days = manifest.loc[manifest["year"] == year, "datetaken"].dt.strftime(
            "%Y-%m-%d"
        )
        first, last = sorted(days.unique())[1:3]
        n = data.split_year(manifest, year, tmp_path, (first, last))
        assert n == int(((days >= first) & (days <= last)).sum()) > 0
        meta = pd.read_feather(tmp_path / f"{year}.meta.feather")
        kept = meta["datetaken"].dt.strftime("%Y-%m-%d")
        assert kept.min() == first
        assert kept.max() == last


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
