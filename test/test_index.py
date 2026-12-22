"""Tests of photosieve.index: one row per photo, current rows, batches, import."""

import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from conftest import MODEL, old_cache

from photosieve import data, features, index

MISSING = "0/0/0/0/0/0/0/9/1024-768.jpg"


class Counting(features.ThumbEmbedder):
    """Thumb embedder that counts the images it embeds."""

    def __init__(self):
        self.seen = 0

    def __call__(self, images):
        """Embed images and count them."""
        self.seen += len(images)
        return super().__call__(images)


@pytest.fixture
def lib(library, tmp_path):
    """Return the files of two years, the preview root, the manifest and a state."""
    lib_, truth = library
    manifest = data.read_manifest(lib_ / "manifest.tsv")
    rows = manifest[manifest["year"].isin(truth["years"][:2])]
    files = rows[index.KEYS].sort_values("fileid").reset_index(drop=True)
    return files, lib_ / "previews", manifest, tmp_path / "state"


def _update(state, files, root, model=MODEL, stop=lambda: False):
    state.mkdir(exist_ok=True)
    embedder = Counting()
    with closing(index.connect(state, write=True)) as con:
        left = index.update(con, files, root, model, lambda: embedder, stop)
    return embedder.seen, left


def _rows(state):
    with closing(index.connect(state)) as con:
        return pd.read_sql_query("SELECT * FROM photo ORDER BY fileid", con)


def _previews(files):
    return int((files["preview"] != "").sum())


def _status(state, files, model=MODEL):
    with closing(index.connect(state)) as con:
        return index.status(con, files, model)


class TestUpdate:
    """The target index computes only photos without a current row."""

    def test_second_run_computes_nothing(self, lib, capsys):
        """The first run indexes every preview, the second none."""
        files, root, _, state = lib
        assert _update(state, files, root) == (_previews(files), 0)
        first = _rows(state)
        capsys.readouterr()
        assert _update(state, files, root) == (0, 0)
        out = capsys.readouterr().out
        n = len(files)
        assert f"index: {n} photos, {_previews(files)} indexed, 0 to index" in out
        pd.testing.assert_frame_equal(_rows(state), first)
        assert len(first) == _previews(files)

    def test_the_file_is_in_wal_mode(self, lib):
        """The index keeps its WAL mode for every later connection."""
        files, root, _, state = lib
        _update(state, files, root)
        with closing(sqlite3.connect(state / index.FILE)) as con:
            assert con.execute("PRAGMA journal_mode").fetchone() == ("wal",)

    @pytest.mark.parametrize("key", ["etag", "preview"])
    def test_changed_key_replaces_the_row(self, lib, key):
        """A new etag or preview path replaces the row; the others stay."""
        files, root, _, state = lib
        _update(state, files, root)
        rows = files.index[files["preview"] != ""]
        changed = files.copy()
        new = "changed" if key == "etag" else files.loc[rows[1], "preview"]
        changed.loc[rows[0], key] = new
        assert _update(state, changed, root) == (1, 0)
        stored = _rows(state).set_index("fileid")
        assert stored.loc[files.loc[rows[0], "fileid"], key] == new
        assert len(stored) == _previews(files)

    @pytest.mark.parametrize(
        "model", [index.Model("x", MODEL.version), index.Model(MODEL.sha256, 2)]
    )
    def test_other_model_replaces_every_row(self, lib, model):
        """Another model hash or features version makes every row stale."""
        files, root, _, state = lib
        _update(state, files, root)
        assert _update(state, files, root, model) == (_previews(files), 0)
        assert set(_rows(state)["model_sha256"]) == {model.sha256}

    def test_unreadable_preview_is_tried_again(self, lib, tmp_path):
        """A broken preview gets a row without features and a retry next run."""
        files, root, _, state = lib
        own = tmp_path / "previews"
        shutil.copytree(root, own)
        broken = files.copy()
        row = broken.index[broken["preview"] != ""][0]
        broken.loc[row, "preview"] = MISSING
        _update(state, broken, own)
        stored = _rows(state).set_index("fileid").loc[broken.loc[row, "fileid"]]
        assert stored["embedding"] is None
        assert _status(state, broken)[row] == index.UNREADABLE
        (own / MISSING).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(own / files.loc[row, "preview"], own / MISSING)
        assert _update(state, broken, own) == (1, 0)
        assert _status(state, broken)[row] == index.READY

    def test_wrong_preview_root_fails_and_heals(self, lib, tmp_path):
        """A wrong mount fails the run; the right one indexes every photo."""
        files, root, _, state = lib
        with pytest.raises(RuntimeError, match="is the preview root mounted"):
            _update(state, files, tmp_path / "nothing")
        assert _update(state, files, root) == (_previews(files), 0)
        assert set(_status(state, files)[files["preview"] != ""]) == {index.READY}

    def test_stop_keeps_whole_batches(self, lib, monkeypatch):
        """A stop before the third batch keeps two batches; the next run goes on."""
        files, root, _, state = lib
        monkeypatch.setattr(index, "BATCH_SIZE", 4)
        asked = []

        def stop():
            asked.append(1)
            return len(asked) > 2

        seen, left = _update(state, files, root, stop=stop)
        assert (seen, left) == (8, _previews(files) - 8)
        assert len(_rows(state)) == 8
        assert _update(state, files, root) == (_previews(files) - 8, 0)

    def test_photos_without_preview_get_no_row(self, lib):
        """A photo without a preview path is not indexed and needs no row."""
        files, root, _, state = lib
        assert (files["preview"] == "").any()
        _update(state, files, root)
        blank = files.loc[files["preview"] == "", "fileid"]
        assert not set(blank) & set(_rows(state)["fileid"])


class TestConnect:
    """Readers never write the index."""

    def test_missing_file_reads_as_empty(self, tmp_path):
        """A reader of a state without an index sees no rows and creates no file."""
        with closing(index.connect(tmp_path)) as con:
            assert con.execute("SELECT count(*) FROM photo").fetchone() == (0,)
        assert not (tmp_path / index.FILE).exists()

    def test_reader_cannot_write(self, lib):
        """The default connection is read-only."""
        files, root, _, state = lib
        _update(state, files, root)
        with (
            closing(index.connect(state)) as con,
            pytest.raises(sqlite3.OperationalError, match="readonly"),
        ):
            con.execute("DELETE FROM photo")

    def test_dhash_keeps_all_64_bits(self, tmp_path):
        """A hash above 2**63 comes back as the same unsigned value."""
        files = pd.DataFrame({"fileid": [7], "etag": ["e"], "preview": ["p"]})
        table = pd.DataFrame({"fileid": [7], "dhash": [2**64 - 1]}).assign(
            **dict.fromkeys(features.QUALITY_COLUMNS, 0.5)
        )
        table = table.astype({"dhash": "uint64"})
        emb = np.ones((1, 3), np.float32)
        with closing(index.connect(tmp_path, write=True)) as con:
            index.store(con, files, MODEL, table, emb)
            got, vectors = index._features(con, [7])
        assert got["dhash"].tolist() == [2**64 - 1]
        np.testing.assert_array_equal(vectors, emb)


def _split(state, manifest, year, window=None):
    data.split_year(manifest, year, state / "split", window)


class TestLoadYear:
    """Year targets read the split files and the index."""

    def test_photo_without_row_fails(self, lib):
        """A photo with a preview but no row stops the load and is counted."""
        files, root, manifest, state = lib
        year = int(
            manifest.loc[manifest["fileid"] == files["fileid"][0], "year"].iloc[0]
        )
        _split(state, manifest, year)
        _update(state, files.iloc[1:], root)
        assert index.unindexed(state, year, MODEL) == 1
        with pytest.raises(ValueError, match=f"1 photos of {year} have no index row"):
            index.load_year(state, year, MODEL)

    def test_partial_load_counts_a_photo_without_row_as_missing(self, lib):
        """With partial, a photo without a row is missing and the rest loads."""
        files, root, manifest, state = lib
        fileid = files["fileid"][0]
        year = int(manifest.loc[manifest["fileid"] == fileid, "year"].iloc[0])
        _split(state, manifest, year)
        _update(state, files.iloc[1:], root)
        loaded = index.load_year(state, year, MODEL, partial=True)
        assert fileid in loaded.missing
        assert fileid not in loaded.fileid
        assert len(loaded.fileid) > 0

    def test_unreadable_photo_is_missing(self, lib):
        """A photo whose preview could not be read is listed as missing."""
        files, root, manifest, state = lib
        year = int(manifest["year"][manifest["fileid"] == files["fileid"][0]].iloc[0])
        broken = files.copy()
        row = broken.index[(broken["preview"] != "")][0]
        fileid = broken.loc[row, "fileid"]
        broken.loc[row, "preview"] = MISSING
        _update(state, broken, root)
        edited = manifest.copy()
        edited.loc[edited["fileid"] == fileid, "preview"] = MISSING
        _split(state, edited, year)
        loaded = index.load_year(state, year, MODEL)
        assert fileid in loaded.missing
        assert fileid not in loaded.fileid
        assert index.unindexed(state, year, MODEL) == 0

    def test_year_without_features_keeps_the_width(self, lib):
        """A year without any preview loads embeddings of the index width."""
        files, root, manifest, state = lib
        _update(state, files, root)
        year = int(manifest["year"][manifest["fileid"] == files["fileid"][0]].iloc[0])
        blank = manifest.assign(preview="")
        _split(state, blank, year)
        loaded = index.load_year(state, year, MODEL)
        assert loaded.emb.shape == (0, features.ThumbEmbedder.dim)
        assert len(loaded.missing) == int((manifest["year"] == year).sum())

    def test_moved_photo_keeps_its_row(self, lib):
        """A photo whose date moves to another year needs no new row."""
        files, root, manifest, state = lib
        _update(state, files, root)
        years = sorted(manifest.loc[manifest["fileid"].isin(files["fileid"]), "year"])
        first, second = years[0], years[-1]
        moved = manifest[(manifest["year"] == first) & (manifest["preview"] != "")]
        fileid = moved["fileid"].iloc[0]
        edited = manifest.copy()
        target = edited["fileid"] == fileid
        edited.loc[target, "year"] = second
        edited.loc[target, "datetaken"] = edited.loc[target, "datetaken"].map(
            lambda t: t.replace(year=second)
        )
        _split(state, edited, second)
        assert index.unindexed(state, second, MODEL) == 0
        assert fileid in index.load_year(state, second, MODEL).fileid

    def test_window_loads_only_its_rows(self, lib):
        """The index holds the whole year; a windowed split loads the window only."""
        files, root, manifest, state = lib
        _update(state, files, root)
        year = int(manifest["year"][manifest["fileid"] == files["fileid"][0]].iloc[0])
        days = manifest.loc[manifest["year"] == year, "datetaken"]
        first, last = sorted(days.dt.strftime("%Y-%m-%d").unique())[1:3]
        _split(state, manifest, year, (first, last))
        windowed = data.read_list(state / "split" / f"{year}.list.tsv")
        loaded = index.load_year(state, year, MODEL)
        want = set(windowed.loc[windowed["preview"] != "", "fileid"])
        assert 0 < len(want) < len(days)
        assert set(loaded.fileid) == want


def _import(state, manifest):
    state.mkdir(exist_ok=True)
    with closing(index.connect(state, write=True)) as con:
        return index.import_npz(con, state, manifest, MODEL)


class TestImportNpz:
    """The one-off move of the old cache files into the index."""

    @pytest.fixture
    def old(self, lib, tmp_path):
        """Return a state with the old cache files of two years and the source rows."""
        files, root, manifest, _ = lib
        source = tmp_path / "source"
        _update(source, files, root)
        state = tmp_path / "old"
        for year, part in manifest[manifest["fileid"].isin(files["fileid"])].groupby(
            "year"
        ):
            old_cache(source, state, year, part[index.KEYS])
        return state, manifest, _rows(source)

    def test_rows_move_unchanged(self, old, capsys):
        """Every row lands in the index as the index itself would write it."""
        state, manifest, want = old
        assert _import(state, manifest) == len(want)
        pd.testing.assert_frame_equal(_rows(state), want)
        assert "import-npz" in capsys.readouterr().out
        assert (state / "embed").exists()

    def test_second_import_writes_nothing(self, old):
        """Rows that the index already holds with features stay."""
        state, manifest, _ = old
        _import(state, manifest)
        assert _import(state, manifest) == 0

    def test_stale_rows_stay_out(self, old):
        """A row whose etag the manifest no longer lists is not moved."""
        state, manifest, want = old
        edited = manifest.copy()
        edited.loc[edited["fileid"] == want["fileid"][0], "etag"] = "changed"
        assert _import(state, edited) == len(want) - 1
        assert want["fileid"][0] not in set(_rows(state)["fileid"])

    @pytest.mark.parametrize("damage", ["model", "version", "npz", "feather"])
    def test_foreign_or_broken_files_are_skipped(self, old, capsys, damage):
        """Other versions and unreadable files skip their year with a line."""
        state, manifest, want = old
        year = min(p.stem for p in (state / "embed").glob("*.npz"))
        npz, feather = (
            state / "embed" / f"{year}.npz",
            state / "quality" / f"{year}.feather",
        )
        if damage == "npz":
            npz.write_bytes(b"not a cache file")
        elif damage == "feather":
            feather.unlink()
        else:
            path = feather if damage == "version" else npz
            if damage == "version":
                pd.read_feather(path).assign(features_version=2).to_feather(path)
            else:
                with np.load(path) as old_npz:
                    values = {k: old_npz[k] for k in old_npz.files}
                np.savez(path, **{**values, "model_sha256": np.str_("x")})
        moved = _import(state, manifest)
        assert 0 < moved < len(want)
        assert f"skip {year}" in capsys.readouterr().err
