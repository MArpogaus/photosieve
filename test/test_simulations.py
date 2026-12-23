"""Tests of the generator in simulations.py: the frozen-data contract."""

import hashlib
from collections import Counter

import simulations

from photosieve import data

V020 = {
    "manifest.tsv": "163866f6a4374db2d6979dfd0215614dbd5f92114ff97566b0fdd1af27aa8637",
    "truth.json": "0377a383cf7aa77d4da445db4271295f6cd50e8eea8d1ff5adc7a926eb8077b2",
}
TRIPS = {
    "manifest.tsv": "86f46ef827f06e53c3275fd8ca4fa47a1cf8fec98716595cadbf4dbfd82fe068",
    "truth.json": "ed551b266d7025d4bf407683df4830bb8cc0ee2a2fa7b9882611f6582b3cd7c8",
}


class TestWarmTaste:
    """The warm_taste generator."""

    def test_regenerates_bit_identically(self, library, tmp_path):
        """The same seed gives the same bytes."""
        lib, truth = library
        again = simulations.warm_taste(tmp_path, seed=truth["seed"])
        assert again == truth
        for name in ("manifest.tsv", "truth.json"):
            assert (tmp_path / name).read_bytes() == (lib / name).read_bytes()

    def test_matches_v020(self, tmp_path):
        """Without trips the output is that of v0.2.0 plus 3 constant columns."""
        simulations.warm_taste(tmp_path, seed=0, years=(2023,), moments_per_year=5)
        for name, digest in V020.items():
            assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest

    def test_trips_keep_their_bytes(self, tmp_path):
        """Trips, positions and missing previews keep their bytes."""
        simulations.warm_taste(
            tmp_path, seed=3, years=(2022, 2023), moments_per_year=6,
            trips_per_year=2, missing_share=0.2, gps_share=0.5,
        )  # fmt: skip
        for name, digest in TRIPS.items():
            assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest

    def test_one_favorite_per_liked_moment(self, library):
        """Each liked moment has one favorite, other moments none."""
        lib, truth = library
        manifest = data.read_manifest(lib / "manifest.tsv")
        favorites = manifest.loc[manifest["favorite"], "fileid"]
        per_moment = Counter(truth["moment_of"][str(i)] for i in favorites)
        assert set(per_moment) == set(truth["liked_moments"])
        assert set(per_moment.values()) == {1}

    def test_trips_leave_the_other_photos(self, tmp_path):
        """Planted trips add photos; the photos drawn without them stay."""
        kw = {"seed": 2, "years": (2023,), "moments_per_year": 20}
        plain = simulations.warm_taste(tmp_path / "plain", **kw)
        trips = simulations.warm_taste(tmp_path / "trips", trips_per_year=2, **kw)
        a = data.read_manifest(tmp_path / "plain" / "manifest.tsv")
        b = data.read_manifest(tmp_path / "trips" / "manifest.tsv")
        cols = ["fileid", "etag", "epoch", "favorite", "preview"]
        assert len(b) > len(a)
        assert b[cols].head(len(a)).equals(a[cols])
        liked = plain["liked_moments"]
        assert trips["liked_moments"][: len(liked)] == liked
        assert b["lat"].notna().mean() > 0.85
