"""Tests of photosieve.features."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from photosieve import data, features

_MISSING = "0/0/0/0/0/0/0/9/1024-768.jpg"


def _texture(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (96, 128, 3), dtype=np.uint8))


class TestDhash:
    """Difference hash and Hamming distance."""

    def test_same_image_same_hash(self):
        """Equal images give equal hashes."""
        assert features.dhash(_texture()) == features.dhash(_texture())

    def test_hamming(self):
        """Distance 0 to itself, large to noise, 64 for all bits."""
        a = np.array([features.dhash(_texture(0))], np.uint64)
        b = np.array([features.dhash(_texture(1))], np.uint64)
        ones = np.array([2**64 - 1], np.uint64)
        assert features.hamming(a, a)[0] == 0
        assert features.hamming(a, b)[0] > 10
        assert features.hamming(ones, np.zeros(1, np.uint64))[0] == 64


class TestQuality:
    """Sharpness and exposure features."""

    def test_blur_lowers_sharpness(self):
        """A blurred copy is less sharp."""
        img = _texture()
        blurred = img.filter(ImageFilter.GaussianBlur(3))
        assert (
            features.quality(blurred)["sharpness"]
            < features.quality(img)["sharpness"] - 1
        )

    def test_exposure(self):
        """A black image is all dark and colorless."""
        black = Image.new("RGB", (64, 48))
        q = features.quality(black)
        assert q["dark"] == 1.0
        assert q["bright"] == 0.0
        assert q["colorfulness"] == 0.0

    @pytest.mark.parametrize(("tried", "ok"), [(0, 0), (10, 10), (10, 5)])
    def test_half_unreadable_passes(self, tried, ok):
        """Up to half of the tried previews may be unreadable."""
        features.check_unreadable(tried, ok)

    def test_unreadable_previews_fail(self):
        """A wrong preview mount must fail, not give an empty year."""
        with pytest.raises(RuntimeError, match="4 of 10 previews readable; is the"):
            features.check_unreadable(10, 4)


class TestEmbedders:
    """Embedders and their factory."""

    def test_thumb_is_normalized(self):
        """Thumb embeddings are unit rows of 192 floats."""
        emb = features.ThumbEmbedder()([_texture(0), _texture(1)])
        assert emb.shape == (2, 192)
        assert emb.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1, rtol=1e-6)

    def test_batch_without_previews(self, tmp_path):
        """A batch without readable previews gives no rows of the embedder's width."""
        files = pd.DataFrame({"fileid": [1, 2], "preview": ["", _MISSING]})
        table, emb = features.compute(files, tmp_path, features.ThumbEmbedder())
        assert table.empty
        assert list(table.columns) == ["fileid", "dhash", *features.QUALITY_COLUMNS]
        assert emb.shape == (0, 192)

    def test_siglip_checks_sha256(self, tmp_path):
        """Weights with another hash are refused."""
        weights = tmp_path / "w.safetensors"
        weights.write_bytes(b"not the model")
        with pytest.raises(ValueError, match="sha256"):
            features.SiglipEmbedder(weights, "0" * 64)

    def test_unknown_embedder(self):
        """An unknown embedder name fails."""
        with pytest.raises(ValueError, match="unknown"):
            features.make_embedder("clip", None, "")

    @pytest.mark.slow
    def test_siglip_forward(self, tmp_path):
        """Random weights in the timm layout load strictly and give 768 dims."""
        import timm
        from safetensors.torch import save_file

        model = timm.create_model(features.SIGLIP_ARCH, pretrained=False, num_classes=0)
        weights = tmp_path / "w.safetensors"
        save_file(model.state_dict(), weights)
        embedder = features.SiglipEmbedder(weights, features.file_sha256(weights))
        emb = embedder([_texture(0), _texture(1).resize((300, 200))])
        assert emb.shape == (2, 768)
        assert embedder.dim == 768
        np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1, rtol=1e-5)


def test_compute_skips_unreadable_previews(library):
    """Each readable preview gets its quality and embedding, in list order."""
    lib, _ = library
    manifest = data.read_manifest(lib / "manifest.tsv")
    files = manifest[manifest["preview"] != ""].head(5)[["fileid", "preview"]]
    files = files.reset_index(drop=True)
    files.loc[1, "preview"] = _MISSING
    root, embedder = lib / "previews", features.ThumbEmbedder()
    table, emb = features.compute(files, root, embedder)
    readable = files.drop(index=1)
    assert table["fileid"].tolist() == readable["fileid"].tolist()
    for row, rel in enumerate(readable["preview"]):
        small = data.load_preview(root, rel, embedder.decode_size)
        large = data.load_preview(root, rel, features.QUALITY_SIZE)
        np.testing.assert_array_equal(emb[row], embedder([small])[0])
        want = features.quality(large)
        assert {c: table[c].iloc[row] for c in want} == want


def test_compute_needs_both_sizes(library, monkeypatch):
    """A preview that reads for the embedding but not for quality has no row."""
    lib, _ = library
    manifest = data.read_manifest(lib / "manifest.tsv")
    files = manifest[manifest["preview"] != ""].head(3)[["fileid", "preview"]]
    broken, real = files["preview"].iloc[0], features.load_preview

    def load(root, rel, size):
        if rel == broken and size == features.QUALITY_SIZE:
            raise OSError("cut off")
        return real(root, rel, size)

    monkeypatch.setattr(features, "load_preview", load)
    table, emb = features.compute(files, lib / "previews", features.ThumbEmbedder())
    assert table["fileid"].tolist() == files["fileid"].iloc[1:].tolist()
    assert len(emb) == 2


def test_progress_printer_throttles_and_estimates(capsys):
    """Lines come every 30 s and at the end, with rate and minutes left."""
    times = iter([0, 10, 30, 50, 55])
    report = features.progress_printer("index", clock=lambda: next(times))
    report(100, 7800)
    report(600, 7800)
    report(700, 7800)
    report(7800, 7800)
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "index: 600/7800 photos, 20.0/s, about 6 min left",
        "index: 7800/7800 photos, 141.8/s, about 0 min left",
    ]
