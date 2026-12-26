"""The features: one picture in, one value out."""

import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from photosieve.features.dhash import dhash
from photosieve.features.exposure import exposure
from photosieve.features.faces import faces
from photosieve.features.sharpness import sharpness
from photosieve.photos import Photo


@pytest.fixture
def save(tmp_path):
    """Save a picture and return its photo."""

    def _save(img, positions=""):
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.png"
        img.save(path)
        return Photo(1, "1", str(path), positions)

    return _save


@pytest.fixture
def noise():
    """A picture with detail."""
    pixels = np.random.default_rng(0).integers(40, 200, (600, 800, 3), np.uint8)
    return Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(3))


def test_blur_lowers_the_sharpness(save, noise):
    assert sharpness(save(noise)) > sharpness(
        save(noise.filter(ImageFilter.BoxBlur(6)))
    )


@pytest.mark.parametrize(("color", "share"), [("black", 0), ("white", 0), ("gray", 1)])
def test_exposure_counts_clipped_pixels(save, color, share):
    assert exposure(save(Image.new("RGB", (60, 40), color))) == share


def test_a_smaller_copy_keeps_the_hash(save, noise):
    pair = [dhash(save(img)) for img in (noise, noise.resize((400, 300)))]
    bits = np.array(pair, np.int64).view(np.uint64)
    assert np.bitwise_count(bits[0] ^ bits[1]) <= 4
    assert dhash(save(noise.rotate(180))) != pair[0]


def test_faces_are_cut_at_their_positions(save):
    img = Image.new("RGB", (1000, 500), "blue")
    img.paste("red", (100, 100, 200, 200))
    boxes = json.dumps(
        [[0.1, 0.2, 0.1, 0.2], [0.5, 0.5, 0.01, 0.02], [0.8, 0, 0.1, 0.2]]
    )
    seen = []

    def scores(cut):
        seen.append(np.asarray(cut))
        if len(seen) == 2:
            return None
        blink = {"eyeBlinkLeft": 0.2, "eyeBlinkRight": 0.4}
        return {**blink, "mouthSmileLeft": 0.8, "mouthSmileRight": 1.0}

    assert faces(save(img, boxes), scores) == [[0.3, 0.9], None, None]
    middle, corner = seen[0][128, 128], seen[0][2, 2]
    assert middle.tolist() == [255, 0, 0]
    assert corner.tolist() == [0, 0, 255]
    assert len(seen) == 2


def test_no_position_gives_no_face(save, noise):
    assert faces(save(noise), lambda cut: pytest.fail("no face to read")) == []
