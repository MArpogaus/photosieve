"""The features: one picture in, one value out."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from photosieve.features.dhash import dhash
from photosieve.features.exposure import exposure
from photosieve.features.faces import POINTS, Models, _alignment, faces
from photosieve.features.sharpness import sharpness
from photosieve.photos import VECTOR, Photo, read_faces


@pytest.fixture
def save(tmp_path):
    """Save a picture and return its photo."""

    def _save(img):
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.png"
        img.save(path)
        return Photo(1, "1", str(path))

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


def _found(*boxes):
    points = [30, 40, 70, 40, 50, 60, 35, 80, 65, 80]
    return np.array([[*box, *points, 0.9] for box in boxes], float).reshape(-1, 15)


def test_faces_are_cut_at_their_positions(save):
    img = Image.new("RGB", (1000, 500), "blue")
    img.paste("red", (100, 100, 200, 200))
    seen, readings = [], [(10.0, 0.3, 0.9), None]

    def read(cut):
        seen.append(cut)
        return readings[len(seen) - 1]

    boxes = _found([100, 100, 100, 100], [500, 250, 10, 10], [800, 0, 100, 100])
    models = Models(lambda pixels: boxes, read, lambda pixels, points: np.ones(VECTOR))
    table, vectors = read_faces(pd.Series({7: faces(save(img), models)}))
    np.testing.assert_allclose(table["x"], [0.1, 0.5, 0.8])
    np.testing.assert_allclose(table["height"], [0.2, 0.02, 0.2])
    np.testing.assert_allclose(table["yaw"], [10, np.nan, np.nan])
    np.testing.assert_allclose(table["smile"], [0.9, np.nan, np.nan], rtol=1e-6)
    assert np.isnan(vectors).all(axis=1).tolist() == [False, True, False]
    assert (seen[0][128, 128].tolist(), seen[0][2, 2].tolist()) == (
        [255, 0, 0],
        [0, 0, 255],
    )
    assert len(seen) == 2


def test_a_photo_without_a_face_has_an_empty_value(save, noise):
    models = Models(lambda pixels: _found(), lambda cut: pytest.fail("no face"), None)
    value = faces(save(noise), models)
    assert value.shape == (0,)
    assert read_faces(pd.Series({1: value, 2: None}))[0].empty


def test_a_large_photo_is_searched_at_the_model_size(save):
    sizes = []
    models = Models(lambda p: sizes.append(p.shape) or _found(), None, None)
    faces(save(Image.new("RGB", (2000, 1000))), models)
    assert sizes == [(512, 1024, 3)]


@pytest.mark.parametrize("degrees", [0, 30, 180])
def test_the_alignment_puts_turned_eyes_and_mouth_on_their_places(degrees):
    turn = 3 * np.exp(1j * np.radians(degrees))
    points = POINTS @ [1, 1j] * turn + (400 + 90j)
    points = np.c_[points.real, points.imag]
    moved = np.c_[points, np.ones(5)] @ _alignment(points).T
    np.testing.assert_allclose(moved, POINTS, atol=1e-6)
