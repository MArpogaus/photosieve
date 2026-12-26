# %% Description
"""Faces: how closed the eyes are and how much each face smiles.

The model misses small faces in a whole photo. So it gets each face as a cut-out
at the position that the photo table gives.
"""

# %% Imports
import atexit
import json
from collections.abc import Callable

import numpy as np
from PIL import Image

from photosieve.photos import Photo, read_image

# %% Globals
VERSION = 1
INPUTS = ("version", "faces")
SIZE = 1024
CROP = 256
MARGIN = 0.5
MIN_PIXELS = 24
BLINK = ("eyeBlinkLeft", "eyeBlinkRight")
SMILE = ("mouthSmileLeft", "mouthSmileRight")


# %% Private helpers
def _cut(img: Image.Image, box: list[float]) -> Image.Image | None:
    x, y, w, h = np.array(box) * [img.width, img.height, img.width, img.height]
    if min(w, h) < MIN_PIXELS:
        return None
    side = max(w, h) * (0.5 + MARGIN)
    middle = np.array([x + w / 2, y + h / 2])
    corners = np.r_[middle - side, middle + side].round().astype(int)
    return img.crop(tuple(corners.tolist())).resize((CROP, CROP))


# %% Public functions
def load(model: str) -> Callable[[Photo], list]:
    """Return the extractor with a MediaPipe face landmarker file."""
    import mediapipe
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model),
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    atexit.register(landmarker.close)

    def scores(face: Image.Image) -> dict[str, float] | None:
        image = mediapipe.Image(mediapipe.ImageFormat.SRGB, np.array(face))
        found = landmarker.detect(image).face_blendshapes
        return {s.category_name: s.score for s in found[0]} if found else None

    return lambda photo: faces(photo, scores)


def faces(
    photo: Photo, scores: Callable[[Image.Image], dict[str, float] | None]
) -> list:
    """Return ``[blink, smile]`` per face position, None for an unreadable face."""
    boxes = json.loads(photo.faces or "[]")
    if not boxes:
        return []
    img = read_image(photo.path, SIZE)
    cuts = [_cut(img, box) for box in boxes]
    found = [scores(cut) if cut else None for cut in cuts]
    return [
        f
        and [round(float(np.mean([f[k] for k in keys])), 3) for keys in (BLINK, SMILE)]
        for f in found
    ]
