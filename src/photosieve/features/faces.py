# %% Description
"""Faces: where they are, where they look, the eyes, the smile and who it is.

YuNet finds the faces in the whole photo. The other two models see one cut-out per
face, because they miss small faces in a whole photo.
"""

# %% Imports
import atexit
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from PIL import Image

from photosieve.photos import FACE, VECTOR, Photo, read_image

# %% Globals
VERSION = 2
INPUTS = ("version",)
SIZE = 1024
MIN_SCORE = 0.6
MAX_OVERLAP = 0.3
MAX_FACES = 500
CROP = 256
MARGIN = 0.5
MIN_PIXELS = 24
BLINK = ("eyeBlinkLeft", "eyeBlinkRight")
SMILE = ("mouthSmileLeft", "mouthSmileRight")
ALIGNED = 112
POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)


# %% Classes
class Models(NamedTuple):
    """The three models as functions; each one takes a picture as an array."""

    find: Callable[[np.ndarray], np.ndarray]
    read: Callable[[np.ndarray], tuple[float, float, float] | None]
    identify: Callable[[np.ndarray, np.ndarray], np.ndarray] | None


# %% Private helpers
def _cut(img: Image.Image, box: np.ndarray) -> np.ndarray | None:
    x, y, w, h = box
    if min(w, h) < MIN_PIXELS:
        return None
    side = max(w, h) * (0.5 + MARGIN)
    middle = np.array([x + w / 2, y + h / 2])
    corners = np.r_[middle - side, middle + side].round().astype(int)
    return np.array(img.crop(tuple(corners.tolist())).resize((CROP, CROP)))


def _alignment(points: np.ndarray) -> np.ndarray:
    source, target = points @ [1, 1j], POINTS @ [1, 1j]
    away = source - source.mean()
    turn = np.vdot(away, target - target.mean()) / max(np.vdot(away, away).real, 1e-9)
    move = target.mean() - turn * source.mean()
    return np.array(
        [[turn.real, -turn.imag, move.real], [turn.imag, turn.real, move.imag]]
    )


def _finder(model: str) -> Callable[[np.ndarray], np.ndarray]:
    import cv2

    net = cv2.FaceDetectorYN.create(
        model, "", (SIZE, SIZE), MIN_SCORE, MAX_OVERLAP, MAX_FACES
    )

    def find(pixels: np.ndarray) -> np.ndarray:
        net.setInputSize(pixels.shape[1::-1])
        found = net.detect(pixels[:, :, ::-1].copy())[1]
        return np.zeros((0, 15)) if found is None else found.astype(float)

    return find


def _reader(model: str) -> Callable[[np.ndarray], tuple[float, float, float] | None]:
    import mediapipe
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    atexit.register(landmarker.close)

    def read(pixels: np.ndarray) -> tuple[float, float, float] | None:
        found = landmarker.detect(mediapipe.Image(mediapipe.ImageFormat.SRGB, pixels))
        if not found.face_blendshapes:
            return None
        score = {s.category_name: s.score for s in found.face_blendshapes[0]}
        pose = found.facial_transformation_matrixes[0]
        yaw = np.degrees(np.arctan2(pose[0, 2], pose[2, 2]))
        return yaw, *(np.mean([score[k] for k in keys]) for keys in (BLINK, SMILE))

    return read


def _identifier(model: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    import cv2

    net = cv2.dnn.readNetFromONNX(model)

    def identify(pixels: np.ndarray, points: np.ndarray) -> np.ndarray:
        size = (ALIGNED, ALIGNED)
        face = cv2.warpAffine(pixels, _alignment(points), size)
        net.setInput(cv2.dnn.blobFromImage(face, 1 / 127.5, size, (127.5,) * 3))
        vector = net.forward()[0]
        return vector / max(np.linalg.norm(vector), 1e-12)

    return identify


# %% Public functions
def load(find: str, read: str, identify: str | None) -> Callable[[Photo], np.ndarray]:
    """Return the extractor with its model files.

    ``find`` is YuNet, ``read`` the MediaPipe face landmarker and ``identify`` an
    ArcFace model. Without ``identify``, the faces have no vector.
    """
    models = Models(_finder(find), _reader(read), identify and _identifier(identify))
    return lambda photo: faces(photo, models)


def faces(photo: Photo, models: Models) -> np.ndarray:
    """Return the numbers of ``FACE`` and the vector of each face in one array.

    A face without a result of a model has missing numbers there. The position is a
    share of the picture. A face below ``MIN_PIXELS`` has a position only.
    """
    img = read_image(photo.path, SIZE)
    img.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(img)
    rows = []
    for found in models.find(pixels):
        box, points, score = found[:4], found[4:14].reshape(5, 2), found[14]
        cut = _cut(img, box)
        yaw, blink, smile = (cut is not None and models.read(cut)) or [np.nan] * 3
        across, down = points[1] - points[0]
        roll = np.degrees(np.arctan2(down, across))
        vector = [np.nan] * VECTOR
        if models.identify and cut is not None:
            vector = models.identify(pixels, points)
        place = box / [*img.size, *img.size]
        rows.append([*place, score, yaw, roll, blink, smile, *vector])
    return np.array(rows, np.float32).reshape(-1, len(FACE) + VECTOR).ravel()
