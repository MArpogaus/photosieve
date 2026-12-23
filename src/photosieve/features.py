# %% Description
"""Image features: embeddings, near-duplicate hash, sharpness and exposure."""

# %% Imports
import hashlib
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from photosieve.data import load_preview

# %% Globals
SIGLIP_ARCH = "vit_base_patch16_siglip_224"
SIGLIP_SIZE = 224
QUALITY_SIZE = 512
QUALITY_COLUMNS = (
    "sharpness",
    "brightness",
    "contrast",
    "dark",
    "bright",
    "colorfulness",
)
MAX_UNREADABLE = 0.5
BATCH_SIZE = 32

Embedder = Callable[[list[Image.Image]], np.ndarray]


# %% Private helpers
def _l2(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, 1e-12)).astype(np.float32)


def _images(
    files: pd.DataFrame, root: Path, size: int
) -> Iterator[tuple[int, Image.Image | None]]:
    """Yield ``(fileid, image)``; image is None when it is missing or broken."""
    for fileid, rel in zip(files["fileid"], files["preview"], strict=True):
        if not rel:
            yield int(fileid), None
            continue
        try:
            yield int(fileid), load_preview(root, rel, size)
        except OSError as err:
            print(f"photosieve: cannot read {rel}: {err}", file=sys.stderr)
            yield int(fileid), None


# %% Public functions
def check_unreadable(n_tried: int, n_ok: int) -> None:
    """Fail when too many previews cannot be read.

    Count all photos that the index tried, earlier runs included, so that a
    few broken previews do not fail every run.

    Parameters
    ----------
    n_tried : int
        Photos with a preview that the index tried to read.
    n_ok : int
        Photos among them with features.

    Raises
    ------
    RuntimeError
        If more than half of the previews cannot be read.
    """
    if n_tried and (n_tried - n_ok) / n_tried > MAX_UNREADABLE:
        raise RuntimeError(
            f"only {n_ok} of {n_tried} previews readable; is the preview root mounted?"
        )


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lower-case hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(img: Image.Image) -> int:
    """Return the 64-bit difference hash of an image.

    Parameters
    ----------
    img : Image.Image
        Any image.

    Returns
    -------
    int
        Bits of ``gray[:, 1:] > gray[:, :-1]`` on a 9x8 grayscale
        thumbnail, as an unsigned 64-bit integer.
    """
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the bitwise Hamming distance of hashes.

    Parameters
    ----------
    a, b : np.ndarray
        uint64 hashes from :func:`dhash`.

    Returns
    -------
    np.ndarray
        Number of differing bits.
    """
    return np.bitwise_count(np.bitwise_xor(a, b))


def quality(img: Image.Image) -> dict[str, float]:
    """Compute the dHash, sharpness and exposure features of one image.

    Parameters
    ----------
    img : Image.Image
        RGB image; shrunk to a long side of ``QUALITY_SIZE`` first.

    Returns
    -------
    dict[str, float]
        ``dhash`` and the ``QUALITY_COLUMNS``. ``sharpness`` is the log
        variance of the Laplacian; ``dark`` and ``bright`` are the shares of
        clipped pixels; ``colorfulness`` follows Hasler and Suesstrunk.
    """
    img = img.copy()
    img.thumbnail((QUALITY_SIZE, QUALITY_SIZE), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = (
        4 * lum[1:-1, 1:-1]
        - lum[:-2, 1:-1]
        - lum[2:, 1:-1]
        - lum[1:-1, :-2]
        - lum[1:-1, 2:]
    )
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    colorfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    return {
        "dhash": dhash(img),
        "sharpness": float(np.log(lap.var() + 1e-8)),
        "brightness": float(lum.mean()),
        "contrast": float(lum.std()),
        "dark": float((lum < 0.03).mean()),
        "bright": float((lum > 0.97).mean()),
        "colorfulness": float(colorfulness),
    }


class ThumbEmbedder:
    """Tiny embedder for tests: a flattened 8x8 RGB thumbnail.

    Attributes
    ----------
    decode_size : int
        Long side that :func:`photosieve.data.load_preview` decodes to.
    dim : int
        Length of an embedding.
    """

    decode_size = 64
    dim = 192

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Embed images.

        Parameters
        ----------
        images : list[Image.Image]
            RGB images.

        Returns
        -------
        np.ndarray
            L2-normalized float32 rows of length 192.
        """
        thumbs = [
            np.asarray(img.resize((8, 8), Image.Resampling.BOX), np.float32).ravel()
            for img in images
        ]
        return _l2(np.stack(thumbs) / 255.0)


class SiglipEmbedder:
    """SigLIP 2 ViT-B/16 vision tower at 224 px, pooled output.

    Parameters
    ----------
    weights : Path
        timm ``model.safetensors`` of ``vit_base_patch16_siglip_224.v2_webli``.
    sha256 : str
        Expected SHA-256 of ``weights``.

    Attributes
    ----------
    decode_size : int
        Long side that :func:`photosieve.data.load_preview` decodes to.
    dim : int
        Length of an embedding.

    Raises
    ------
    ValueError
        If the weights do not match ``sha256``.
    """

    decode_size = SIGLIP_SIZE

    def __init__(self, weights: Path, sha256: str) -> None:
        import timm
        import torch
        from safetensors.torch import load_file

        actual = file_sha256(weights)
        if actual != sha256:
            raise ValueError(f"{weights}: sha256 {actual}, expected {sha256}")
        self._torch = torch
        self.model = timm.create_model(SIGLIP_ARCH, pretrained=False, num_classes=0)
        self.model.load_state_dict(load_file(weights), strict=True)
        self.model.eval()
        self.dim = int(self.model.num_features)

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Embed images.

        The images are squashed to 224x224 and scaled to [-1, 1], as in
        SigLIP training.

        Parameters
        ----------
        images : list[Image.Image]
            RGB images.

        Returns
        -------
        np.ndarray
            L2-normalized float32 rows of length 768.
        """
        size = (SIGLIP_SIZE, SIGLIP_SIZE)
        batch = np.stack(
            [
                np.asarray(img.resize(size, Image.Resampling.BICUBIC), np.float32)
                for img in images
            ]
        )
        x = self._torch.from_numpy((batch / 127.5 - 1.0).transpose(0, 3, 1, 2))
        with self._torch.inference_mode():
            out = self.model(x.contiguous()).numpy()
        return _l2(out)


def make_embedder(name: str, weights: Path | None, sha256: str) -> Embedder:
    """Build an embedder by name.

    Parameters
    ----------
    name : str
        ``siglip2-b16`` or ``thumb`` (tests only).
    weights : Path or None
        Weights file for ``siglip2-b16``.
    sha256 : str
        Expected SHA-256 of ``weights``.

    Returns
    -------
    Embedder
        Callable from a list of images to an array of embeddings.

    Raises
    ------
    ValueError
        For an unknown name.
    """
    if name == "thumb":
        return ThumbEmbedder()
    if name == "siglip2-b16":
        if weights is None:
            raise ValueError("siglip2-b16 needs weights")
        return SiglipEmbedder(weights, sha256)
    raise ValueError(f"unknown embedder {name!r}")


def compute(
    files: pd.DataFrame, root: Path, embedder: Embedder
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute the quality features and the embeddings of one batch of photos.

    The embedder runs one forward pass over the batch, so pass at most
    ``BATCH_SIZE`` photos.

    Parameters
    ----------
    files : pd.DataFrame
        ``fileid`` and ``preview`` of the photos.
    root : Path
        Preview root.
    embedder : Embedder
        From :func:`make_embedder`.

    Returns
    -------
    tuple[pd.DataFrame, np.ndarray]
        ``fileid``, ``dhash`` and the ``QUALITY_COLUMNS`` of each readable
        preview, in list order, and its embedding in the same order. A preview
        that cannot be read at both sizes has no row.
    """
    small = dict(_images(files, root, embedder.decode_size))
    large = dict(_images(files, root, QUALITY_SIZE))
    ids = [f for f, img in small.items() if img is not None and large[f] is not None]
    table = pd.DataFrame(
        [{"fileid": f, **quality(large[f])} for f in ids],
        columns=["fileid", "dhash", *QUALITY_COLUMNS],
    ).astype({"fileid": "int64", "dhash": "uint64"})
    if not ids:
        return table, np.zeros((0, embedder.dim), np.float32)
    return table, embedder([small[f] for f in ids])


def progress_printer(
    name: str, every: float = 30, clock: Callable[[], float] = time.monotonic
) -> Callable[[int, int], None]:
    """Return a progress callback that prints a line.

    The rate counts from the creation of the callback, so create it after
    the model is loaded. It prints at most once per ``every`` seconds, and
    always when the count reaches the total.

    Parameters
    ----------
    name : str
        First word of each line.
    every : float
        Seconds between two lines.
    clock : Callable[[], float]
        Source of the time in seconds.

    Returns
    -------
    Callable[[int, int], None]
        Takes the number of photos done and the total.
    """
    start = last = clock()

    def report(done: int, total: int) -> None:
        nonlocal last
        now = clock()
        if now - last < every and done < total:
            return
        last = now
        rate = done / max(now - start, 1e-9)
        left = (total - done) / rate / 60
        print(
            f"{name}: {done}/{total} photos, {rate:.1f}/s, about {left:.0f} min left",
            flush=True,
        )

    return report
