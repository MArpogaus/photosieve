# %% Description
"""Embedding: the picture as a vector of the SigLIP 2 vision model.

Pictures with alike content have a large cosine similarity.
"""

# %% Imports
from collections.abc import Callable

import numpy as np
from PIL import Image

from photosieve.photos import Photo, read_image

# %% Globals
VERSION = 1
INPUTS = ("version",)
ARCH = "vit_base_patch16_siglip_224"
SIZE = 224


# %% Public functions
def load(weights: str) -> Callable[[Photo], np.ndarray]:
    """Return the extractor with the weights of a safetensors file."""
    import timm
    import torch
    from safetensors.torch import load_file

    model = timm.create_model(ARCH, pretrained=False, num_classes=0)
    model.load_state_dict(load_file(weights), strict=True)
    model.eval()

    def forward(pixels: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return model(torch.from_numpy(pixels)).numpy()

    return lambda photo: embedding(photo, forward)


def embedding(photo: Photo, forward: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Return the vector of a photo with length 1."""
    img = read_image(photo.path, SIZE).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    pixels = np.asarray(img, np.float32) / 127.5 - 1
    vector = forward(np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]))[0]
    return (vector / max(np.linalg.norm(vector), 1e-12)).astype(np.float32)
