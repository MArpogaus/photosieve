"""Features: one photo in, one value out."""

from photosieve.features import dhash, embedding, exposure, faces, sharpness

FEATURES = {
    "embedding": embedding,
    "dhash": dhash,
    "sharpness": sharpness,
    "exposure": exposure,
    "faces": faces,
}
