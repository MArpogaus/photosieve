[![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/test.yaml.svg?label=test&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/test.yaml) [![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/image.yaml.svg?label=image&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/image.yaml) [![](https://img.shields.io/badge/pre--commit-enabled-brightgreen.svg?logo=pre-commit&style=flat-square)](https://github.com/MArpogaus/photosieve/blob/main/.pre-commit-config.yaml)

# photosieve

## About The Project

photosieve is a command line program for a folder of photos, or for a table
that names them. Three commands do the main work:

1. `extract` computes the features of each photo once: an embedding, a hash, the
   sharpness, the exposure, and the faces with their eyes and smiles.
2. `rate` groups the photos into places, trips, motifs, scenes and duplicates.
   It grades each photo from 0 to 100 and writes one row per photo.
3. `people` names the faces, from some faces that already have a name.

A config file holds the limits and weights. A new weight needs only
`rate`, which takes minutes. The photos never leave the machine, and
photosieve never changes them.

The app [rueckschau](https://github.com/MArpogaus/rueckschau) shows the result in
Nextcloud. The design and its reasons are in
[docs/design.md](https://github.com/MArpogaus/photosieve/blob/main/docs/design.md).

## Getting Started

### Installation

CI builds and signs the image `ghcr.io/marpogaus/photosieve`. It holds
all models except the one that tells people apart:

```
podman run --rm --network none -v "$PWD":/data \
  ghcr.io/marpogaus/photosieve:<tag> extract photos
```

Verify the image with
`cosign verify --key cosign.pub ghcr.io/marpogaus/photosieve:<tag>`. The development setup is in
[CONTRIBUTING.md](https://github.com/MArpogaus/photosieve/blob/main/CONTRIBUTING.md).

### Usage

```
photosieve extract PHOTOS                        compute the missing features
photosieve rate    PHOTOS --out grades.tsv       write the groups and grades
photosieve people  PHOTOS --known named.tsv --out faces.tsv   name the faces
photosieve compare PHOTOS                        test the grades on your favorites
photosieve fit     PHOTOS --out taste.json       learn your taste from your favorites
```

`PHOTOS` is a folder, or a tab-separated table with a column `path`. `fit` and
`compare` also need the column `liked`.
[docs/design.md](https://github.com/MArpogaus/photosieve/blob/main/docs/design.md)
lists all columns. `--store` names the file of the features. With
`--taste taste.json`, `rate` also grades by your taste.

`--config` names a file with your own limits and weights. It holds only what
differs from
[config.yaml](https://github.com/MArpogaus/photosieve/blob/main/src/photosieve/config.yaml).
Outside the image, it must name your files of the models.
`people` always needs your own file of an ArcFace model.

This one adds a grade, and compares the shots of a scene without the faces:

```yaml
weighted:
  portrait:
    weights: {smile: 2, eyes: 2, sharpness: 1}
  shot:
    weights: {quality: 1}
```

## Contributing

Commit messages follow Conventional Commits; see
[CONTRIBUTING.md](https://github.com/MArpogaus/photosieve/blob/main/CONTRIBUTING.md).

## Use of LLM Coding Tools

This project was developed with the help of LLM coding assistants. The authors reviewed and take responsibility for all content.

## License

Distributed under the [MIT
License](https://github.com/MArpogaus/photosieve/blob/main/LICENSE).
The SigLIP 2 weights and the MediaPipe face model in the image are Apache-2.0.
The YuNet face model is MIT.

## Contact

[Marcel Arpogaus](https://github.com/MArpogaus)
