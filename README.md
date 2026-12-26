[![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/test.yaml.svg?label=test&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/test.yaml) [![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/image.yaml.svg?label=image&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/image.yaml) [![](https://img.shields.io/badge/pre--commit-enabled-brightgreen.svg?logo=pre-commit&style=flat-square)](https://github.com/MArpogaus/photosieve/blob/main/.pre-commit-config.yaml)

# photosieve

## About The Project

photosieve is a command line program for a folder of photos, or for a table
that names them. It works in two steps:

1. `extract` reads each photo once and stores its features: an embedding, a
   hash, the sharpness, the exposure, and the eyes and smiles of the faces.
2. `rate` groups the photos into places, trips, motifs, scenes and duplicates.
   It grades each photo from 0 to 100 and writes one row per photo.

A config file holds the limits and weights. A new weight needs only
`rate`, which takes minutes. The photos never leave the machine, and
photosieve never changes them.

The app [rueckschau](https://github.com/MArpogaus/rueckschau) shows the result in
Nextcloud. The design and its reasons are in
[docs/design.md](https://github.com/MArpogaus/photosieve/blob/main/docs/design.md).

## Getting Started

### Installation

CI builds and signs the image `ghcr.io/marpogaus/photosieve`. It holds the
two models. The development setup is in
[CONTRIBUTING.md](https://github.com/MArpogaus/photosieve/blob/main/CONTRIBUTING.md).

### Usage

```
photosieve extract PHOTOS                        compute the missing features
photosieve rate    PHOTOS --out grades.tsv       write the groups and grades
photosieve compare PHOTOS                        test the grades on your favorites
photosieve fit     PHOTOS --out taste.json       learn your taste from your favorites
```

`PHOTOS` is a folder or a table. `--store` names the file of the features and
`--config` a file with your own limits and weights. With `--taste taste.json`,
`rate` also grades by your taste.

An own grade needs three lines in the config file:

```yaml
weighted:
  portrait:
    weights: {smile: 2, eyes: 2, sharpness: 1}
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

## Contact

[Marcel Arpogaus](https://github.com/MArpogaus)
