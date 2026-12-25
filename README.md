[![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/test.yaml.svg?label=test&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/test.yaml) [![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/image.yaml.svg?label=image&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/image.yaml) [![](https://img.shields.io/badge/pre--commit-enabled-brightgreen.svg?logo=pre-commit&style=flat-square)](https://github.com/MArpogaus/photosieve/blob/main/.pre-commit-config.yaml)

# photosieve

## About The Project

Each night the engine makes the feed of each user. The feed suggests
photos for each year, trip and place of the library, and for people. The
suggestions learn from the favorites, the photos that the user likes.
The engine never changes a favorite.

- The engine (`src/photosieve`) runs in a
  container without network or capabilities. It embeds the 1024 previews
  with the SigLIP 2 vision tower and groups the shots of one moment into bursts. After a
  passed taste check, it trains a logistic regression on earlier favorites.
  It also finds the trips and places from the GPS positions.
- The target `feed` makes the results of the scopes of one user, each
  night. There is one result per year, trip, place and group of people,
  and one of the whole library. Each result has the picks and the best
  photo of each motive. The library also has the delete candidates. Each
  user sets the scopes in `scopes.yaml`.

The Nextcloud side is in the repository
[rueckschau](https://github.com/MArpogaus/rueckschau). It holds the
export query, the host scripts and units, and the app. The app shows the
feed of each user.

The design and its options are in
[docs/design.md](https://github.com/MArpogaus/photosieve/blob/main/docs/design.md),
the next steps and the feature backlog in
[docs/backlog.md](https://github.com/MArpogaus/photosieve/blob/main/docs/backlog.md).

## Getting Started

### Installation

CI builds and signs the image `ghcr.io/marpogaus/photosieve`.
The host needs the one-time setup in docs/operations.md. The
development setup is in
[CONTRIBUTING.md](https://github.com/MArpogaus/photosieve/blob/main/CONTRIBUTING.md).

### Usage

The units of rueckschau run the index and the feed each night. Each
week the feed runs the taste check on the years with 50 or more
favorites. It shows whether the taste model beats the quality score on
your favorites. After a pass, the feed ranks with the taste model; else
it ranks with the quality score. The setup, the taste check and the
logs are in
[docs/operations.md](https://github.com/MArpogaus/photosieve/blob/main/docs/operations.md).

## Contributing

Commit messages follow Conventional Commits; see
[CONTRIBUTING.md](https://github.com/MArpogaus/photosieve/blob/main/CONTRIBUTING.md).

## Use of LLM Coding Tools

This project was developed with the help of LLM coding assistants. The authors reviewed and take responsibility for all content.

## License

Distributed under the [MIT
License](https://github.com/MArpogaus/photosieve/blob/main/LICENSE).
The bundled SigLIP 2 weights are Apache-2.0.

## Contact

[Marcel Arpogaus](https://github.com/MArpogaus)
