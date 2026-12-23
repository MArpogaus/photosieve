[![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/test.yaml.svg?label=test&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/test.yaml) [![](https://img.shields.io/github/actions/workflow/status/MArpogaus/photosieve/image.yaml.svg?label=image&style=flat-square)](https://github.com/MArpogaus/photosieve/actions/workflows/image.yaml) [![](https://img.shields.io/badge/pre--commit-enabled-brightgreen.svg?logo=pre-commit&style=flat-square)](https://github.com/MArpogaus/photosieve/blob/main/.pre-commit-config.yaml)

# photosieve

## About The Project

Once a year the engine reads the 6,000 to 12,000 photos of a year. It
suggests up to 500 photos for the year and a set for each trip.
The suggestions are a start for albums of the year and of its trips.
They learn from the favorites, the photos that the user likes. They
appear in Memories as the restricted tag `rueckschau-<year>` and as
albums in the Photos app. The engine never changes a favorite.

- The engine (`src/photosieve`) runs in a
  container without network or capabilities. It embeds the 1024 previews
  with the SigLIP 2 vision tower and groups bursts into moments. Then it
  trains a logistic regression on earlier favorites and picks at most
  one photo per moment. It also finds the trips of the year from the GPS
  positions and picks photos per trip for the trip albums. The variant `event`
  keeps one trip from taking more than its share.

The Nextcloud side is in the repository
[rueckschau](https://github.com/MArpogaus/rueckschau). It holds the
export query, the host scripts and units, and the app. The app shows the
last run and requests a run.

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

First run the backtest on the host. It shows whether the suggestions
beat simple baselines on your favorites. After a pass, step 2
installs the unit. Then start the yearly run with "Suggest photos" in
the app of rueckschau, or on the host:

``` bash
run0 systemctl start --no-block rueckschau@2026.service
```

Then review the tag `rueckschau-2026` in Memories or the albums in the
Photos app. The setup, the backtest
and the logs are in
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
