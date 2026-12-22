# Test suite

The suite guarantees four things. The engine learns a planted taste from
earlier favorites. It never reads the labels of the year that it ranks.
Its results hold only photos of the manifest. The pipeline changes only what
it owns.

`-m "not slow"` skips the tests that fit models or run the driver.
The tests of the Nextcloud app and the host scripts are in the
[rueckschau](https://github.com/MArpogaus/rueckschau) repository.

## Kinds of test

1. Identities: hashes of equal images are equal, a Hamming distance to
   itself is 0, kept photos come first and count toward K.
2. Independent implementations: none. Recall and the baselines are short
   enough to check by construction.
3. Known-truth recovery: the generator `warm_taste` plants moments and a
   taste. The fitted moment rule rebuilds the planted moments, and the
   per-moment variant beats every baseline by the pass margin.
4. Frozen-data contracts: the generator regenerates bit-identically from
   its seed; reordered manifest rows give the same split bytes.
5. Stability guards: no label leak from the test year, no positives stop
   the engine, unreadable previews fail the index run, a kept photo
   appears once.

## Files

| File | Covers |
|---|---|
| `conftest.py` | One synthetic library per worker; the split and an index with thumb embeddings of all years |
| `test_data.py` | Manifest validation, the flag `feed_favorite` and its labels, split determinism, preview paths, year loading |
| `test_features.py` | dHash, sharpness and exposure, embedders, sha256 check, unreadable previews, the features of one batch |
| `test_index.py` | One row per photo, current rows, replaced rows, retried unreadable previews, whole batches on a stop, read-only readers, year loading |
| `test_models.py` | Moments, rule recovery, PU mask, selection |
| `test_metrics.py` | Recall, baselines, the training years, label-leak guard, no positives stop the fit, the taste check: feed favorites leave it, the quality score decides, the burst measure and its sign test, the report |
| `test_pyproject.py` | The build pins: `[build-system]` and the `build` group agree |
| `test_simulations.py` | Regeneration, the bytes with trips, the planted favorites, planted trips that leave the other photos |
| `test_motives.py` | Motive clusters (complete linkage, copies across events, smallest fileid), the reference clusters of sklearn |
| `test_copies.py` | The strict-copy groups: link rule, keeper, order, blocks |
| `test_trips.py` | Distances, home and its 12 months, trip detection on planted trips, events, the quotas, the event selection, `params.yaml` overrides |
| `test_feed.py` | The rules of `scopes.yaml` and the cases of `golden/scopes.json`, the years of a user, the quality score, bursts, motives and the 3 views, the pool of a part, the parts and their keys, the files of `feed` and their golden columns and keys, the etags, open results, the last feed over a thin index, the taste model, its training years and its fallbacks, the burst tops by taste, the checks of `copies.cos` and `taste` in `params/feed.yaml` |
| `test_pipeline.py` | S5: the driver through the entry point: index and feed, a rerun that indexes nothing, reordered rows, a window, `feed --check` with and without book years, a deadline, config checks (target, variant name), the feed of a user with a shared index |
| `test_golden.py` | The golden files of `test/golden/`: the report of the taste check of one small run, a sample of manifest rows and the manifest reader |
| `test_run.py` | The checks of the driver, the split and index window, the index order, the deadline, SIGTERM in a real index process, the targets, the target `contract`, the book years, when the taste check is due and when it waits |

## Reference numbers

- Recall, moment recall and the selections in the unit tests: by
  construction.
- `test_planted_taste_passes`: measured on `warm_taste` with seed 0 (recall@2fav
  0.80, margin +0.36 over the quality score for variant `moment`). The
  bounds are the pass rule (margin at least 0.10) and recall at least
  0.6, about twice the measured shortfall. The check finds 47 bursts.
  The burst measure needs 100, so it fails.
- `test_rule_recovers_planted_moments`: by construction of the generator
  (moments are hours apart, bursts seconds apart).
