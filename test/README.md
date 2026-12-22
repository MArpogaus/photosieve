# Test suite

The suite guarantees four things. The engine learns a planted taste from
earlier favorites. It never reads the labels of the year that it ranks.
It plans only photos of the manifest. The pipeline changes only what it owns.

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
| `test_data.py` | Manifest validation, split determinism, preview paths, year loading |
| `test_features.py` | dHash, sharpness and exposure, embedders, sha256 check, unreadable previews, the features of one batch |
| `test_index.py` | One row per photo, current rows, replaced rows, retried unreadable previews, whole batches on a stop, read-only readers, year loading |
| `test_collection.py` | The `collections` schema, the year keeps its favorites, the trips pick in each trip with equal day shares, more favorites than the size, a year without trips, one summary schema |
| `test_models.py` | Moments, rule recovery, PU mask, training years, selection, the yearly picks |
| `test_metrics.py` | Recall, baselines, test years, label-leak guard, backtest pass and fail, the measures of the motive variant |
| `test_pyproject.py` | The build pins: `[build-system]` and the `build` group agree |
| `test_simulations.py` | Regeneration, the bytes with trips, the planted favorites, planted trips that leave the other photos |
| `test_motives.py` | Motive clusters (complete linkage, copies across events, smallest fileid), the fixed tau and copy, the motive variant |
| `test_surprise.py` | The surprise budget, the quality floor, the stable draw |
| `test_scenes.py` | Scene ids and the gap limit, the cap with kept favorites, refill and surprise, the table column, the plan and the backtest |
| `test_transparency.py` | The photos table covers every photo; the shown file only grows |
| `test_copies.py` | The strict-copy groups: link rule, keeper, order, blocks |
| `test_trips.py` | Distances, home, trip detection on planted trips, events, the quota exponent and limits, the event selection, `params.yaml` overrides |
| `test_feed.py` | The rules of `scopes.yaml` and the cases of `golden/scopes.json`, the years of a user, the quality score, bursts, motives and the 3 views, the parts and their keys, the files of `feed` and their golden columns and keys, the taste model and its fallbacks |
| `test_pipeline.py` | S5: the driver through the entry point: index, the year and the trips, a rerun that indexes nothing, evaluate, a deadline, config checks (target, collection, variant name, size, assisted years), photos without an index row, the feed of a user with a shared index |
| `test_golden.py` | The golden files of `test/golden/`: manifest rows of the selected photos, the outputs and the evaluate report of one small run and the manifest reader |
| `test_run.py` | The checks of the driver, the split and index window, the index order, the deadline, SIGTERM in a real index process, the files of a collection, the target `contract` |

## Reference numbers

- Recall, moment recall and the selections in the unit tests: by
  construction.
- `test_planted_taste_passes`: measured on `warm_taste` with seed 0 (recall@2fav
  0.79, margin +0.34 for variant `moment`). The bounds are the pass rule
  (margin at least 0.10) and recall at least 0.6, about twice the
  measured shortfall.
- `test_rule_recovers_planted_moments`: by construction of the generator
  (moments are hours apart, bursts seconds apart).
