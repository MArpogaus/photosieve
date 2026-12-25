# photosieve: design

This file describes the engine as it is. The code and its tests settle
the command-level details. Host commands are in `docs/operations.md`.
Plans are in `docs/backlog.md`, and history is in `CHANGELOG.md` and git.

## 1. Problem

The user wants suggestions from the 6,000 to 12,000 photos of each
year. The feed of each user groups them by year, trip, place or people
(3.3). The user collects the photos of a printed book in an album. The
user marks the photos that they like as Nextcloud favorites. The
favorites train the score of the user. A book year is a
year with enough favorites (4.1).

### Requirements

| ID | Requirement |
|---|---|
| R1 | For each year and Nextcloud user U, rank the photos of the year and suggest a share of the motives of each result (at most 500). The time range is the calendar year of `datetaken`. |
| R2 | Learn the user's taste from the favorites of earlier book years. |
| R3 | Never change favorites. A favorite is a photo that the user likes. |
| R4 | Run on the existing host: Nextcloud 35 pod, rootless Podman, Ansible, Fedora CoreOS with SELinux, CPU only, memory ceilings. |
| R5 | The feed has own pages in the app. A Memories hook comes after a release on the app store. |
| R6 | Low maintenance; the user's conventions (Python, Ansible, signed images). |
| R7 | The user leans to a real Nextcloud app. A cheaper first build that grows into the app is welcome. |
| R8 | Near-duplicates and bursts: suggest at most the best one; copies in 3.3. |

Non-goals: book layout or export, videos, a face management UI, live
use.

### Principles

1. One index holds the features of each photo once, also when several
   users see the photo.
2. Four steps make each view, with one question per step:
   - copies: is it the same picture in another file;
   - scenes: are these several shots of one moment, alike and close in
     time;
   - quality: which shot of the scene is the best;
   - variety: does a selection repeat itself, also on another day.

   The first three steps find the weak shots. Variety thins out `best`
   and `picks` only. It never makes a photo a delete candidate.
3. A scope groups the photos, for example by year, trip, place or people.
   Each scope has the same views of the same score. Only the whole
   library has delete candidates, so the user cleans up in one place.
4. The favorites of a user train the score of that user. No view trains
   a model of its own.
5. A new scope or view is a new grouping or selection of the same data.
   New data comes only for a missing fact.
6. The engine only suggests. The user decides about a favorite, an album
   or the trash. Nothing goes to the trash without a click.

### Glossary

| Term | Meaning | Name in code | Text in the app |
|---|---|---|---|
| result | One part of a scope with its views | `result`, `results.json` | collection |
| scope | A rule of the user that makes results | `Scope`, `scopes.yaml` | collection type |
| moment | Neighbours in time that look alike | `moment` | |
| burst | The part of a moment inside one motive: shots of one moment | `burst` | scene |
| motive | Photos of one event that look alike, for the variety of `best` | `motive` | |
| strict copy | A smaller file of the same picture | `copies.py` | |
| keeper | The top own photo of a burst, or the larger copy | `keeper` | Stays |
| library | The result with all photos | `LIBRARY` | Best of everything, Clean up |
| weak shots | The view `delete`: own photos that a keeper replaces | `delete` | Weak shots |
| book year | A year with enough favorites | `book_years` | |
| link | Cosine bound that joins motives of two events | `motives.link` | |

## 2. Options

The table lists the options that the design considered.

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| A. Fork Recognize | Queues files, reads previews, writes tags. | Node/TF.js only, tags without scores, model list in 4 places, rebase per NC major, per-file classifier without year-level selection. 7 to 15 days for the fork alone. | rejected |
| B. ExApp (AppAPI, HaRP) | Official path for Python in Nextcloud. | HaRP on rootless Podman only "permitted with a warning", open failure report; about 8 GB RAM. | rejected |
| C. Facet plus glue | Culling with a keeper budget, taste ranker from favorites. | One maintainer; 8 GB of images and models; 0.8 to 2 s per photo, so 11 to 28 h of CPU for the history; no Nextcloud write-back. | fallback if the taste check fails |
| D. Immich | Large community. | No quality score, no learning from favorites, favorites stay in Immich; no migrator exists. | rejected |
| E. Engine, SQL export, occ script | Cheapest; no PHP and no NC-major upkeep; reuses the one-shot unit pattern of the host; engine without secrets or network. | SQL couples to NC tables; write-back is a shell script; no UI. | built first |
| F. Thin PHP app on top of E | Settings page and status inside Nextcloud. | Second language; app install task; `max-version` bump per NC major or the playbook fails; same tag events as E. | built second |
| G. App with the engine inside | One install through `custom_apps`. | 2 GB runtime and models in `custom_apps`, runs with the DB and a writable data directory. | rejected |
| H. Other tools | `selects` has SigLIP 2, burst pick, taste learning. | `selects`: v0.1.x, writes into the photo folder, learns from XMP keep/reject. `photo-sorter`: 1 star. PhotoPrism, LibrePhotos: no aesthetic score. digiKam: no headless mode. czkawka and imagededup find duplicates without time context. | rejected |

### Choices

- No Nextcloud app culls or ranks photos (Recognize, Memories and Photos
  checked). Setting tags like Recognize is easy with `occ tag:files:add`.
  The ML core is the hard part.
- The classifiers are SigLIP 2, a dHash, and sharpness and exposure
  measures in numpy. The face count of the export adds a small bonus to
  the quality score.
- More tools need an ablation that shows a gap: MediaPipe, pyiqa, DINO
  and VLMs. A modern face pipeline waits, because it costs a second
  model stack for an unproven gain.

## 3. Architecture

The engine is a container without network. A host adapter feeds it and
reads its result. The adapter lives in the repository
[rueckschau](https://github.com/MArpogaus/rueckschau): the export
query, the host scripts, the units and the Nextcloud app. Its design is
in `docs/design.md` there.

### 3.1 Contract

The engine reads these inputs and writes these outputs in `/state`:

- `export/manifest.tsv`: the manifest, a TSV without header, one row
  per photo of one user, `ORDER BY fileid`. The columns, in order, are
  in `test/golden/columns.txt`. `preview` is the path relative
  to the preview root, empty when missing. `feed_favorite` is `t` for a
  favorite that the user made with the action "favorite" of the feed. It
  is `f` when `favorite` is `f`.
- The preview root. The adapter mounts it read-only at `/previews`. The engine joins
  it with `preview`. The path is `c1/c2/c3/c4/c5/c6/c7/<fileid>/<file>`,
  where `c1`..`c7` are the first 7 hex characters of `md5(fileid)`;
  `read_manifest` rejects any other path.
- `scopes.yaml`, the scopes of the user (3.3). The state directory needs
  `export/` and this file only.
- `PHOTOSIEVE_INDEX_DIR`, optional: another directory for
  `index.sqlite`, so that the states of several users share one index.
- Outputs: `index.sqlite` (3.2). The target `feed` writes
  `feed/results.json` and `feed/photos.tsv`. When it keeps the last
  feed, it writes neither file and exits 1 (3.3). Its taste check writes
  `feed/taste.json` and `feed/taste.txt` (4.3). The adapter reads only
  the time of `feed/taste.json`, for the order of the users.

The contract between the engine and its adapter is the fixture in
`test/golden/`. It holds a frozen sample of manifest rows and the
report of the taste check of one small run. `read_manifest` checks
the field count and the value of each field. It cannot see two swapped
columns of one type. The column list is the version of the manifest.
`test/golden/columns.txt` names the columns in order. The adapter keeps
a copy that its export query must match. A change of a column
changes the golden files in the same commit.

`test/golden/contract.txt` holds the contract number. The number is the
version of the manifest columns, of the targets and of the keys of a scope.
It also covers the names and columns of the output files. The target
`contract` prints it. A change of one of them raises the number in the
same commit. The adapter keeps a copy and stops before the export when the
numbers differ.

`test/golden/scopes.json` holds the cases of the rules of
`scopes.yaml`. Each case has a name `case`, a content and the verdict
`ok`. Its first case is the template. The adapter keeps a copy and
checks its settings form against the same cases. A change of a rule
changes the cases in the same commit.

`test/golden/feed_columns.txt` names the columns of `feed/photos.tsv`
in order. `taken` is the local time of the photo, and the adapter sorts and
groups by it. The two before it are `etag` and `keeper_etag`. For a row of the
view `delete` they hold the etags of the photo and of its keeper, as in
the manifest. Other rows hold empty text there. The adapter compares
them with the files at the click, so it sees each change since the
export.

`test/golden/feed_keys.txt` names the keys of a result in
`feed/results.json`; only `place` is optional. The adapter keeps copies
of both files and checks its readers against them.

### 3.2 Engine

The adapter starts the container with `--network=none --cap-drop=all
--security-opt=no-new-privileges --read-only --tmpfs /tmp:size=256m
--pids-limit=512`, `HOME=/tmp`, `OMP_NUM_THREADS` and
`PHOTOSIEVE_INDEX_DIR=/index`. `/state` and `/index` are writable. The
adapter mounts `/state/export` again read-only, so the engine cannot
change the manifest.

Python package `photosieve` with a small driver. Layout:

- `src/photosieve/`: `data.py` (manifest, preview loading, the data of a
  year), `features.py` (embedding, quality), `index.py` (the index),
  `models.py` (moments, training, scoring), `motives.py` (motives),
  `copies.py` (strict copies) and `trips.py` (places, trips and events).
  Then `scopes.py` (the rules of `scopes.yaml`), `feed.py` (the results of
  the scopes), `metrics.py` (recall, baseline, report table, selection),
  and `run.py` (the driver).
- `scopes.yaml` (template of the scopes), `params/features.yaml` (image
  values), `params/feed.yaml` (burst rule, motives and taste check of the
  feed) and `params/moment.yaml` (model and moment rule).

The image entry point runs `python -m photosieve.run <target>` in
`/state`. Only the target `contract` runs without a state. The targets are
`index [--deadline <s>]`, `feed [--check]` and `contract`. `contract`
prints the contract number (3.1), so that the adapter can check it before
a run. The driver reads `params/` from the image directory and writes into
`/state`. `params/features.yaml` comes from the image: embedder,
`features_version`, `model_sha256`, the weights path and the preview
mount. A new image therefore brings new weights and their hash together.

A `feed` run first checks `scopes.yaml` (3.3). A bad value stops the run
with code 2 and one message before any heavy work.

The target `feed` reads each year from the manifest and joins it with
the index rows in memory. It never embeds. A photo with a preview but no
current row drops out of its year (3.3).

The target `index` keeps one row per photo in `index.sqlite`, keyed by
fileid: etag, preview, `model_sha256`, `features_version`, the float32
SigLIP 2 embedding, dHash, Laplacian and exposure. A row is current when its etag, preview path, `model_sha256`
and `features_version` match. A row holds no data of a user, so the
states of several users can share one index (`PHOTOSIEVE_INDEX_DIR`).
The target takes every year of the manifest.
The newest year goes first, then the fileids, so the feed of a new user
shows the recent years first. The target computes only the photos with
a preview and no current row with features. A changed etag or preview
path replaces the row. A photo whose date moves to another year keeps
its row. Rows of photos outside the manifest stay.

A preview that the index cannot read gets a current row without
features. Each index run tries such a photo again. The run fails when
more than half of the tried photos have no features. Then the preview
root is likely not mounted. `features_version` is the manual switch for
a change of the feature code.

The index writes in WAL mode and commits after each batch of 32 photos.
`--deadline <s>` stops the run after the batch that passes the
deadline. The deadline counts from the first batch, so a slow model load
cannot stop a run before any progress. SIGTERM finishes the current
batch, commits and exits 0. The next run goes on from there. Readers
open the file read-only.

A late upload or a preview backfill costs only the new photos. A full
year takes 40 to 80 min on the host.

Dependencies: torch and torchvision (CPU index, `explicit = true`),
timm, safetensors, pillow, numpy, pandas, scikit-learn and
pyyaml. timm loads the SigLIP 2 vision tower
(`timm/vit_base_patch16_siglip_224.v2_webli`, the same pooled output as
open_clip's image tower) without the text tower. dHash is a few lines of
numpy instead of imagehash. The image builds with `uv sync --frozen` and
bakes in the weights (pinned revision and sha256, safetensors). All
packages are wheels from `uv.lock`.

Tooling decision: no DVC. The unit of work is one photo, and a DVC
stage is one year, so a changed photo re-embedded the whole year. DVC
also pulled in about 85 packages, among them a source build of
antlr4-python3-runtime. A driver with one index row for each photo
replaces it.

### 3.3 Feed

The target `feed` makes the results of the scopes of one user
(`docs/backlog.md`, principles and requirements). A scope groups the
photos of the manifest by year, trip, place or people. Each
part with at least `min_photos` photos is one result. The schema is in
`docs/operations.md`.

`scopes.yaml` is the file of one user. Its keys `scopes` and `people` are
optional. A missing key takes its value from the template of the image.
Any other key is an error. So each user can
have an own state directory with an own taste check, and all states
share one index. A scope name has at most 32 characters.

The unit is the motive (4.2). The feed always makes motives, with `tau`
and `link` of `params/feed.yaml`. A burst is the part of a moment inside one motive.
`params/feed.yaml` sets the moment rule of the burst, because a quality
run has no favorites to fit it on. The values of `params/feed.yaml` and
the shares and minimums of the template `scopes.yaml` are starting
values. A measurement on a library of 62,000 own photos supports the
rule of the burst. Without the test of the neighbours, the bursts have
20 % more weak shots. These hold a second favorite of the user twice as
often.

Each run adds the scope `LIBRARY` to the scopes of the user. Its one
result, `library:all`, holds all photos of the user. It is no entry of
`scopes.yaml`, because each user has it.

Each result has the views `picks` and `best` of the same scores. The
library has the view `delete` too. `delete` is every own photo
of a burst except the top own photo. It leaves out favorites and photos
with more pixels than that top photo. It also leaves out a photo with an
unknown size, a width or a height of 0. Memories stores 0 when it cannot
read the size. The manifest column `own` marks the files
in the home storage of the user. The top own photo of each burst stays
out of `delete`, also when a shared photo is better. A shared photo is
never in `delete`. Each photo of `delete` names the top own photo of its
burst as its keeper (column `keeper` of `feed/photos.tsv`). The adapter
moves a photo to the trash only while its keeper exists, so no burst
loses its last own photo. Inside a burst, a favorite comes first,
then the quality score, then the fileid. This holds also when the taste
score orders the rest, until the burst measure of the taste check
passes (4.3). Then the taste score takes the place of the quality score
there. Inside a motive, a favorite comes first, then the score.

`picks` and `best` come from the pool of the part. The pool holds the
photos of the part that are no candidates, and the keepers of its
candidates. Such a keeper can lie outside the part, for example a photo
of the day before a trip. So a part never loses a motive, and `picks` and `best`
never share a photo with `delete`. For people, a keeper that does not show
the group stays out, and its candidate takes its place. `best` is the top photo
of each motive among the top photos of its bursts. `picks` is a part of
`best`: `share` percent of it, at least 10 and at most 500 photos. So a
short trip gets few picks and a long one many, and a motive never shows
twice. The favorites come first. Then a trip takes the best photo of each
day without a pick, the best days first. The rest goes by score. For
people and the library, the years take turns instead, each with its
favorites first. Their photos span many years, and one long trip would
take most picks. The library has its `best` in this order too, so the app
can take the picks of some folders from it. The picks
stand in time order, because the user reads them as a story. The counts and the
dates of a result take the photos of the part only.

Strict copies (R8): a photo is a copy of a photo of its year with more
pixels when three tests pass. The cosine of their embeddings is at least
`copies.cos` of `params/feed.yaml` (0.98). Their aspect ratios, as
stored, differ by at most 1 %. Their capture times (`epoch`) differ by
at most 2 s. So a rotated photo is no copy. Another shot of the same
scene, for example a burst or a long exposure, is no copy. The keeper is
the largest of these photos that is no copy itself; with equal pixels it
has the smallest fileid. A photo that is like a copy but not like its
keeper stays out. A photo without an embedding stays out too.

A smaller own copy of another own photo is a strict copy. It is never a
top or a pick. Unless it is a favorite, it is in `delete`, also when the larger
copy is in another burst. Its keeper is the larger copy. When
the larger copy is a candidate too, the smaller copy names the keeper
of the larger copy, so no keeper is a candidate. A shared photo is
never the larger copy, and a photo with an unknown size is no copy. The
run finds the candidates and the keepers once per year, so one photo has
one verdict in all results.

All years of a run get the same kind of score. When the stored taste
check passed (`feed/taste.json`, `decision.pass`), one model trains on
the `n_years` newest years with enough favorites of any kind (4.1). The
model gives each year the taste score. A training year therefore also
scores its own photos, but its favorites stay in the picks anyway. Else, or when
the fit fails, each year gets the quality score. It is the mean of the
sharpness rank and 1 minus the larger share of black or white pixels.
A face adds 0.1, so a face decides only between photos of about the
same quality. The baseline `quality` of the taste check uses the same
score, so the check compares the taste with the order that it
replaces. One fit per night keeps the run of a user short.

A result has `open` set while a later run can still add photos to it. A
year or a place stays open until the year ends. A trip stays open until 3
days after its last day. People stay open, because each new photo can show
them. A result is also open while the index
lacks a photo with a preview of one of its years.
A preview that the index could not read has a row, so it keeps no result
open. The app shows an open result as "Still growing" and offers no
save or hide until the next run closes it. Its id stays, so the closed
result replaces it.

A result id holds the scope name and the key of its part. The key of a
place is a hash of the name of its town, so an id holds only safe characters.
The key of a year or a place does not depend on single photos of the
part. So the id stays when photos come or go. The key of a group of people
is a hash of its sorted names. The names come from the user, so they stay
when Recognize scans the faces again. The key of a trip is its
start date, so the id stays while the first day of the trip keeps its
photos. The files replace the old ones whole. The run makes
each year in turn and loads only that year and the training years. Then
it joins the groups of all years without the embeddings, so a trip over
New Year is one result. A
photo that has a preview but no index row drops out, as a photo
without a preview does. Its year keeps its results, and the run prints
the number of such photos. So a long first index of shared photos does
not take whole years out of the feed. An empty manifest gives a feed
without results: the user has no photos.

A lost index or a new version of the features leaves most photos without
a current row. So the feed has a floor (`MAX_MISSING` in `run.py`). The
run keeps the last feed when two things hold. More than 5 % of the
photos with a preview have no current row. A year of
`feed/results.json` has such photos but no row at all. The run then exits 1,
writes neither file and prints the counts to stderr. During the first
index of a user, each year of the last feed keeps its rows. So the floor
never stops that feed, also after a change of the scopes. With a
complete index, each new feed replaces the last one, also after a change
of the scopes or the delete of photos.

## 4. ML design

### 4.1 Data and labels

- A book year is a year with at least `taste.min_favorites` favorites
  (`params/feed.yaml`, 50). A favorite that the user made in the feed
  does not count. The count takes each photo of the year in the
  manifest, with or without a preview. No list of years sets them.
- The feed trains on the N newest years with at least
  `taste.min_favorites` favorites of any kind (N is `train.n_years` in
  `params/moment.yaml`, default 4). The favorites from the feed count here, so the
  model keeps learning from a user who works in the feed. The taste check
  uses the rule of 4.3.
- A feed favorite is a favorite that the user made with the action
  "favorite" of the feed (manifest column `feed_favorite`). It echoes
  the order of the feed. So the taste check leaves its row out of every
  year. The fit of the feed keeps it as a positive.
- Positive = favorite. Negative = other photos of a training year, except
  moment siblings of a favorite.
- A fit fails when fewer than 2 training years have favorites with a
  preview. A failed fit in the taste check is a verdict that does not
  pass. Favorites without a preview drop out of training and recall;
  the report of the taste check prints their count per test year.

### 4.2 Model and selection

- `LogisticRegressionCV` on the embedding, quality and meta features and
  context (moment size, rank inside the moment), folds grouped by year.
- Moments: sort by `epoch`; join neighbours when the gap is at most T_m
  and (dHash distance at most D or cosine at least c). Thresholds: the
  loosest values for which at most 5 % of the favorites of the training
  years share a moment with another favorite.
- Selection: the top K by score with at most one photo per moment, the
  best score inside the moment.
- Motives (`params/feed.yaml`): a motive is a group of photos that look
  alike. Within one event, complete-linkage clustering on the cosine
  distance makes the groups. Every pair in a motive has cos >= tau, and a pair
  at exactly tau merges. The id of a motive is its smallest fileid, so it stays when
  other photos join. The feed takes one photo per motive. `motives.tau`
  sets tau (0.9). Reason: the goal is one shot per motive. The favorites of a year hold several shots per
  motive. A tau fitted on them gives no merging. Measured on 2026,
  among 500 picks: near pairs with cos >= 0.95 fell from 181 (moments)
  to 10 (tau 0.9). The events with a pick rose from 59 to 81.
- Copies across events (`motives.link`, 0.95). After the clustering, the run links two photos of different events
  when cos >= link, also at exactly link. The motives that such links
  connect become one motive. The id stays the smallest fileid. Reason: a photo that people send by messenger or edit
  appears later in another event, at a lower resolution. The dHash
  does not find an edited copy. Measured on 2026: 6 of the 10 near pairs
  among the picks were such copies. The check covers one year, and one
  block of 1000 photos at a time, so memory stays small.

### 4.3 Taste check

- Leave one year out. Every book year is a test year. Its training
  years are the `train.n_years` other book years nearest to it, before
  or after; at equal distance the earlier year comes first. The test
  year never trains its own model. The check needs 3 book years. It
  calls the selection without the labels of the test year.
- Why: with 3 or 4 book years, a forward-only scheme gets too few test
  years.
- The rows of feed favorites leave every year, in training and in test.
  They are no positives, no candidates and no negatives. Their siblings
  stay as they are.
- K = |favorites of the test year| and 2 × |favorites of the test
  year|, favorites without a preview included. Metrics: recall@K and moment recall@K.
- Baseline: the quality score of the feed with moment dedupe.
- Decision: the model beats the quality score at recall@2×|fav| by at
  least 0.10 in the mean over test years.
- Burst measure: the check builds each test year as the feed does, with
  the out-of-fold taste score. It counts the bursts whose own photos
  hold a favorite and a photo that is no favorite. For each such burst,
  it asks if the top own photo by the taste score is a favorite. It
  asks the same for the quality score. A paired one-sided sign test
  compares the answers over all test years. It takes only the bursts
  where exactly one score puts a favorite on top. The taste wins a of
  them, the quality score b. The value `p` is the chance of at least a
  heads in a + b throws of a fair coin. It is 1 without such a burst.
  The measure passes when `p` is at most 0.05 with at least 100 tested
  bursts. A pass lets the taste pick the keepers, so a small library must
  not pass by luck.
- When: `feed --check` runs a due check. A check is due without
  `feed/taste.json`, for other book years, or for another version of
  the features (`model`). It is also due when its `date` lies
  `taste.recheck_days` (7) days back. Without `--check`, `feed` keeps
  the stored verdict and prints that the check waits. The adapter
  passes `--check` while its budget has time left. A due check also waits
  while the index lacks more than 5 % of the photos of a book year. It
  then stores nothing. So no verdict comes from a year that the index mostly lacks.
- A stored verdict of another version of the features counts as no
  verdict. The feed then takes the quality score until a check passes.
- Files: `feed/taste.json` holds `date`, `model`, `book_years`, `rows`,
  `summary`, `coverage`, `decision` and `burst` (with `p`). Too few book years or
  a failed fit give a verdict with a `reason` that does not pass.
  `feed/taste.txt` is the report for a person: one table of the
  model and the baseline, the margin and the burst measure, each
  with "pass" or "fail".
- Only aggregates leave the host, and only when the user shares them.

### 4.4 Trips and events

- Export: a column `place`, the name of the smallest Memories place of
  the photo with OSM admin level 2 to 8 (country to town). A column `country`
  holds the name of its country. They stay
  empty until the admin runs `occ memories:places-setup`. The list file
  of a year does not change, so these columns embed nothing again.
- Export: a column `people`, the JSON list of the names of the people in
  the photo, `[]` without one.
- A place is a cluster of positions. The cells of 0.02° with own GPS
  photos on the most days become the centres. A cell within 10 km of
  a centre joins it. All years make the places together.
- A place is regular in a month when it has photos in at least 6 months
  of a window of 12 months around it. So a home, a second flat or the
  town of the family is regular, without a setting. Without such
  a place, the one with the most months is regular.
- A trip is a run of own GPS photos outside the regular places. A long
  time between two photos ends the run. The limit is 3 days plus 1 day
  per 1000 km from the nearest regular place, at most 14 days. Within 50 km
  it is 12 hours, so two outings of one weekend stay apart.
- A photo at a regular place ends the run when the time is long enough
  for the way home and back. That is 1 day per 200 km, at most 1 day. Within less
  time, the photo comes from another person or an old clock.
- A run is a trip when it spans a night, or when no place holds 80 % of
  its photos. So a week in one city and a day with two stops are trips. A
  day in one town belongs to that place. A night ends at 5:00, so a
  long party is no trip.
- A trip takes the photos between its first and last photo that have no
  position or lie at one of its places. A shared photo makes no trip and no
  place. Photos at home during a trip stay out.
- A run with fewer photos than the smallest `min_photos` of the trip
  scopes is no trip. Its photos belong to their places. Without a trip
  scope, there are no trips.
- A place collection holds the photos of one town and year outside
  trips. A photo without a position outside trips is only in its year.
- The numbers are constants of `trips.py`. They come from planted lives
  in `test/test_trips.py`.
- Limits: a move of more than 50 km looks like a trip until the new town
  has 6 months. A town that a long trip visits in 6 different months is regular, so
  it splits the trip. Two towns with one name are one place collection.
- An event is one month of a trip, or one day outside trips. The motives form
  inside one event (4.2). Their distances need the square of the photos of
  an event, so the months keep a long trip within the memory limit.

## 5. Tests

- `test/simulations.py` writes a seeded manifest, tiny previews and
  `truth.json` with a planted taste rule. Tests: recall on the planted
  truth beats the baseline. Permuted labels of the test year do not
  change the selection. Without positives the fit fails. The results hold
  only photos of the manifest. Reordered manifest rows index nothing
  again.
- Each test turns red when a change removes its guard.

## 6. Efficiency

Sandbox (4-core Xeon 2.3 GHz, 3 threads); the host is 1.5 to 3 times
slower (estimate):

| Step | ms per photo |
|---|---|
| decode 1024 preview (twice: embed, quality) | 20 (estimate) |
| SigLIP 2 B/16 vision tower at 224 | 106 |
| dHash, Laplacian, exposure | 6 |
| total | 132 |

- The first `index` run takes 132 ms for each photo. Eight
  years of 10k take 3 h in the sandbox and 4.5 to 9 h on an idle
  host. A
  deadline splits this work over several nights.
- A later `index` run embeds only the new photos: 40 to 80 min for a
  new year on the host.
- Taste check: about a minute per test year on synthetic data. Peak RSS
  on synthetic years of 12k photos: 1.3 GB to fit 4 years, 1.5 GB for a
  check over 8 years.
- Missing previews: count them per year with hours and GB. Backfill
  per year (`occ preview:generate-all --path`), not for the whole
  library.

## 7. Failure modes

| Failure | Handling |
|---|---|
| Preview missing | counted per test year in `feed/taste.txt`; backfill (see 6), re-run |
| No EXIF date | wrong year |
| Fewer than 3 book years | no taste check; the reason in `feed/taste.json`; quality score |
| No positives | the fit fails; quality score, and the taste check does not pass |
| Engine fails, reboot | the next `index` run goes on after the last committed batch |
| Photo without index row | `feed` and its taste check leave the photo out; `feed` counts it per year; the results of the year stay open |
| Index lost, or new features | `feed` keeps the last feed and exits 1 while a year of it has no row; the taste check waits |

## 8. Security

- Engine: no network, no capabilities, read-only root, no secrets;
  previews read-only, own state `:Z`.
- Supply chain: packages from `uv.lock` (only wheels, see 3.2),
  pinned models, `.containerignore` keeps photos and fixtures out. The
  `Containerfile` pins each base image by digest. No check of a
  signature runs on the base images. CI:
  `MArpogaus/image-builder-action` builds the image and attaches SLSA
  provenance. It signs in the environment
  `release` with its secret `SIGNING_SECRET`, the key of `cosign.pub`,
  which other images of the author share. The environment admits only
  `main`, `dev` and `v*` tags. Only the provenance
  job gets an OIDC token, because the build job signs with the key. The
  SLSA attester keeps its tag, because verifiers match that tag in its
  certificate identity. Its `watch-jobs` value matches no job of the run,
  so the attester waits for no other job. A tag on the provenance
  referrer keeps the registry from removing it.
- CI tools: a commit pins each other action and each hook. `setup-uv`
  takes only a uv archive with a known checksum. `zizmor` checks the
  workflows. Dependabot offers an update only after 7 days. Pip installs
  the Python hooks without hashes, but their job holds no secret.
- Host policy: `/etc/containers/policy.json` rejects every image that it
  does not list. `ghcr.io/marpogaus` needs a signature for
  `marpogaus-cosign.pub`, the key of `cosign.pub`. A host build fails on
  the unlisted uv and python bases, so the CI image is the only path.
- `image-builder-action` resolves each `FROM` tag itself and refuses a
  `tag@digest` reference.
