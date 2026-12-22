# photosieve: design

The code and its tests (S5) settle the command-level details, not this
file. Background research with sources: `docs/research/` (notes of the
research phase). Host commands: `docs/operations.md`.

## 1. Problem

Once a year the user wants suggestions from the 6,000 to 12,000 photos
of that year. The user wants up to 500 for the year and a set for each
trip. The suggestions are a start for albums of the year and of its
trips. The user collects the photos of a printed book in an album. The
user marks the photos that they like as Nextcloud favorites. The
favorites of earlier years are the training labels. See
`docs/operations.md` for `book_years` and `assisted_years`.

### Requirements

| ID | Requirement |
|---|---|
| R1 | For year Y and Nextcloud user U, rank the photos of Y and suggest the size of each collection (1 to 500 for the year). The time range is the calendar year of `datetaken`. |
| R2 | Learn the user's taste from the favorites of earlier book years. |
| R3 | Never change favorites. A favorite is a photo that the user likes. |
| R4 | Run on the existing host: Nextcloud 35 pod, rootless Podman, Ansible, Fedora CoreOS with SELinux, CPU only, memory ceilings. |
| R5 | The year run puts its suggestions into albums and tags that Memories shows. The feed has own pages in the app. A Memories hook comes after a release on the app store. |
| R6 | Low maintenance; the user's conventions (Python, Ansible, signed images). |
| R7 | The user leans to a real Nextcloud app. A cheaper first build that grows into the app is welcome. |
| R8 | Near-duplicates and bursts: suggest at most the best one; copies in 4.2. |

Non-goals: book layout or export, videos, a face management UI, live
use.

## 2. Options

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| A. Fork Recognize | Queues files, reads previews, writes tags. | Node/TF.js only, tags without scores, model list in 4 places, rebase per NC major, per-file classifier without year-level selection. 7 to 15 days for the fork alone. (notes: recognize_fork.md in rueckschau, docs/research) | rejected |
| B. ExApp (AppAPI, HaRP) | Official path for Python in Nextcloud. | HaRP on rootless Podman only "permitted with a warning", open failure report; about 8 GB RAM. (nextcloud_integration.md in rueckschau, docs/research) | rejected |
| C. Facet plus glue | Culling with a keeper budget, taste ranker from favorites. | One maintainer; 8 GB of images and models; 0.8 to 2 s per photo, so 11 to 28 h of CPU for the history; no Nextcloud write-back. (photo_platforms.md) | fallback if the backtest fails |
| D. Immich | Large community. | No quality score, no learning from favorites, favorites stay in Immich; no migrator exists. (photo_platforms.md) | rejected |
| E. Engine, SQL export, occ script | Cheapest; no PHP and no NC-major upkeep; reuses the one-shot unit pattern of the host; engine without secrets or network. | SQL couples to NC tables; write-back is a shell script; no UI. | **first build** |
| F. Thin PHP app on top of E | Settings page and status inside Nextcloud. | Second language; app install task; `max-version` bump per NC major or the playbook fails; same tag events as E; a root path unit reads a file of the web user (rueckschau, `docs/design.md`). | **built second** (0.2.0) |
| G. App with the engine inside | One install through `custom_apps`. | 2 GB runtime and models in `custom_apps`, runs with the DB and a writable data directory. | rejected |
| H. Other tools | `selects` has SigLIP 2, burst pick, taste learning. | `selects`: v0.1.x, writes into the photo folder, learns from XMP keep/reject. `photo-sorter`: 1 star. PhotoPrism, LibrePhotos: no aesthetic score. digiKam: no headless mode. czkawka and imagededup find duplicates without time context. (photo_platforms.md, digikam.md, ml_models.md) | rejected |

### Answers to the user's questions

- No Nextcloud app culls or ranks photos (Recognize, Memories, Photos
  checked).
- Setting tags like Recognize is easy (`occ tag:files:add`). The ML core is the hard part.
- A Recognize fork is not the cheapest way (row A).
- Classifiers: SigLIP 2, imagehash, numpy sharpness and exposure; the
  engine reuses Recognize's face boxes and object tags. MediaPipe,
  pyiqa, DINO and VLMs only when an ablation shows a gap.
- digiKam as a tool: no (row H).
- Better face clusters: no evidence that they help the ranking. Face
  count and size enter as a candidate variant. A modern face pipeline
  waits: it costs a second model stack and a UI problem for an unproven
  gain.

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
  to the preview root, empty when missing.
- The preview root. The adapter mounts it read-only at `/previews`. The engine joins
  it with `preview`. The path is `c1/c2/c3/c4/c5/c6/c7/<fileid>/<file>`,
  where `c1`..`c7` are the first 7 hex characters of `md5(fileid)`;
  `read_manifest` rejects any other path.
- `params.yaml`, the host values, and `scopes.yaml`, the scopes and the
  book years of the user (3.4).
- `PHOTOSIEVE_INDEX_DIR`, optional: another directory for
  `index.sqlite`, so that the states of several users share one index.
- Outputs: `index.sqlite` (3.2), the files `select/<year>-<name>.*` of
  each collection (3.3), `evaluate/<variant>.txt` and
  `evaluate/<variant>.json`. The collection `year` writes
  `select/<year>-year.txt` (one fileid per line), `.json`, `.trips.txt`,
  `.photos.tsv`, `.shown.tsv` and `.copies.tsv`. The target `feed`
  writes `feed/results.json` and `feed/photos.tsv`.

The contract between the engine and its adapter is the fixture in
`test/golden/`. It holds the manifest rows of the selected photos, the
files of one small run and the evaluate report. `read_manifest` checks
the field count and the value of each field. It cannot see two swapped
columns of one type. The column list is the version of the manifest.
`test/golden/columns.txt` names the columns in order. The adapter keeps
a copy that its export query must match. A change of a column
changes the golden files in the same commit.

`test/golden/contract.txt` holds the contract number. The number is the
version of the manifest columns, of the targets, of the names and
columns of the output files and of the largest `size`. The target
`contract` prints it. A change of one of them raises the number in the
same commit. The adapter keeps a copy and stops before the export when the
numbers differ. It also caps the picks of the year at the largest
`size`.

`test/golden/scopes.json` holds the cases of the rules of
`scopes.yaml`. Each case has a name `case`, a content and the verdict
`ok`. Its first case is the template. The adapter keeps a copy and
checks its settings form against the same cases. A change of a rule
changes the cases in the same commit.

`test/golden/feed_columns.txt` names the columns of `feed/photos.tsv`
in order. `test/golden/feed_keys.txt` names the keys of a result in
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

- `src/photosieve/`: `data.py` (manifest, split, preview loading),
  `features.py` (embedding, quality), `index.py` (the index),
  `models.py` (moments, training, scoring, selection), `collection.py`
  (the collections), `feed.py` (the scopes and their results),
  `metrics.py` (recall, baselines, report table). It also holds `run.py`
  (the driver) and `simulations.py` (synthetic data with known truth).
- `params.yaml` (template of the host values), `scopes.yaml` (template
  of the scopes), `params/features.yaml` (image values),
  `params/feed.yaml` (burst rule and motives of the feed) and
  `params/<variant>.yaml`.

The image entry point checks `params.yaml` and the manifest in `/state`
and runs `python -m photosieve.run <target>` there. Only the target
`contract` runs without both. The targets are
`index [--deadline <s>] [--all-years]`,
`collection <name> <year>`, `evaluate`, `feed`, the one-off `import-npz`
and `contract`. `contract` prints the contract number (3.1), so that the
adapter can check it before a run. The driver reads `params/` from the
image directory and writes into `/state`.
`/state/params.yaml` holds the host values (template: `params.yaml`):
`years`, `books.book_years`, `assisted.assisted_years`, `variants`,
`variant` and `collections` (3.3). `index` embeds the photos of `years`,
and a collection or `evaluate` run may use these years. `feed` and
`index --all-years` take each year of the manifest.
`params/features.yaml` comes from the image:
embedder, `features_version`, `model_sha256`, the weights path and the
preview mount. A new image therefore brings new weights and their hash
together. The year of a collection comes only from the unit instance.

Each run first checks that `years` is a list of 1 to 100 unique 4-digit years.
A `collection`, `evaluate` or `feed` run then checks `scopes.yaml` (3.4).
A `collection` or `evaluate` run then checks the rest of the config. The
driver exits with code 2 and one message before any heavy work in these
cases. A year that the run uses is not in `years`. A collection run uses
its year and its training years. For `evaluate`, it uses the test
years and their training years. Fewer than 2 training years exist. A
collection trains on earlier book years. `evaluate` trains on the
nearest other book years, without assisted years after the test year.
Fewer than 2 of them have favorites with a preview in the manifest,
inside the `window`. An entry of `collections` breaks the schema. The
backtest has fewer than 2 test years. Then the driver runs
`split` for each year that the run uses:

| Step | Reads | Writes |
|---|---|---|
| index | `export/manifest.tsv`; params `years`, `window`; the previews | `index.sqlite`: one row per photo (fileid, etag, preview, `model_sha256`, `features_version`, float32 SigLIP 2 embedding, dHash, Laplacian, exposure) |
| split | `export/manifest.tsv`; param `window` | `split/<year>.list.tsv` (fileid, etag, preview; sorted), `split/<year>.meta.feather`, `split/<year>.labels.tsv` |

The run then reads the features of these years from the index. A photo
with a preview but no current row stops it with exit 2. The message
counts these photos per year. A collection or `evaluate` run never
embeds. For `evaluate`, the driver runs the backtest of each variant in
`variants`. It writes `evaluate/<variant>.json` and
`evaluate/<variant>.txt` (the printed table). For a collection, it picks
the photos and writes `select/<year>-<name>.*` (3.3).

`split` always runs, so the code of a new image applies at once. It
writes identical files when nothing changed.

The target `index` keeps one row per photo in `index.sqlite`, keyed by
fileid. A row is current when its etag, preview path, `model_sha256`
and `features_version` match. A row holds no data of a user, so the
states of several users can share one index (`PHOTOSIEVE_INDEX_DIR`).
`--all-years` indexes each year of the manifest instead of `years`,
each year whole, without a `window`.
The newest year goes first, then the fileids, so the feed of a new user
shows the recent years first. The target computes only the photos with
a preview and no current row with features. A changed etag or preview
path replaces the row. A photo whose date moves to another year keeps
its row. A `window` limits the photos of its year, also in the index.
Rows of photos outside the window or outside the manifest stay.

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

The one-off target `import-npz` moves the rows of the old cache files
`embed/<year>.npz` and `quality/<year>.feather` into the index. A row
moves when both files hold it with the current model hash and features
version. Its etag and preview path must match the manifest. The target
skips a pair of files that it cannot read, with a line on stderr. The
files stay until the operator deletes them.

A late upload or a preview backfill costs only the new photos. A full
year takes 40 to 80 min on the host.

Dependencies: torch and torchvision (CPU index, `explicit = true`),
timm, safetensors, pillow, numpy, pandas, pyarrow, scikit-learn and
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

### 3.3 Collections

A collection is one entry of `collections` in `params.yaml`: a name, a
filter, a size and a spread rule. The schema is in `docs/operations.md`.
The target `collection <name> <year>` picks among the photos of one
year. The filter `year` takes the whole year. The filter `trips` takes
each trip of the year on its own, as trip detection finds it (4.4). The
size then holds per trip.

Each collection ranks its whole year with the variant `variant` (4.2).
Then it picks in each part of its filter. The spread `variant` picks the
way the variant says. For the filter `year` this is the yearly
selection. The spread `days` gives each day of a part an equal share of
the size. It picks at most one photo per moment or motive. Places that a
day cannot fill go to the best photos of other unused moments.

A favorite is a photo that the user likes. Not every favorite goes into
a book, and a book can hold other photos. The user collects the photos
of a book in an album. Favorites of a part stay in the picks and count
toward the size. A part with more favorites than the size picks among
its favorites only, the same way. Thus no number of favorites stops a
run.

Each collection writes `txt`, `json`, `trips.txt`, `photos.tsv` and
`shown.tsv`. The filter `year` also writes `copies.tsv`. The `json` of
both filters has the same keys. For `trips`, `photos.tsv` holds the
photos of the trips only, and `trips.txt` counts the picks per trip.
Trip detection runs per year, so a trip over New Year splits at the
year edge.

### 3.4 Feed

The target `feed` makes the results of the scopes of one user
(`docs/backlog.md`, principles and requirements). A scope groups the
photos of each year of the manifest by year, trip, month or place. Each
part with at least `min_photos` photos is one result. The schema is in
`docs/operations.md`.

`scopes.yaml` is the file of one user, and each key is optional. Without
`scopes`, the user gets the template of the image. The file replaces
`book_years` and `assisted_years` of `params.yaml` as one unit, and a
missing list is empty. The years join `years`, and `evaluate` runs only
`variant`. This applies to `collection`, `evaluate` and `feed`. With the
file, the `window` and the `trips` block of `params.yaml` do not apply:
they hold values of the host user, such as a home. A state without the
file keeps the values of `params.yaml`. So each user can
have an own state directory with an own backtest, and all states share
one index. A scope name has at most 32 characters.

The unit is the motive (4.2). The feed always makes motives, with `tau`
and `copy` of `params/feed.yaml`, also when `variant` has no `motives`
block. A burst is the part of a moment inside one motive.
`params/feed.yaml` sets the moment rule of the burst, because a quality
run has no favorites to fit it on. The values of `params/feed.yaml` and
the sizes and minimums of the template `scopes.yaml` are starting
values. No test on a real library set them yet.

Each result has 3 views of the same scores. `picks` keeps the
favorites of the part. A part with more favorites than the size picks
among its favorites only. It fills the size with one photo per motive
(`select`) or with an equal share per day (`select_events` with
exponent 0). `best`
is the top photo of each motive among the top photos of its bursts.
`delete` is every other own photo of a burst that is no favorite and
has no more pixels than the top own photo of the burst. The manifest column `own` marks the files
in the home storage of the user. The top own photo of each burst stays
out of `delete`, also when a shared photo is better. A shared photo is
never in `delete`. Each photo of `delete` names the top own photo of its
burst as its keeper (column `keeper` of `feed/photos.tsv`). The adapter
moves a photo to the trash only while its keeper exists, so no burst
loses its last own photo. Inside a burst, a favorite comes first,
then the quality score, then the fileid. This holds also when the taste
score orders the rest, because the taste is not trained to order the
shots of one burst. Inside a motive, a favorite comes first, then the
score. So
`best` and `delete` never share a photo, and `picks` leaves out each
photo of `delete`.

A smaller own copy of another own photo is a strict copy (4.2, the
rule of `copies.cos` in `params/feed.yaml`). It is never a top or a
pick. Unless it is a favorite, it is in `delete`, also when the larger
copy is in another burst. Its keeper is the larger copy. When
the larger copy is a candidate too, the smaller copy names the keeper
of the larger copy, so no keeper is a candidate. A shared photo is
never the larger copy. The run finds the tops and
the keepers once per year. Each result shows those of its part, so one
photo has one verdict in all results.

All years of a run get the same kind of score. When the last backtest
of `variant` passed (`evaluate/<variant>.json`, `decision.pass`), one
model trains on the `n_years` newest book years. It
gives each year the taste score. A book year therefore also scores its
own photos, but its favorites stay in the picks anyway. Else, or when
the fit fails, each year gets the quality score. It is the mean of the
sharpness rank and 1 minus the larger share of black or white pixels.
A face adds 0.1, so a face decides only between photos of about the
same quality. The baseline `quality` of the backtest uses the same
score, so the backtest compares the taste with the order that it
replaces. One fit per night keeps the run of a user short.

A result of a period that has not ended has `open` set. A year or a
place stays open until the year ends, a month until the month ends. A
trip stays open while an away day can still extend it, until
`max_gap_days` + 1 days after its last day. The app shows such a result as "so far" and offers no
save or hide until the next run closes it. Its id stays, so the closed
result replaces it.

A result id holds the scope name and the key of its part. The key of a
place is a hash of its name, so an id holds only safe characters. The
key of a year, a month or a place does not depend on the photos of the
part. So the id stays when photos come or go. The key of a trip is its
start date, so the id stays while the first day of the trip keeps its
photos. The files replace the old ones whole. The run makes
each year in turn and loads only that year and the training years. A
photo that has a preview but no index row drops out, as a photo
without a preview does. Its year keeps its results, and the run prints
the number of such photos. So a long first index of shared photos does
not take whole years out of the feed.

## 4. ML design

### 4.1 Data and labels

- The user writes `book_years` by hand after S1. A yearly run for Y
  trains on the N latest book years before Y (N is `train.n_years` in
  the variant, default 4). Y is never a training year. `evaluate` uses
  the rule of section 4.3.
- `assisted_years`: book years whose favorites came partly from these
  suggestions. They are no test years. A yearly run trains
  on them. In the backtest, they train only the test years after them
  (section 4.3).
- Positive = favorite. Negative = other photos of a book year, except
  moment siblings of a favorite (selection_methods.md).
- The engine stops with an error when fewer than 2 training years have
  favorites with a preview. A yearly run needs 2 book years before
  Y; a test year needs 2 training years by the rule of 4.3. Favorites
  without a preview drop out of training and recall; `evaluate` prints
  their count per test year.

### 4.2 Model and selection

- `LogisticRegressionCV` on the embedding, quality and meta features and
  context (moment size, rank inside the moment), folds grouped by year.
- Moments: sort by `epoch`; join neighbours when the gap is at most T_m
  and (dHash distance at most D or cosine at least c). Thresholds: the
  loosest values for which at most 5 % of the favorites of the training
  years share a moment with another favorite.
- Variant (i): top K by score. Variant (ii): (i) with at most one photo
  per moment, the best score inside the moment. The pass decision uses
  (ii).
- Candidate variants, each a new `params/` file that stays: a pairwise
  favorite-over-sibling ranker for the pick inside a moment, and events
  with quotas. More candidates: MMR, Recognize faces, MediaPipe eyes and
  smile, Recognize object tags. Ablation results go into
  `docs/ablation.md`.
- `select` keeps favorites already in Y in the result, and K counts
  them. K is the `size` of the collection (3.3), at most 500.
- Variant `motive` (`params/motive.yaml`): it is `event` plus a
  `motives` block. A motive is a group of photos that look alike.
  Within one event, complete-linkage clustering on the cosine distance
  makes the groups. Every pair in a motive has cos >= tau, and a pair
  at exactly tau merges. The id of a motive is its smallest fileid, so it stays when
  other photos join. The selection takes one photo per motive, where
  `event` takes one per moment. `motives.tau` sets tau (0.9, a number
  in (0, 1], checked at the start of a run). Reason: the goal is one
  shot per motive. The favorites of a year hold several shots per
  motive. A tau fitted on them gives no merging. Measured on 2026,
  among 500 picks: near pairs with cos >= 0.95 fell from 181 (moments)
  to 10 (tau 0.9). The events with a pick rose from 59 to 81. A
  variant without a `motives` block works as before.
- Copies across events (`motives.copy`, 0.95, a number in (0, 1]).
  After the clustering, the run links two photos of different events
  when cos >= copy, also at exactly copy. The motives that such links
  connect become one motive. The id stays the smallest fileid. Reason: a photo that people send by messenger or edit
  appears later in another event, at a lower resolution. The dHash
  does not find an edited copy. Measured on 2026: 6 of the 10 near pairs
  among the picks were such copies. The check covers one year, and one
  block of 1000 photos at a time, so memory stays small.
- Surprise (`select.surprise`, default 0, 0.2 in the `motive` variant):
  the share s of the places that kept favorites leave. The budget is
  `round(s * (K - kept))`, and never
  below 0. The model fills the other places as before. With s = 0 the
  picks are the same, photo for photo. A candidate is a group without a
  pick. It is a motive, or a moment in other variants. The best shot of
  a group is its photo with the top score; equal scores go to the
  smallest fileid. The best shot must be at least as sharp as the median
  photo of the year. Sharpness is the log variance of the Laplacian, the
  quality column that the quality baseline uses too. Each candidate has a
  fixed key from the seed, the year and the smallest fileid of its group.
  The draw takes the smallest key of each event in turn. Another photo in
  the library does not change the other keys. When too few groups
  qualify, the selection has fewer than K photos.
- Scene cap (`select.scene_gap_s` 600, `select.per_scene` 2, both in the
  `motive` variant, both positive, checked at the start of a run). A
  scene is a run of the photos of the year, sorted by capture time. Its
  gaps are at most `scene_gap_s` seconds, and a gap of exactly that size
  joins. The id of a scene is its smallest fileid. A scene holds at most
  `per_scene` picks. Kept favorites count toward the cap, and they are
  never dropped: a scene with more kept favorites gets no other pick.
  The model picks and the surprise picks both obey the cap. A place that
  the cap frees goes to the next best candidate in another scene. So the
  selection keeps K photos when enough candidates exist. A variant
  without the keys has no cap, and its picks are the same, photo for
  photo. Reason: one portrait shooting that tau splits into many motives
  gave 12 picks in 34 minutes. Measured on 2026, 215 of 500 picks sat in
  scenes with 3 or more picks. The `select` json reports both keys.
- Transparency: `select/<year>-year.photos.tsv` holds every photo of the
  year, also the photos without a preview. The columns are `fileid`,
  `event`, `trip` (-1 outside trips), `moment`, `motive` (empty without
  motives), `scene` (empty without the scene keys), `score`, `slot` and
  `reason`. The slot is `kept`, `exploit`,
  `surprise` or `empty`. The reason gives the numbers behind it: the
  score, the shots of the group and, for a surprise pick, the sharpness
  and the median. The reason of a photo that the scene cap kept out says
  "scene N already has M picks". `select/<year>-year.shown.tsv` has the
  columns `fileid`,
  `first_date` and `slot`. A run adds a row for each pick that the file
  does not list. It never changes or removes a row.
- Strict copies (R8): `select/<year>-year.copies.tsv` lists the photos of one
  year that show the same picture. The engine links two photos when three
  tests pass. The cosine of their embeddings is at least `copies.cos`
  (the template sets 0.98). Their aspect ratios, as stored, differ by at
  most 1 %. Their capture times (`epoch`) differ by at most 2 s. A
  rotated copy is not linked. Another shot of the same scene, for example
  a burst or a long exposure, is not linked. Linked photos form a group.
  The keeper has the most pixels; with equal pixels it has the smallest
  fileid. The group id is the fileid of the keeper. A member has fewer
  pixels than the keeper, so photos with equal pixels are not copies. A
  group without such a member is not in the file. Some photos link to
  the group only through a chain. Such a photo is not in the file when
  its `cos` to the keeper is below `copies.cos`. It is also not in the
  file when its capture time is more than 2 s from the keeper. The file
  has one row per member, the keeper first, then the members by falling
  `cos` to the keeper. The columns are in `test/golden/copies_columns.txt`. Photos without an
  embedding are not in the file. The engine does not look at favorites:
  the app must refuse to delete a favorite when it applies a group.

### 4.3 Backtest

- Leave one year out. Every book year that is not assisted is a test
  year. Its training years are the `train.n_years` other book years
  nearest to it, before or after; at equal distance the earlier year
  comes first. The test year never trains its own model. Assisted
  years train, except those later than the test year: their favorites
  echo a model that saw the labels of the test year. The backtest
  needs 2 test years. `evaluate` calls the selection without the labels
  of the test year.
- Why: with 2 or 3 book years, a forward-only scheme never gets 2 test
  years. A collection still trains on book years before its year.
- K = |favorites of Y| and 2 × |favorites of Y|, favorites without a
  preview included. Metrics: recall@K and moment recall@K.
- Baselines: random; uniform in time with at most 1 per moment; quality
  only with moment dedupe.
- Pass: variant (ii) beats the best baseline at recall@2×|fav| by at
  least 0.10 in the mean over test years. The user confirms this
  proposal before S6. `evaluate` prints one table per variant and
  baseline with the mean, the margin and "pass" or "fail".
- Every variant reports the recall with surprise 0. Variants with a
  `motives` block also report measures that do not depend on tau. K is
  2 times the favorites of the test year, those without a preview
  included. The
  measures cover three sets: the picks, the picks of the same model with
  moments and no surprise, and the favorites of the test year. For each
  set, `near@t` is the share of its photos with another photo of the set
  at a cosine of at least t. The levels t are 0.80, 0.85 and 0.90.
  `events` is the share of events with a photo of the set. They go into
  `evaluate/<variant>.json` and `.txt`.
- Only aggregates leave the host, and only when the user shares them.

### 4.4 Trips and events (0.3.0)

- Export: a column `place`, the name of the smallest Memories place of
  the photo with OSM admin level 2 to 8 (country to town). It stays
  empty until the admin runs `occ memories:places-setup`. The list file
  of a year does not change, so the new column embeds nothing again.
- Home: the 0.1° cell with GPS photos in the most distinct months of the
  year (then days, then photos). Its position is the median position of
  its photos. The feed finds home and trips from the own photos of the
  user only. A shared photo joins the trip of its date, so the photos of
  a partner move neither home nor a trip.
  Months first, so that a holiday of a few weeks does not beat a home
  with sparse GPS photos. The variant config holds
  the thresholds. A `trips` block in `params.yaml` overrides them and
  can fix the home (`trips.home: [lat, lon]`), since the variant files
  come from the image.
- A day is away when the median distance of its GPS photos from home
  exceeds `away_km` (50). A trip is a run of away days. Days without
  GPS photos inside the run join it while the gap between away days is
  at most `max_gap_days` (1). A home day ends the run. A trip lasts at
  least `min_days` (2). All photos of its local dates belong to it,
  GPS or not. Its place is the most frequent `place` of its photos; its
  distance is the median distance of its away photos from home.
- Limits: a trip over New Year splits at the year boundary. A move
  during the year makes the new home a long trip. A home with GPS in
  fewer months than a long holiday, or without GPS, loses to that
  holiday. A commute or weekend flat beyond `away_km` gives many short
  trips. A trip with GPS only every few days falls apart. The runbook
  maps each to a `params.yaml` setting; the rule stays simple.
- Output: the `json` of each collection lists the thresholds used and
  the trips (`start`, `end`, `days`, `photos`, `suggested`, `place`,
  `km`). Its `trips.txt` holds the same as a table. The run script sends
  the table of the collection `trips` through the bridge
  (`trips <year> <file>`), and the app shows it.
- Variant `event` (candidate from 4.2): an event is a trip or one day
  outside trips. Event e may take at most ceil(K · n_e^b / Σ n^b) of the
  K slots, with n_e its ranked photos. It may also take no more than its
  number of moments. The exponent b comes from the training years: the
  multinomial likelihood of their favorites per event, on a grid from 0
  to 1.5. Selection takes the best photo of a moment, in score order,
  while its event is below its limit; kept favorites count toward it.
  Slots the limits leave go to the best remaining moments. The limits
  only stop one event from crowding out the others. Forced quotas
  (largest remainder) came first and lost 0.45 recall on a taste that
  ignores events. There, the remainders, not the scores, chose which
  small events got a slot. The backtest decides between `event` and
  `moment`; `moment` stays the default.

## 5. Tests

- `simulations.py` writes a seeded manifest, tiny previews and
  `truth.json` with a planted taste rule. Tests: recall on the planted
  truth beats the baselines. Permuted labels of the test year do not
  change the selection. No positives stop the engine. The `select`
  output holds only manifest ids and at most K lines. Reordered manifest
  rows index nothing again (S5).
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

- The first `index` run takes 132 ms for each photo in `years`. Eight
  book years of 10k take 3 h in the sandbox and 4.5 to 9 h on an idle
  host. A
  deadline splits this work over several nights. If S4 projects more
  than a day under load, cap `years` to the newest 5 or 6 book years.
- A later `index` run embeds only the new photos: 40 to 80 min for a
  new year on the host. A collection run reads the index and takes
  minutes.
- `evaluate`: about a minute per test year on synthetic data. Peak RSS
  on synthetic years of 12k photos: 1.3 GB to fit 4 years, 1.5 GB for a
  backtest over 8 years. S4 measures the host.
- Start when the Recognize queue is empty and in the day.
- Missing previews: S1 counts them per year with hours and GB; backfill
  per year (`occ preview:generate-all --path`), not for the whole
  library.

## 7. Failure modes

| Failure | Handling |
|---|---|
| Preview missing | listed in `select/<year>-year.json`; backfill (6), re-run |
| No EXIF date | wrong year; S1 counts |
| Fewer than 2 test years | no backtest; reported |
| No positives | engine stops |
| Engine fails, reboot | no tag change; the next `index` run goes on after the last committed batch |
| Photo without index row | `collection` and `evaluate` exit 2 with the count; run `index`. `feed` leaves the year out and names it |

## 8. Security

- Engine: no network, no capabilities, read-only root, no secrets;
  previews read-only, own state `:Z`.
- Supply chain: packages from `uv.lock` (one source archive, see 3.2),
  pinned models, `.containerignore` keeps photos and fixtures out. CI:
  `MArpogaus/image-builder-action` builds, verifies and pins every base
  image and attaches SLSA provenance. It signs in the environment
  `release` with its secret `SIGNING_SECRET`, the key of `cosign.pub`,
  which other images of the author share. The environment admits only
  `main`, `dev` and `v*` tags. The step 1 commands pin the image by digest. Only the provenance
  job gets an OIDC token, because the build job signs with the key. The
  SLSA attester keeps its tag, because verifiers match that tag in its
  certificate identity. Its `watch-jobs` value matches no job of the run,
  so the attester waits for no other job. A tag on the provenance
  referrer keeps the registry from removing it.

## 9. Build order and spikes

0. The user's go (given 2026-12-12: "when converged and no open
   blockers start implementing the MVP").
1. Step 1: repo `nextcloud-photobook`. First the S1 queries, then the
   engine and tests on synthetic data, then image and CI.
   The user creates the GitHub repo and allows pushes. The user adds
   the secret `SIGNING_SECRET` of the environment `release` and sets
   the package visibility (Q2). The user runs S1, then the backtest on
   the host. The agent runs S2 on the test VM.
2. After a pass in S6: step 2, with the selfhosted cycle. The cycle is
   a fresh VM, a deploy, a second deploy with `changed=0` and
   `functional_test.sh`. The test checks that the unit exists and is
   inactive, that `data/photosieve` is a 0700 subvolume, and the logind
   session count. A tagged release and a submodule pin follow.
3. The bridge and the app, 0.2.0: done in rueckschau.
4. Trips and the variant `event`, 0.3.0. The next steps and the
   feature backlog are in `docs/backlog.md`.

| ID | Question | Who, where |
|---|---|---|
| S1 | Favorites per year (gives `book_years`); photos outside the home storage; 1024 preview coverage incl. pre-NC-33 previews; no EXIF date; production `dbuser` | user, host, read-only SQL from the agent |
| S2 | `--cgroups=split` limits, SELinux `:Z` with the nested `export:ro` mount, preview permissions, nested `systemd-run`, a stop of the root unit stops the inner unit, journal commands, activity entries; the request path unit on the data directory with SELinux, the bridge as `www-data`, the app install | agent on the test VM (user starts it) |
| S3 | CI build and sign by digest; host pulls; image size | agent (CI), agent on the VM |
| S4 | Time and peak RSS per photo and of `evaluate` under load | user, host |
| S5 | The driver with the production run flags: read-only root, index reuse, unchanged lists compute nothing | agent, sandbox |
| S6 | Backtest pass or fail | user, host |

## 10. Open questions

- Q1: Development data. Default: synthetic data for the ML tests, an
  open photo collection only for plumbing and timing; the user's photos
  only on the host. The user's instruction was cut off.
- Q2: Package visibility. Default: public (code and Apache-2.0 models,
  no pull secret). Alternative: private with a pull secret.
- Q3: Signing key. Default: the existing key, used by
  `image-builder-action` in the environment `release`. Alternative: a separate key (host policy code and
  Ignition change).
