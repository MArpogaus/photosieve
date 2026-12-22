# Operations

Host commands for the index, the feed and its taste check. The design
and its reasons are in `docs/design.md`.

## Before you start

Run the commands on the host as `core`. Test each command on the test
VM first. Open the root gate and set the variables with
the first block of "Before you start" in the
[install guide](https://github.com/MArpogaus/rueckschau/blob/dev/docs/install.md)
of rueckschau.

## One-time setup

The Nextcloud side (export query, host scripts, units, app, state
directory) installs from the repository
[rueckschau](https://github.com/MArpogaus/rueckschau), with its
`docs/install.md`. Do that once. It also copies the parameter template
`params.yaml` out of the image into the state directory.

## Parameters

Edit the parameters with
`run0 -u nextcloud vi /var/services/nextcloud/data/photosieve/params.yaml`.
To compare them with the template of an image, print the template:

```sh
ncu podman run --rm --network=none --cap-drop=all --read-only \
  --entrypoint cat "$IMAGE" /opt/photosieve/params.yaml
```

| Key | Meaning |
|---|---|
| `years` | The years that `index` embeds. A list of 1 to 100 unique 4-digit years, else every target exits 2. `feed` and `index --all-years` take each year of the manifest. The first `index` run embeds every photo of these years, 40 to 80 min per year on the host. A later run embeds only new or changed photos. |
| `variant` | Variant of the taste check and of the taste score of the feed. A name has only the characters `a-z`, `0-9`, `_` and `-`. |
| `window` | Optional. First and last day per year, for example `2026: [2026-11-06, 2026-11-25]`. The year keeps only these photos, also in `index`, for a quick look at one trip. The estimate of home takes the photos outside the window too. |
| `trips` | Optional. Overrides the trip thresholds of the variant: `away_km` (50), `min_days` (2), `max_gap_days` (1), `cell_deg` (0.1) and `home` (`[lat, lon]`; empty estimates it per year). |

The variant file in the image (`params/<variant>.yaml`) holds the
settings of the variant. Change it only in a new image. The engine
ignores the blocks `books` and `assisted` of an old `params.yaml`.

A favorite is a photo that you like. The favorites are the labels. A
book year is a year with at least `taste.min_favorites` favorites (50,
`params/feed.yaml`). A favorite that you made with the action
"favorite" of the feed does not count. The engine finds the book years
in the manifest; no list of years sets them. The taste check waits for
the index of each book year, so list all of them in `years`. Later runs
reuse the index.

## Feed

The target `feed` makes the results of the scopes of one user. It reads
`scopes.yaml` in the state directory and writes `feed/results.json` and
`feed/photos.tsv`. The one key of `scopes.yaml` is optional:

| Key | Meaning |
|---|---|
| `scopes` | A list of 1 to 50 scopes. Without it, the user gets the 4 scopes of the template `/opt/photosieve/scopes.yaml`. |

Any other key stops the run with exit 2, also `book_years` and
`assisted_years`. With the file, the `window` and the `trips` block of
`params.yaml` do not apply. Each scope has exactly these keys:

| Key | Meaning |
|---|---|
| `name` | Name of the scope, the first part of each result id. 1 to 32 of the characters `a-z`, `0-9`, `_` and `-`. No two entries share a name. |
| `by` | `year` makes one result per year, `trip` one per trip, `month` one per month and `place` one per place of each year. |
| `min_photos` | Minimum of photos of a year, trip, month or place that makes a result: 1 or more. |
| `size` | Number of picks per result, favorites included: 1 to 500. |
| `spread` | `top` takes the best motives. `days` gives each day an equal share. |

Each result has 3 views. `picks` holds the favorites, then one photo
per motive, up to the size. With more favorites than the size, it holds
favorites only. `best` holds the top photo of each motive
among the top photos of its bursts. `delete` holds the own photos of
each burst except its top own photo, worst first. It leaves out
favorites and photos with more pixels than that top photo. It also leaves
out photos with an unknown size (width or height 0). A shared photo
(`own` is `f` in the manifest) is never in `delete`. A favorite is the
top photo of its motive or burst. Else the quality score picks the top
photo of a burst, also in taste mode, until the burst measure of the
taste check passes. A smaller own copy of another own
photo (`copies.cos` of `params/feed.yaml`) is in `delete` with the larger
copy as keeper, unless it is a favorite. `picks` and `best` leave out
each photo of `delete` and take its keeper in, also when the keeper lies
outside the part. So a place can show a photo without a place.

When the stored taste check passed, one model trains on the `n_years`
newest years with at least `taste.min_favorites` favorites. The
favorites from the feed count here. Each year
then gets its taste score. Else, or when the fit fails, each year gets
the quality score. It ranks by sharpness and exposure; a face adds a
small bonus. The baseline `quality` of the taste check uses the same
score. Home and trips come from the own photos
of the user; a shared photo joins the trip of its date. The field `score` of
each result names the score.

A result id is the name of the scope, a colon and a key. The key is the
year, the start date of the trip or the month (`2025-06`). For a place
it is the year and a hash of the place name. The id of a year, a month
or a place stays when the photos change. The id of a trip stays while
the first day of the trip keeps its photos. `feed/results.json` holds the key `results`, a list
with one entry per result:

| Key | Meaning |
|---|---|
| `id` | Result id. |
| `scope`, `by` | Name and grouping of the scope. |
| `year`, `key` | Year and key of the part. |
| `start`, `end` | First and last day of the part, `YYYY-MM-DD`. |
| `photos`, `favorites` | Number of photos and of favorites of the part. |
| `score` | `taste` or `quality`. |
| `views` | Number of photos per view: `picks`, `best` and `delete`. |
| `open` | True while a later run can still add photos: a year or a place until the year ends, a month until the month ends, a trip until `max_gap_days` + 1 days after its last day. Each result of a year is also open while the index lacks photos of the year. The app shows such a result as "so far". |
| `place` | Place name, for trips and places only. |

`feed/photos.tsv` holds one row per photo of a view: `result`, `view`,
`rank`, `fileid`, `score`, `keeper`, `etag` and `keeper_etag`. `keeper`
is the top own photo of the burst for a row of `delete`, else 0. The two
etags are those of the photo and of its keeper in the manifest. They are
empty in the rows of the other views. The file has the header also
without a row.
`test/golden/feed_columns.txt` and `test/golden/feed_keys.txt` hold the
columns and the keys. `params/feed.yaml` of the image sets the burst
rule and the motives of the feed. Its block `taste` sets
`min_favorites` (50) and `recheck_days` (7). Each is a positive
integer, else `feed` exits 2. Its values and the template scopes are
starting values.

The feed covers each year of the manifest. A photo that has a preview
but no index row drops out until the index has its row. The run prints
the year and the number of such photos.

`feed` keeps the last feed when the index lacks more than 5 % of the
photos with a preview and the new feed covers fewer years. It then
exits 1 and leaves `feed/results.json` and `feed/photos.tsv` as they are.
It prints one line to stderr, for example:

```
photosieve: the last feed stays: 9120 of 80000 photos have no index row; the new feed covers 7 years, the last one 9
```

This happens after a new version of the features, or when the index is
lost. The next `index` runs fill the index, newest year first, and the
feed goes on by itself. When the number of photos without an index row
does not fall from night to night, check the log of the `index` run.

For several users, give each user an own state directory. All states
can share one index: mount one directory for it and point
`PHOTOSIEVE_INDEX_DIR` to it. Run `index --all-years` once on one
manifest that joins the manifests of all users, each file once, or once
for each user.

## Places

Trips get a place name only when Memories knows the places of the
photos. Without it, a trip result has no place name; trip detection
itself needs only the GPS positions. The places setup of
Memories downloads the boundary data once from GitHub. It stores the data
in the Nextcloud database, so the database and its backups grow. Then it
assigns the places of all photos. It needs no PostGIS. Run it on the
test VM first, then once on the host:

```sh
ncu podman exec -i -u www-data nextcloud-app php occ memories:places-setup
```

A second run asks before it downloads the data again.

### When the trips look wrong

The engine estimates home per year from the own GPS photos of 12 months:
the place with photos in the most months. The 12 months end at the last
own GPS photo of the year. That fails when few photos at home carry a
position. Set what you know in the `trips` block of `params.yaml`:

| You see | Cause | Set |
|---|---|---|
| A trip at your home town, or your longest trip missing | Home has few GPS photos, or none (location off at home) | `home: [lat, lon]` of your home |
| Many 2-day trips to the same place | A commute or a weekend flat beyond 50 km | `away_km` above that distance |
| A known trip missing | Its photos carry a position only every few days | `max_gap_days` 2 or 3 |

## Index

The target `index` fills `index.sqlite` in the state directory, or in
`PHOTOSIEVE_INDEX_DIR` when the variable has a value. It embeds and scores the new or
changed photos of all years in `years`, or of each year of the manifest
with `--all-years`. `feed` reads the index only.

The index commits after each batch of 32 photos. `--deadline <s>` stops
the run after the batch that passes the deadline. The deadline counts
from the first batch, so each run indexes at least one batch. TERM
finishes the current batch, commits and exits 0. The next run goes on
there. The run prints the photos, the indexed photos and the photos to
index. Then it prints a line every 30 s with the photos done, the rate
and the minutes left.

A run of rueckschau starts `index` first, then `feed` for each user.
To run a target by hand as the Nextcloud user, set the
variables of "Before you start" first. The block uses the flags of
`rueckschau-run.sh`, with the shared index in `$STATE/index` and the
folder of one user in `$DIR`:

```sh
ID=$(ncu podman exec -u www-data nextcloud-app php occ config:system:get instanceid)
STATE=$NCHOME/data/photosieve
DIR=$STATE/users/<user>
engine() {
  ncu podman run --rm --cgroups=split --network=none --cap-drop=all \
    --security-opt=no-new-privileges --read-only --tmpfs /tmp:size=256m \
    --pids-limit=512 -e OMP_NUM_THREADS=3 -e HOME=/tmp \
    -e PHOTOSIEVE_INDEX_DIR=/index -v "$STATE/index:/index:Z" \
    -v "$NCHOME/data/data/appdata_$ID/preview:/previews:ro" \
    -v "$DIR:/state:Z" -v "$DIR/export:/state/export:ro" "$IMAGE" "$@"
}
ncu mkdir -p "$STATE/index"
```

The engine reads the manifest of the last export of the user. The
function runs a target by hand, for example `engine feed --check`. Stop the
timer of rueckschau first, or run it while no run is active.

## Taste check

The target `feed` with the flag `--check` runs the taste check of a
user when the check is due. The nightly run of rueckschau passes
`--check` while the budget of the run has time left. A check is due
without `feed/taste.json`, for other book years, or for a new version
of the features. It is also due 7 days (`taste.recheck_days`) after
the last check. Without `--check`, `feed` keeps the stored verdict and
prints that the check waits for `--check`. It prints "waits for the
index" while the index lacks more than 5 % of the photos of a book year.
Then no check runs and the stored verdict stays. A verdict of another
version of the features counts as none, so the feed takes the quality
score until the next check. Read the result of a user:

```sh
ncu sh -c 'cat ~/data/photosieve/users/<user>/feed/taste.txt'
```

The check leaves one book year out. Each book year is a test year, and
its model trains on the `train.n_years` other book years nearest to
it. The check needs 3 book years. The favorites that you made in the
feed leave the check. The report has the preview coverage per test
year, the recall of the model and of 3 baselines, and 2 verdicts:

- The margin: at recall@2fav, the model beats the quality score of the
  feed by 0.10 or more. Only a variant with one photo per moment can
  pass. After a pass, the feed takes the taste score.
- The burst measure: it counts the bursts with an own favorite and
  another own photo. It needs at least 100 of them. A sign test compares
  how often the taste and the quality score alone put a favorite on top.
  The measure passes when `p` is 0.05 or less. After a pass, the taste
  score also picks the keeper of each burst.

With fewer than 3 book years or a fit that fails, the report names the
reason, and the feed keeps the quality score.
