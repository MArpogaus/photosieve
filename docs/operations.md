# Operations

Host commands for the index, the backtest and the feed. The design and
its reasons are in `docs/design.md`.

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
| `years` | The years that `index` embeds and that the backtest may use: the book years. A list of 1 to 100 unique 4-digit years, else every target exits 2. `feed` and `index --all-years` take each year of the manifest. The first `index` run embeds every photo of these years, 40 to 80 min per year on the host. A later run embeds only new or changed photos. |
| `books.book_years` | Years with complete favorites. A favorite is a photo that you like. These favorites are the labels. |
| `assisted.assisted_years` | Book years whose favorites came partly from these suggestions. They are no test years. The feed trains on them. In the backtest, they train only test years after them. |
| `variant` | Variant of the backtest and of the taste score of the feed. A name has only the characters `a-z`, `0-9`, `_` and `-`. |
| `window` | Optional. First and last day per year, for example `2026: [2026-11-06, 2026-11-25]`. The year keeps only these photos, also in `index`, for a quick look at one trip. Set `trips.home` with it: a window holds no home photos. |
| `trips` | Optional. Overrides the trip thresholds of the variant: `away_km` (50), `min_days` (2), `max_gap_days` (1), `cell_deg` (0.1) and `home` (`[lat, lon]`; empty estimates it per year). |

The variant file in the image (`params/<variant>.yaml`) holds the
settings of the variant. Change it only in a new image.

A test year is a book year that is not assisted. Its model trains on
the `train.n_years` other book years nearest to it, before or after.
It never trains on the test year itself or on an assisted year after
it. The backtest needs 2 test years. Each test year needs 2 training
years with favorites that have a preview. For a first test, list only
the 3 latest book years in both `years` and `book_years`: about one
night of embedding. Later runs reuse the index.

## Feed

The target `feed` makes the results of the scopes of one user. It reads
`scopes.yaml` in the state directory and writes `feed/results.json` and
`feed/photos.tsv`. Each key of `scopes.yaml` is optional:

| Key | Meaning |
|---|---|
| `scopes` | A list of 1 to 50 scopes. Without it, the user gets the 4 scopes of the template `/opt/photosieve/scopes.yaml`. |
| `book_years` | The book years of the user. With `assisted_years`, they replace the lists of `params.yaml` in `evaluate` and `feed`. A missing list is empty. |
| `assisted_years` | The assisted years of the user. |

The file replaces both lists of years as one unit; without the file the
lists of `params.yaml` hold. With the file, the `window` and the `trips`
block of `params.yaml` do not apply. A list of years holds at most 100 unique years of 4
digits. Each scope
has exactly these keys:

| Key | Meaning |
|---|---|
| `name` | Name of the scope, the first part of each result id. 1 to 32 of the characters `a-z`, `0-9`, `_` and `-`. No two entries share a name. |
| `by` | `year` makes one result per year, `trip` one per trip, `month` one per month and `place` one per place of each year. |
| `min_photos` | Minimum of photos of a year, trip, month or place that makes a result: 1 or more. |
| `size` | Number of picks per result, favorites included: 1 to 500. |
| `spread` | `top` takes the best motives. `days` gives each day an equal share. |

Each result has 3 views. `picks` holds the favorites, then one photo
per motive, up to the size. A part with more favorites than the size
picks among its favorites only. `best` holds the top photo of each motive
among the top photos of its bursts. `delete` holds the own photos of
each burst except its top own photo, worst first. It leaves out
favorites and photos with more pixels than that top photo. A shared photo
(`own` is `f` in the manifest) is never in `delete`. A favorite is the
top photo of its motive or burst. Else the quality score picks the top
photo of a burst, also in taste mode. A smaller own copy of another own
photo (`copies.cos` of `params/feed.yaml`) is in `delete` with the larger
copy as keeper, unless it is a favorite. `picks` leaves out each photo
of `delete`.

When the last backtest of `variant` passed, one model trains on the
`n_years` newest book years. Each year then gets its taste score. Else,
or when the fit fails, each year gets the quality score. It ranks by
sharpness and exposure; a face adds a small bonus. The backtest baseline
`quality` uses the same score. Home and trips come from the own photos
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
| `open` | True while a later run can still add photos: a year or a place until the year ends, a month until the month ends, a trip until `max_gap_days` + 1 days after its last day. The app shows such a result as "so far". |
| `place` | Place name, for trips and places only. |

`feed/photos.tsv` holds one row per photo of a view: `result`, `view`,
`rank`, `fileid`, `score` and `keeper`. `keeper` is the top own photo
of the burst for a row of `delete`, else 0. It has the header also
without a row.
`test/golden/feed_columns.txt` and `test/golden/feed_keys.txt` hold the
columns and the keys. `params/feed.yaml` of the image sets the burst
rule and the motives of the feed. Its values and the template scopes
are starting values.

The feed covers each year of the manifest. A photo that has a preview
but no index row drops out until the index has its row. The run prints
the year and the number of such photos.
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

The engine estimates home per year from the GPS photos: the place with
photos in the most months. That fails when few photos at home carry a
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
with `--all-years`. `evaluate` and `feed` read the index only. When the
index lacks a photo that `evaluate` needs, it exits 2 and counts the
photos per year.

The index commits after each batch of 32 photos. `--deadline <s>` stops
the run after the batch that passes the deadline. The deadline counts
from the first batch, so each run indexes at least one batch. TERM
finishes the current batch, commits and exits 0. The next run goes on
there. The run prints the photos, the indexed photos and the photos to
index. Then it prints a line every 30 s with the photos done, the rate
and the minutes left.

A run of rueckschau starts `index` first, then `feed` for each user.
The backtest starts `evaluate`. To run a target by hand as the
Nextcloud user, set the variables of "Before you start" first. The
block uses the flags of `rueckschau-run.sh`, with the shared index in
`$STATE/index`:

```sh
ID=$(ncu podman exec -u www-data nextcloud-app php occ config:system:get instanceid)
STATE=$NCHOME/data/photosieve
engine() {
  ncu podman run --rm --cgroups=split --network=none --cap-drop=all \
    --security-opt=no-new-privileges --read-only --tmpfs /tmp:size=256m \
    --pids-limit=512 -e OMP_NUM_THREADS=3 -e HOME=/tmp \
    -e PHOTOSIEVE_INDEX_DIR=/index -v "$STATE/index:/index:Z" \
    -v "$NCHOME/data/data/appdata_$ID/preview:/previews:ro" \
    -v "$STATE:/state:Z" -v "$STATE/export:/state/export:ro" "$IMAGE" "$@"
}
ncu mkdir -p "$STATE/index"
```

The engine reads the manifest of the last export. The function runs a
target by hand, for example `engine evaluate`.

## Backtest

The backtest holds a shutdown inhibitor, so the staged reboot waits.

```sh
run0 systemd-run --unit=rueckschau-backtest --collect \
  systemd-inhibit --what=shutdown --who=rueckschau --why=backtest \
  systemd-run --machine=nextcloud@ --user --unit=rueckschau-run --wait --pipe --collect \
  -p KillMode=mixed -p RuntimeMaxSec=36h -p MemoryMax=2G -p CPUQuota=300% -p CPUWeight=20 \
  --setenv=RUECKSCHAU_IMAGE="$IMAGE" --setenv=RUECKSCHAU_USER="$NC_USER" \
  /var/services/nextcloud/bin/rueckschau-run.sh evaluate
```

The root gate closes after its timer, long before the backtest ends.
Open it again before each command below.

| Task | Command |
|---|---|
| Follow the log | `run0 journalctl -u rueckschau-backtest -f` |
| Stop a run started in the app | `run0 systemctl stop rueckschau@evaluate.service` |
| Stop | `run0 systemctl --machine=nextcloud@ --user stop rueckschau-run` |
| Read the result | `ncu sh -c 'cat ~/data/photosieve/evaluate/*.txt'` |

The last log line starts with `rueckschau: done evaluate`. The
variant has a table with the preview coverage per test year, the recall
of the model and of 3 baselines, and the verdict. Only a variant with
one photo per moment can pass. A stop sends TERM to the script only (`KillMode=mixed`). With the default
`KillMode`, TERM also ends the podman client, and the container keeps
running. The script stops the container and exits only when it is gone.
The stop takes up to 30 s, because `evaluate` does not handle TERM and
podman kills it after 30 s. No second run can start until then, also
during start-up. Only the target `index` handles TERM.
