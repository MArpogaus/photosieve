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
| `years` | The years that `index` embeds without `--all-years`. A list of 1 to 100 unique 4-digit years, else every target exits 2. |
| `variant` | Variant of the taste check and of the taste score of the feed. A name has only the characters `a-z`, `0-9`, `_` and `-`. |
| `window` | Optional, for a run by hand. First and last day per year, for example `2026: [2026-11-06, 2026-11-25]`. The year keeps only these photos, also in `index`, for a quick look at one trip. The places and trips take the photos outside the window too. |

The nightly run of rueckschau checks `years`, but uses only `variant`. It takes each year of
the manifest, and the scopes of each user replace `window`.
The first `index` run embeds every photo, 40 to 80 min per year on the
host. A later run embeds only new or changed photos.

The variant file in the image (`params/<variant>.yaml`) holds the
settings of the variant. Change it only in a new image.

A favorite is a photo that you like. The favorites are the labels. A
book year is a year with at least `taste.min_favorites` favorites (50,
`params/feed.yaml`). A favorite that you made with the action
"favorite" of the feed does not count. The engine finds the book years
in the manifest; no list of years sets them. The taste check waits for
the index of each book year.

## Feed

The target `feed` makes the results of the scopes of one user. It reads
`scopes.yaml` in the state directory and writes `feed/results.json` and
`feed/photos.tsv`. The keys of `scopes.yaml` are optional:

| Key | Meaning |
|---|---|
| `scopes` | A list of 1 to 50 scopes. Without it, the user gets the 4 scopes of the template `/opt/photosieve/scopes.yaml`. |
| `people` | A list of at most 100 groups for the scopes by `people`, by default none. A group is a list of names, such as `[Ada, Bo]`. A photo belongs to it when it shows each of these people. The groups need a scope by `people`. |

Any other key stops the run with exit 2. With the file, the `window` of
`params.yaml` does not apply. Each scope has exactly these keys:

| Key | Meaning |
|---|---|
| `name` | Name of the scope, the first part of each result id. 1 to 32 of the characters `a-z`, `0-9`, `_` and `-`. No two entries share a name. |
| `by` | `year` makes one result per year, `trip` one per trip, and `place` one per place and year for the photos outside trips. A trip can span years. `people` makes one per group of `people` over all years. |
| `min_photos` | Minimum of photos of a part that makes a result: 1 or more. |
| `share` | Picks per result in percent of its motives, rounded up: 1 to 100. A result has at least 10 picks, or one per motive when it has fewer motives, and at most 500. |

Each result has 3 views. `best` holds the top photo of each motive
among the top photos of its bursts, the best first. `picks` holds the
`share` of `best`, in time order. It takes the favorites first. For a
trip, it then takes the best photo of each day without one, up to the
number of picks. The best of
the rest fill it. For people, the years take turns, each with its
favorites first. So a year with many photos does not take all picks.
`delete` holds the own photos of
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
outside the part. So a trip can show a photo of the day before it.
For people, each photo shows the group. A weak shot takes the place of a
keeper that does not. `delete` is empty: the other results show these photos.

When the stored taste check passed, one model trains on the `n_years`
newest years with at least `taste.min_favorites` favorites. The
favorites from the feed count here. Each year
then gets its taste score. Else, or when the fit fails, each year gets
the quality score. It ranks by sharpness and exposure; a face adds a
small bonus. The baseline `quality` of the taste check uses the same
score. Places and trips come from the own photos of the user
(`docs/design.md` 4.4). The field `score` of
each result names the score.

A result id is the name of the scope, a colon and a key. The key is the
year or the start date of the trip. A second trip of one date gets the suffix
`-2`. For a place it is the year and a hash of the name of its town. For
people it is a hash of their names, so another name gives another id. The
id of a year always stays. The id of a place stays while its most
frequent name stays. The id of a trip stays while
the first day of the trip keeps its photos. `feed/results.json` holds the key `results`, a list
with one entry per result:

| Key | Meaning |
|---|---|
| `id` | Result id. |
| `scope`, `by` | Name and grouping of the scope. |
| `year`, `key` | Year of the last day, and key of the part. |
| `start`, `end` | First and last day of the part, `YYYY-MM-DD`. |
| `photos`, `favorites` | Number of photos and of favorites of the part. |
| `score` | `taste` or `quality`. |
| `views` | Number of photos per view: `picks`, `best` and `delete`. |
| `open` | True while a later run can still add photos: a year or a place until the year ends, a trip until 3 days after its last day, people always. A result is also open while the index lacks photos of one of its years. The app shows such a result as "Still growing". |
| `place` | Name, for trips and places only. A trip has the name of the town with 80 % of its photos, else of each country with 20 % of its photos, such as `Italy, Greece`. A country with a place of everyday life stays out. A trip with the most photos in such a country has the name of its main town. |
| `people` | Names of the group, for people only, such as `Ada, Bo`. |

`feed/photos.tsv` holds one row per photo of a view: `result`, `view`,
`rank`, `fileid`, `score`, `keeper`, `etag`, `keeper_etag` and `taken`. In a row
of `delete`, `keeper` is the top own photo of the burst or the larger
copy; else it is 0. The two
etags are those of the photo and of its keeper in the manifest. They are
empty in the rows of the other views. `taken` is the local time of the
photo, `YYYY-MM-DD HH:MM:SS`. The file has the header also
without a row.
`test/golden/feed_columns.txt` and `test/golden/feed_keys.txt` hold the
columns and the keys. `params/feed.yaml` of the image sets the burst
rule and the motives of the feed. Its block `taste` sets
`min_favorites` (50) and `recheck_days` (7). These values and the
template scopes are starting values.

The feed covers each year of the manifest. A photo that has a preview
but no index row drops out until the index has its row. The run prints
the year and the number of such photos.

`feed` keeps the last feed when two things hold. The index lacks more
than 5 % of the photos with a preview, and it has no row for a year
of the last feed. The run then exits 1 and leaves `feed/results.json` and `feed/photos.tsv` as they are.
It prints one line to stderr, for example:

```
photosieve: the last feed stays: 9120 of 80000 photos have no index row, among them all photos of its years [2018, 2019]
```

This happens after a new version of the features, or when the index is
lost. The next `index` runs fill the index, newest year first, and the
feed goes on by itself. When the number of photos without an index row
does not fall from night to night, check the log of the `index` run with
`journalctl -u rueckschau-feed`.

For several users, give each user an own state directory. All states
can share one index: mount one directory for it and point
`PHOTOSIEVE_INDEX_DIR` to it. Run `index --all-years` once on one
manifest that joins the manifests of all users, each file once, or once
for each user.

## Places

Trips and places get a name only when Memories knows the places of the
photos. Without it, a trip has no name, and the scope `places` has no
result. Trip detection itself needs only the GPS positions. The places setup of
Memories downloads the boundary data once from GitHub. It stores the data
in the Nextcloud database, so the database and its backups grow. Then it
assigns the places of all photos. It needs no PostGIS. Run it on the
test VM first, then once on the host:

```sh
ncu podman exec -i -u www-data nextcloud-app php occ memories:places-setup
```

A second run asks before it downloads the data again.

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
year, the recall of the model and of the baseline, and 2 verdicts:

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
