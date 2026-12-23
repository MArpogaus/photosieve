# Operations

Host commands for the index, step 1 (the backtest) and step 2 (the
yearly run). The design and its reasons are in `docs/design.md`.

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
| `years` | Every year that the index holds and a run may use: the book years and the years to select. A list of unique 4-digit years, else every target exits 2. The first `index` run embeds every photo of these years, 40 to 80 min per year on the host. A later run embeds only new or changed photos. |
| `books.book_years` | Years with complete favorites. A favorite is a photo that you like. These favorites are the labels. |
| `assisted.assisted_years` | Book years whose favorites came partly from these suggestions. They are no test years. A yearly run trains on them. In the backtest, they train only test years after them. |
| `variants` | Variants that the backtest compares. A name has only the characters `a-z`, `0-9`, `_` and `-`. |
| `variant` | Variant that the collections use. The name rule of `variants` applies. |
| `collections` | The collections that the target `collection <name> <year>` picks. See "Collections" below. |
| `window` | Optional. First and last day per year, for example `2026: [2026-11-06, 2026-11-25]`. The year keeps only these photos, also in `index`, for a quick look at one trip. Set `trips.home` with it: a window holds no home photos. |
| `copies.cos` | Smallest cosine of two strict copies, a number in (0, 1]; the template sets 0.98. |
| `trips` | Optional. Overrides the trip thresholds of the variants: `away_km` (50), `min_days` (2), `max_gap_days` (1), `cell_deg` (0.1) and `home` (`[lat, lon]`; empty estimates it per year). |

The variant files in the image (`params/<variant>.yaml`) hold the
settings of one variant. Change them only in a new image. A new variant
of the image joins the backtest only once you add it to `variants`. The variant
`motive` adds these rows to `event`:

| Key | Meaning |
|---|---|
| `motives.tau` | Smallest cosine inside a motive: a number in (0, 1] (0.9). A pair at exactly this value merges. |
| `motives.copy` | Smallest cosine of two photos of different events that makes their motives one: a number in (0, 1] (0.95). A pair at exactly this value merges. |
| `select.surprise` | Share of the free places for surprise picks (0.2 in `motive`, 0 when absent). A free place is one that kept favorites leave. Surprise picks are sharp shots of motives that the model did not pick. |
| `select.scene_gap_s` | Largest gap in seconds between two photos of one scene: a positive number (600). A gap of exactly this size joins. |
| `select.per_scene` | Most picks per scene, kept favorites included: a positive integer (2). Without `scene_gap_s` and `per_scene` there is no cap. The two keys go together. |

A test year is a book year that is not assisted. Its model trains on
the `train.n_years` other book years nearest to it, before or after.
It never trains on the test year itself or on an assisted year after
it. The backtest needs 2 test years. Each test year needs 2 training
years with favorites that have a preview. For a first test, list only
the 3 latest book years in both `years` and `book_years`: about one
night of embedding. Later runs reuse the index.

## Collections

A collection is one entry of `collections` in `params.yaml`. The target
`collection <name> <year>` picks its photos of one year from the index.
It writes `select/<year>-<name>.*`. Each entry has exactly these keys:

| Key | Meaning |
|---|---|
| `name` | Name of the collection, the argument of `collection <name> <year>`. Only `a-z`, `0-9`, `_` and `-`. No two entries share a name. |
| `filter` | `year` takes all photos of the year. `trips` takes each trip of the year on its own, as the trips table shows them. |
| `size` | Number of picks, kept favorites included: 1 to 500. For `trips`, the size holds per trip. |
| `spread` | `variant` picks the way the variant says: one photo per moment, event or motive. `days` gives each day an equal share, one photo per moment or motive. |

The template holds the two collections that rueckschau runs:

```yaml
collections:
- name: year
  filter: year
  size: 500
  spread: variant
- name: trips
  filter: trips
  size: 40
  spread: days
```

`year` holds the suggestions of the year: the tag and the album
`Rückschau <year>`. `trips` gives one album per trip, spread over its
days. Keep both names, because the run of rueckschau calls them.

Each collection ranks its whole year with the model of `variant`. Then
it picks in each part of its filter: the year, or each trip. Favorites
stay in the picks and count toward the size. A part with more favorites
than the size picks among its favorites only. A day can have fewer
moments than its share. Its free places go to the best photos of other
unused moments of the part. Thus a trip with few moments gets fewer
picks than the size. Each collection writes `select/<year>-<name>.txt`,
`.json`, `.photos.tsv`, `.shown.tsv` and `.trips.txt`. The filter `year`
also writes `.copies.tsv`. A trip ends at the end of its year: a trip
over New Year gives two trips, one per year.

## Places

Trips get a place name only when Memories knows the places of the
photos. Without it, the trips table shows the distance from home only;
trip detection itself needs only the GPS positions. The places setup of
Memories downloads the boundary data once from GitHub. It stores the data
in the Nextcloud database, so the database and its backups grow. Then it
assigns the places of all photos. It needs no PostGIS. Run it on the
test VM first, then once on the host:

```sh
ncu podman exec -i -u www-data nextcloud-app php occ memories:places-setup
```

A second run asks before it downloads the data again.

### When the trips table looks wrong

The engine estimates home per year from the GPS photos: the place with
photos in the most months. That fails when few photos at home carry a
position. Set what you know in the `trips` block of `params.yaml`:

| You see | Cause | Set |
|---|---|---|
| A trip at your home town, or your longest trip missing | Home has few GPS photos, or none (location off at home) | `home: [lat, lon]` of your home |
| Many 2-day trips to the same place | A commute or a weekend flat beyond 50 km | `away_km` above that distance |
| A known trip missing | Its photos carry a position only every few days | `max_gap_days` 2 or 3 |

## Index

The target `index` fills `index.sqlite` in the state directory. It
embeds and scores the new or changed photos of all years in `years`.
`collection` and `evaluate` read the index only. When the index lacks a
photo that they need, they exit 2 and count the photos per year.

The index commits after each batch of 32 photos. `--deadline <s>` stops
the run after the batch that passes the deadline. The deadline counts
from the first batch, so each run indexes at least one batch. TERM
finishes the current batch, commits and exits 0. The next run goes on
there. The run prints the photos, the indexed photos and the photos to
index. Then it prints a line every 30 s with the photos done, the rate
and the minutes left.

The one-off target `import-npz` moves the old cache files
`embed/<year>.npz` and `quality/<year>.feather` into the index. It takes
only rows of the current model hash and features version. The etag and
the preview path of a row must match the manifest. Then delete `embed/`
and `quality/` by hand.

A run of rueckschau starts `index` first. A year run then starts
`collection year <year>` and `collection trips <year>`. Step 1 starts
`evaluate`. When the state holds the folders `embed/` and `quality/`,
run `import-npz` once by hand as the Nextcloud user before the next run.
Set the variables of "Before you start" first. The block uses the flags
of `rueckschau-run.sh`:

```sh
ID=$(ncu podman exec -u www-data nextcloud-app php occ config:system:get instanceid)
STATE=$NCHOME/data/photosieve
engine() {
  ncu podman run --rm --cgroups=split --network=none --cap-drop=all \
    --security-opt=no-new-privileges --read-only --tmpfs /tmp:size=256m \
    --pids-limit=512 -e OMP_NUM_THREADS=3 -e HOME=/tmp \
    -v "$NCHOME/data/data/appdata_$ID/preview:/previews:ro" \
    -v "$STATE:/state:Z" -v "$STATE/export:/state/export:ro" "$IMAGE" "$@"
}
engine import-npz
```

The engine reads the manifest of the last export. The same function
runs other targets by hand, for example `engine collection trips 2026`.

## Step 1: backtest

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

The last log line starts with `rueckschau: done evaluate`. Each
variant has a table with the preview coverage per test year, the recall
of the model and of 3 baselines, and the verdict. The variant `motive`
also has the measures `near@0.80`, `near@0.85`, `near@0.90` and `events`
for its picks, for the picks of `moment` and for the favorites. The
recall of the table uses no surprise. Only the variants with one photo
per moment or motive (`moment`, `event`, `motive`) can pass. A stop
sends TERM to the script only (`KillMode=mixed`). With the default
`KillMode`, TERM also ends the podman client, and the container keeps
running. The script stops the container and exits only when it is gone.
The stop takes up to 30 s, because `evaluate` does not handle TERM and
podman kills it after 30 s. No second run can start until then, also
during start-up. Only the target `index` handles TERM.

## Step 2: yearly run

Step 2 needs the units of the install guide. A year run indexes the new
photos, then runs the collections `year` and `trips`. Each year, add the
new year to `years`. When the favorites of a year are complete, add the
year to `book_years`. Its favorites came partly from these suggestions,
so also add it to `assisted_years`. Else the next backtest tests on years
that the tool helped to pick. An assisted year is no test year.

| Task | Command |
|---|---|
| Start | "Suggest photos" in the app, or `run0 systemctl start --no-block rueckschau@<year>.service` |
| Follow the log | `run0 journalctl -u rueckschau@<year> -f` |
| Stop | `run0 systemctl stop rueckschau@<year>.service` |

The run exports the manifest and ranks the year. It sets the restricted
tag `rueckschau-<year>` and the album `Rückschau <year>`. It also finds
the trips of the year: runs of days away from home, by default more than
50 km. The collection `trips` picks the photos of each trip for the
album `Reise <start> bis <end>`. `select/<year>-trips.trips.txt` counts
these picks per trip, and the app shows the table.
`select/<year>-year.photos.tsv` lists every photo of the year with its
slot and the reason. `select/<year>-year.shown.tsv` lists each
suggestion with the date of its first run. A run only adds rows to it.
`select/<year>-year.copies.tsv` lists the strict copies of the year: one
group of two or more photos per keeper, with the columns `group`,
`fileid`, `keeper`, `cos`, `w` and `h`. A yearly run writes it; the
backtest does not. `copies.cos` in `params.yaml` sets the cosine limit.
The template sets `0.98`. The file lists only members whose `cos` to the
keeper reaches the limit. A member has fewer pixels than the keeper. A
favorite can be a member of a group. The app must not delete a favorite.
`select/<year>-year.json` in the state directory lists the trips and the
photos without a preview. Backfill them with `occ preview:generate-all`,
then run the year again. Review the suggestions in Memories, in the tag
`rueckschau-<year>` and in the albums. Mark the photos that you like as
favorites. Each run resets the albums of the app, so put the photos of a
book in an album of your own. A second run changes the tag only after
new photos, a new size or a new variant. When you do not need the tag,
remove it. Find its id with
`ncu podman exec -u www-data nextcloud-app php occ tag:list`. Then run
`ncu podman exec -u www-data nextcloud-app php occ tag:delete <id>`.
