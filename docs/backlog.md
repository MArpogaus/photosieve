# Backlog and next steps

## Goal

A self-improving "Rückschau" for a Nextcloud photo library. One index
holds the data of each photo. Collections read that index in different
ways. Examples are the best shots of a year or of a trip. Others are a
person or a place over the years, or a topic. The user's favorites teach the ranking.

A favorite is a photo that the user likes, not a book photo. The user
makes each book from an album of their own. Rückschau suggests albums
of a year and of its trips as a start for these albums (2026-12-15).

State 2026-12-14: on `dev` the engine writes the picks, the trips and
the strict copies of a year. The app rueckschau sets the tag, the
albums and the copies review. Both run end to end on the test VM. The
production host still runs the old `photobook` names.

## Concept

| Level | Holds | Built |
|---|---|---|
| L0 index | per photo: embedding, quality, time, position, place, faces, favorite | a nightly timer, only new or changed photos |
| L1 structure | moments, motives, scenes, trips, copies, people, places | each run, from the index |
| L2 taste | a model trained on the favorites | each run |
| L3 collection | a filter, a ranking, a size and a spread | each year run, one per collection |

A collection is a view of the same data. It never embeds again.

| Collection | Filter | Ranking | Output |
|---|---|---|---|
| Year | one year | taste, one per motive | tag and album |
| Trips | each trip of the year | taste, spread over the days | one album per trip |
| Person over time | one Recognize cluster | taste, a few per year | album (later) |
| Place over time | one place | taste, a few per visit | album (later) |
| Topic | a text query to the SigLIP 2 text tower | taste | album (later) |

Only the favorites give a ground truth. The backtest measures how well
the model finds them in a year. The user reviews the albums in Memories.

An album of a collection updates with each run until the user freezes
it. A frozen album never changes.

## Plan (agreed 2026-12-14)

The redesign comes before the host migration. The host then installs
once, through the Ansible role of step 4.

### 1. Index (photosieve)

Done 2026-12-14, in the pull request `cloud/index-collections` to `dev`.
`docs/design.md` 3.2 and the section "Index" of `docs/operations.md`
describe it.

### 2. Collections (photosieve)

Done 2026-12-15, in the same pull request. `docs/design.md` 3.1 and 3.3
and the section "Collections" of `docs/operations.md` describe it.

### 3. Units (rueckschau)

A first part is in the pull request `cloud/collection-targets` of
rueckschau: its run script uses the targets of steps 1 and 2. The units
and the targets of the app stay.

- All units run in the systemd manager of the service user. No root
  units, no `/etc/rueckschau.env`, no `--machine=` hops.
- `rueckschau-index.timer` starts at 03:30, after the nightly reboot,
  with `RuntimeMaxSec=3h`. The first backfill runs as a one-off job.
- The 36 h run limit and the 37 h stale rule go away: a collection run
  takes minutes.

### 4. occ as the one interface (rueckschau)

- `occ rueckschau:export <user>` writes the manifest to stdout through
  the database connection of Nextcloud. The host needs no `psql` and
  no `podman exec` into the database. The manifest gets the Recognize
  cluster ids of each photo.
- `occ rueckschau:take-request` returns and removes a waiting request.
  A user timer runs it every 5 min and starts the run.
- `occ rueckschau:import <year>` reads the result files on stdin and
  checks them as the bridge does today. `rueckschau-bridge.sh` goes
  away.

### 5. Install (rueckschau)

- An Ansible role in the rueckschau repo, pinned under
  `home-server/services/` like the other services. It creates the state
  subvolume and templates `params.yaml` from the role config. It
  installs the scripts and the user units, and copies the app into
  `custom_apps`.
- The image digest is a role default, so Renovate bumps it.
- `docs/install.md` keeps the role variables, the backtest gate and
  the trash notes only.
- Test on a fresh VM, then migrate the host once through the role.

### Kept on purpose

The engine runs without network and reads previews only. The taste
model has a backtest gate. Each pick has a reason. Deletes go to the
trash only, with protected folders. The app pages are admin only.
AppAPI stays out: HaRP holds the container socket, and manual-install
is for development only.

## Later

- **Undated photos.** Build it when `no_exif_date` is a relevant share
  of a year (2018: 4 237 of 7 130). Photos without an EXIF capture
  date (WhatsApp and other messengers strip it) get the file time from
  Memories, which can be years off.
  - Export a flag `dated`: the EXIF JSON of `oc_memories` has one of
    the keys Memories reads (`SubSecDateTimeOriginal`,
    `DateTimeOriginal`, `SubSecCreateDate`, `CreateDate`) with a date
    that does not start with `0000`. A regular expression on the text,
    so a broken JSON row cannot fail the export.
  - Undated photos never place by their date: no trip, no day event,
    no label in the year of their file time.
  - A step `place` after `embed` searches the dated photos of all
    years in `years` (no time window) for each undated photo:
    - copy: dHash distance at most 6 and cosine at least 0.9, mostly a
      messenger copy of a photo of the library;
    - similar: cosine at least a threshold. The threshold is the
      smallest calibrated value at which the nearest dated photo outside
      ±10 min lies in the same event (trip or day). This holds for at
      least 90 % of sampled dated photos. No threshold reaches 90 %: no such
      placements.
  - A placed photo takes the date of its match, so it joins that
    moment and its event. The engine never suggests a copy and its
    original together. Its favorite counts in that year.
  - Unplaced photos stay out of the suggestions; the year report
    counts them. Years outside `years` hold no matches.
  - Cost: nothing embeds again; the split by file time stays. The
    search over about 50 000 dated photos takes seconds per 1000
    undated photos.
  - Tests: the generator scrambles the dates of a share of photos, with
    its own random stream and unchanged output by default. Copies land in
    their true moment. Wrong placements stay under the calibrated share.
- **Trips over New Year.** Trip detection runs per year, so such a trip
  splits into two trips. Detect over the neighbouring year when a
  trip touches the year edge.
- **Albums of days out.** A filter `events` for the days outside trips
  with many photos, such as a party or a day out, with one album each.
- **Prune the index.** Delete the rows of photos that left the manifest.
  They cost disk space only.
- **Eyes check.** Face Landmarker blink scores on Recognize face boxes.
  It needs 3 to 5 more examples from the user and a read-only measure
  on the host before it changes picks.
- **More copies.** Exact duplicates with equal pixels, and messenger
  copies without a capture time.
- **Candidate variants from design 4.2:** pairwise favorite-over-sibling
  ranker, MMR, Recognize faces, MediaPipe eyes and smile, object tags.

## Security decisions (discuss with the user)

Research of Recognize, Memories, Face Recognition, Preview Generator,
AppAPI and Talk. Where no app gives a pattern, the defensive default:

1. DB: a role with `SELECT` on the read tables only, read-only by
   default (no reference).
2. Worker scope: export and previews of the configured user only.
3. Results into app data: name allowlist, size cap, format check; the
   app reads through `IAppData` and never renders them as HTML.
4. Web request to the host: root reads the request file without
   following links, at most 16 bytes, regular files only.
5. Tags and albums: restricted tag, add only, never remove what the
   user set (reference: Recognize).

## Open review findings

1. Unchecked until the first host run: the cgroup delegation of
   `MemoryMax` and `CPUQuota`, the memory peak.

## Learnings

- The time goes into embedding: about 0.4 s per photo on 3 threads.
  A year of the user holds 2 000 to 17 000 photos.
- The inventory of 2026-12-12: favorites per year are 0 to 44 up to
  2022, then 204 (2023), 560 (2024), 630 (2025). `oc_memories.exif`
  compares as text on the host.
- The host's `/etc/containers/policy.json` rejects every image it does
  not list. `ghcr.io/marpogaus` needs a signature for
  `marpogaus-cosign.pub`, the key of `cosign.pub`. A host build fails on
  the unlisted uv and python bases, so the CI image is the only path.
- `image-builder-action` resolves each `FROM` tag itself and refuses a
  `tag@digest` reference.
- A window holds no home photos, so the trips table of a window needs
  `trips.home`. The collection `trips` and the variant `event` use the
  trips.
