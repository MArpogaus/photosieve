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

## Principles

1. Data: the engine photosieve reads each photo once and keeps its
   features in the index. These are the embedding, the quality values,
   the time, the place, the faces and the favorite. The index holds a
   file once, also when several users see it.
2. Unit: the smallest unit is the motive, a group of photos of one
   event that look alike. A burst is a group of near-identical shots
   inside one motive.
3. Scope: a scope groups motives. Examples are a year, a trip (place
   and time), a person over the years, and a month with enough photos.
   More scopes can follow.
4. View: each scope has the same views, from the same score.
   - Picks: the best photos of the scope, by taste and quality, up to a
     size.
   - Best: the top photo of each motive or burst.
   - Delete candidates: the other own photos of a burst. Each names the
     top own photo of its burst as its keeper.
5. Score: the favorites of a user train the score of that user. Each
   view reads it, and no view trains a model of its own.
6. Reuse: a new scope or view is a new grouping or a new selection of this
   data, not a new algorithm. New data comes only for a missing fact,
   for example the person of a face.
7. Suggest only: a view only suggests. The user decides: a favorite, an
   album or the trash. Nothing goes to the trash without a click of the
   user.

## Requirements (draft 2026-12-16)

Rückschau works like the memories of the iOS and Google Photos apps,
with scopes that each user configures. The user answered the questions
of 2026-12-16; the open points follow at the end.

Users and photos:

1. Each Nextcloud user has an own Rückschau: own favorites, own score,
   own scopes and own results. No user sees the results of another user.
2. The Rückschau of a user holds the files of the user and the files
   that others share with the user.
3. A user with too few favorites gets a ranking by quality: sharpness,
   exposure and faces. The own score replaces it when the backtest of
   that user passes.

Scopes and views:

4. A scope is a config entry of the user: a name, a rule and its
   views. A rule combines building blocks: a time range, a trip, a
   place, a topic and a minimum of photos.
5. A time range is a year, a month or a range of dates. A topic is a
   text query to the image model.
6. A new scope from existing blocks needs no code and no release. A
   new block, for example people, needs code.
7. Each scope has the same views: the picks (size and spread), the best
   of each motive or burst, and the delete candidates.
8. A new user starts with a default set of scopes. The user edits the
   scopes in a form on the personal settings page. The app checks a
   config when it reads it, and an error names the entry and the key.
9. The first scopes are year, trips, months, place and topic. People
   come later.

Results:

10. Each nightly run refreshes the results from the index. No run
    embeds a photo again.
11. A result keeps its id across runs, so the decisions of the user
    stay.
12. A result is live until the user saves it as an album. The run never
    changes a saved album.
13. The user browses all results in a feed on a page of the app.
    Nothing comes to the user by push.
14. A saved album shows in Memories, also in its phone app.

Actions:

15. On a result, the user can favorite a photo, add it to an album or
    hide it. The user can also hide the result or save it as an album.
16. The decisions stay across runs. Only favorites train the score; a
    hidden photo does not.
17. A photo goes to the trash only on a click of the user, and only
    when the user owns the file. The checks of the copies review apply.
18. All data stays on the server.

Open:

- A hook in Memories for an own view of results. Memories keeps the
  list of its views in its code (`ClustersBackend/Manager.php`, 11.1.4),
  so this needs a change upstream.

## Concept

| Level | Holds | Built |
|---|---|---|
| L0 index | per photo: embedding, quality, time, position, place, faces, favorite | a nightly timer, only new or changed photos |
| L1 structure | moments, motives, scenes, trips, copies, people, places | each run, from the index; people also from a faces table |
| L2 taste | a model trained on the favorites | each run |
| L3 collection | a scope, a ranking, a size and a spread | each year run, one per collection |

A collection is a view of the same data. It never embeds again. In
`params.yaml`, the key `filter` of a collection names its scope.

| Collection | Scope | Ranking | Output |
|---|---|---|---|
| Year | one year | taste, one per motive | tag and album |
| Trips | each trip of the year | taste, spread over the days | one album per trip |
| Person over time | one named Recognize cluster | taste, a few per year | album (later) |
| Place over time | one place | taste, a few per visit | album (later) |
| Topic | a text query to the SigLIP 2 text tower | taste | album (later) |
| Month | each month of the year | taste | album (later) |
| Day out | each day outside the trips with many photos | taste | album (later) |

Only the favorites give a ground truth. The backtest measures how well
the model finds them in a year. The user reviews the albums in Memories.

The albums reset to the picks in each run (rueckschau `docs/design.md`
2.3).

## Plan (agreed 2026-12-14)

The redesign comes before the host migration. The host then installs
once, through the Ansible role of step 5.

### 1. Index (photosieve)

Done 2026-12-14, in the pull request `cloud/index-collections` to `dev`.
`docs/design.md` 3.2 and the section "Index" of `docs/operations.md`
describe it.

### 2. Collections (photosieve)

Done 2026-12-15, in the same pull request. Step 11 removed the
collections again.

### 3. Units (rueckschau)

A first part is in the pull request `cloud/collection-targets` of
rueckschau: its run script uses the targets of steps 1 and 2. The units
and the targets of the app stay.

- All units run in the systemd manager of the service user. No root
  units, no `/etc/rueckschau.env`, no `--machine=` hops.
- `rueckschau-index.timer` starts at 03:30, after the nightly reboot,
  with `RuntimeMaxSec=3h`. The first backfill runs as a one-off job.
- The feed timer of step 7 also starts at 03:30 and also indexes, and
  both runs lock the same state. One timer runs the index and then the
  feed. The feed run gets its own script, so no script switches modes.
- The 36 h run limit and the 37 h stale rule go away: a collection run
  takes minutes.

### 4. occ as the one interface (rueckschau)

- `occ rueckschau:export <user>` writes the manifest to stdout through
  the database connection of Nextcloud. The host needs no `psql` and
  no `podman exec` into the database. The export runs in a read-only
  transaction. It takes the shares as the feed export does. The faces
  come with "people" (see the end of the plan).
- `occ rueckschau:take-request` returns and removes a waiting request.
  A user timer runs it every 5 min and starts the run.
- `occ rueckschau:import <year>` reads the result files on stdin and
  checks them as the bridge does today. `occ rueckschau:feed <user>`
  does the same for the feed files of a user. `rueckschau-bridge.sh`
  goes away.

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
trash only, with protected folders. The admin pages stay admin only;
the feed and the scopes are pages of each user.
AppAPI stays out: HaRP holds the container socket, and manual-install
is for development only.

## Plan: the Rückschau feed (2026-12-16)

The user agreed to build it (2026-12-16). Own pages come first. A
request to Memories for a hook follows when the app is in the
Nextcloud app store.

### 6. Feed in the engine (photosieve)

Done 2026-12-16, in the pull request `cloud/feed-engine`. `docs/design.md`
3.3 holds the design.

- A new target `feed` runs for one user in the state directory of that
  user. It reads the manifest and `scopes.yaml`, and writes
  `feed/results.json` and `feed/photos.tsv`.
- A scope has a name, a grouping (`year`, `trip`, `month` or `place`),
  a minimum of photos and its views. A scope makes one result per
  year, trip, month or place.
- There are 3 views. `picks` has a size and a spread, like a
  collection. `best` is the top photo of each motive. `delete` is the
  other own photos of each burst, without favorites. The top own photo
  of each burst stays, also when a shared photo is better.
- Each run makes motives, also in the variant `moment`. A burst is the
  part of a moment inside one motive.
- The score is the taste score when the last backtest of the user
  passed. Else it is a quality score from sharpness, exposure and faces.
  `scopes.yaml` names the book years of the user.
- A result id holds the scope and the key of its group, so it stays
  across runs. The key of a place is a hash of its name.
- The collections `year` and `trips` stay until the follow-up of step 8
  replaces their pages.

### 7. Users (rueckschau)

Done 2026-12-22, in the pull requests `cloud/feed` and
`cloud/feed-pages` of rueckschau. It runs on the root timer and the
bridge of today. The user agreed on 2026-12-22 that steps 3, 4 and 5
come next and move the feed too.

- The export of a user holds the own files and the files that a user
  or a group share with the user.
- A run takes each user who turned Rückschau on. It runs the export
  per user, updates the index once on all exports, then runs the target
  `feed` per user. Each user has an own state directory.
- A nightly timer starts it; step 3 makes it a user unit. The index and
  the start of a backtest keep to 1 h on the host.

### 8. Feed pages (rueckschau)

Done 2026-12-22, in the pull request `cloud/feed-pages` of rueckschau.
The user plans a redesign of the pages (see "Later").

- A page of the user lists the results as cards, newest first. A filter
  shows the results of one scope. A card opens the photos of a view.
- The user can favorite a photo, add it to an album or hide it. The
  user can hide a result or save it as an album, and move delete
  candidates to the trash. The app keeps the hides and the saved
  results per user.
- A saved result becomes a normal album, and the run never changes it.
- A form on the personal settings page of each user holds the scopes.
  Each row is one scope: the name, the grouping, the minimum of photos,
  the size and the spread. Buttons add and remove a row. The app checks
  the rows with the rules of the engine. The run writes `scopes.yaml`
  from `occ rueckschau:user`. A shared test case covers both checks. A new user
  starts with the default scopes.
- The scope `year` replaces the year page and the albums of the year
  run. The copies review stays. This is a follow-up: the year page
  stays until then.

Next: the run on the real library, then steps 3, 4 and 5. Later: topics (the text tower of SigLIP 2 in the image),
people (the faces of Recognize per user) and a hook in Memories.

## Plan: after the architecture review (2026-12-22)

An architecture review of both repositories found gaps in the view
`delete` and wrong output in normal use. The user decided to fix them
and to cut the year run before steps 3 to 5. Then the units, `occ` and
the role carry the feed only.

### 9. Safe delete (both)

Done 2026-12-22, in the pull requests `cloud/feed-engine` and
`cloud/feed-pages` of rueckschau.

- The app moves a file to the trash through the normal delete of
  Nextcloud, so Photos, Memories, Activity and the audit log see it.
  When the trash refuses the file, Nextcloud deletes it for good. The
  app reports this outcome, and the docs say so. The app keeps a file
  that is larger than the trash takes, the one refusal that it can see
  before the delete.
- A photo in an album of any user is no delete candidate, as a favorite.
- A candidate never has more pixels than its keeper.
- Inside a burst, the quality score picks the keeper until a burst
  measure of the taste passes (step 12).
- The view `delete` shows each keeper next to its candidates.

### 10. Right output (photosieve)

Done 2026-12-22, in the pull requests `cloud/feed-engine` and
`cloud/feed-pages` of rueckschau. With the new baseline `quality`, the
margin of the synthetic backtest moves from +0.167 to +0.183.

- Home and trips come from the own photos of the user. Shared photos
  join by date.
- One quality score for the feed and the backtest. A face adds a small
  bonus, not a third of the score.
- A photo without an index row drops out; its year keeps its results.
- The tops of each motive and burst come once per year; each result
  filters them. So one photo has one verdict.
- The engine marks a result of a period that has not ended "so far"
  (key `open`). A trip stays open until `max_gap_days` + 1 days after
  its last day. The app shows it without Save and Hide until the period
  ends and refuses both on the server. Photo actions still work.

### 11. Feed only (both)

Done 2026-12-22, in the pull requests `cloud/feed-engine` and
`cloud/feed-pages` of rueckschau.

- The year run goes with its targets and the variants `topk`, `event`
  and `motive`. Surprise picks, the scene cap and `shown.tsv` go too.
  The year tag and albums, the admin year page, the request path and
  the copies page go.
- Strict copies (fewer pixels, near-equal embedding) join the view
  `delete` of each user under the pixel rule.
- The engine keeps the targets `index`, `feed` and `contract`. The
  target `evaluate` stays until step 12 replaces its gate.

### 12. Taste from data (both)

Done 2026-12-22, in the pull requests `cloud/feed-engine` and
`cloud/feed-pages` of rueckschau.

- A book year is a year with enough favorites; the form has no year
  lists.
- The export marks favorites that the user made in the feed. The test
  leaves them out as positives.
- The nightly fit checks its out-of-fold recall against the quality
  score of the feed. A burst measure counts how often a favorite ranks
  first in its burst.

### 13. Fixes of the second review (both)

Done 2026-12-22, in the pull requests `cloud/feed-engine` and
`cloud/feed-pages` of rueckschau. A second review of both repositories
found gaps in the learning, in the taste check and in a thin index.
Contract 7.

- The nightly fit trains on the newest years with enough favorites of
  any kind, so the taste keeps learning from the feed. The taste check
  still tests only on favorites from outside the feed.
- The burst measure is a paired sign test. It needs 100 bursts and `p`
  of at most 0.05.
- A result is open also while the index lacks photos of its year.
- The feed keeps the last feed while the index lacks more than 5 % of
  the photos and the new feed covers fewer years. A due taste check
  waits for the index of its book years. A verdict of another model
  counts as none.
- A part takes its picks and best photos from its own photos and from the
  keepers of its candidates. So a place never loses a motive whose top
  photo has no place.
- The home of a year comes from the 12 months that end at the last own
  GPS photo of the year.
- A photo with an unknown size is no delete candidate and no keeper.
- `feed/photos.tsv` holds the etags of each candidate and its keeper.
  The app compares them at the click.
- In rueckschau, the index leaves time for the feeds, and the oldest
  taste check goes first. A restored photo comes back into the feed.

The user keeps two repositories for now (2026-12-22). The run on the
real library comes after this step and before step 5. It sets the values
of `params/feed.yaml`.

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
- **Prune the index.** Delete the rows of photos that left the manifests
  of all users. This happens when an admin deletes a user or a user
  turns the feed off. No page shows them, but the host keeps their features.
- **Trips without a home.** A trip becomes a run of days at one place
  cluster of the GPS photos, wherever it is. Time at home then also
  splits into such groups, by a gap without photos or by month. The
  engine keeps collecting features only; the scopes keep the grouping.
- **Stable trip key.** Today a trip keeps its id while its first day
  keeps its photos. A key that survives the delete of that day keeps
  the saved and hidden state of the trip.
- **Feed pages redesign.** The user plans a new design of the feed
  pages. Open points:
  - undo of a photo hide;
  - the error rows of the scopes form;
  - a hint on the button "Favorite": a favorite from the feed does not
    count in the taste check;
  - sharper covers on a phone (a `srcset` with the 1024 preview).
- **Picks from the burst tops.** In taste mode before a burst pass, the
  pick and the best photo of one motive can differ. This needs shared
  photos in a burst. Take the picks from the burst tops and the favorites.
- **A cap for the number of results.** The adapter refuses a
  `results.json` above 1 MiB, about 2,850 results. A user with many
  scopes over many years can pass it, and the feed then stays old. Cap
  the number in the engine and say so in the status.
- **Leftovers of the year run.** `years`, `window`, `variant`, the
  `trips` block, the quota exponent and some generic helpers serve code
  that is gone. A state needs only the manifest and the scopes. Drop
  `params.yaml`, and join the manifest with the index in memory in place
  of the files in `split/`.
- **Small photos.** Nextcloud makes no 1024 preview for a photo of 1024
  pixels or less, only the `max` preview. So the index never sees small
  messenger copies. Let the export fall back to the `max` preview.
- **A steady taste check.** Near the margin, the feed can change between
  taste and quality from week to week. After a pass, fall back only when
  the margin drops below half of the required margin.
- **PHP tests in CI.** The CI of rueckschau runs no test of the PHP code.
  Set up PHPUnit with a server and PostgreSQL before step 4.
- **Small points of the app.** The journal file grows without a limit and
  has no reader. The two feed files change in two moves, not in one step.
  After a database error, the list of favorites is empty instead of
  unreadable. The settings do not say that the files of group folders and
  external storages stay out.
- **Junk in the trash review.** Screenshots, receipts and pocket shots
  as delete candidates. It needs the SigLIP 2 text tower or labels of
  the user.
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
2. Worker scope: decided by D9 of the feed. The run exports each user
   who turned the feed on and indexes the previews of all of them.
3. Results into app data: name allowlist, size cap, format check. The
   app reads the files in the data directory after it checks the user
   id and the name, and never renders them as HTML.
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
