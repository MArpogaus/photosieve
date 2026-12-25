# Backlog

This file lists the open items only. Done work is in `CHANGELOG.md` and
in git.

A self-improving "Rückschau" for a Nextcloud photo library: one index of
each photo, and results that read it in different ways. The user's
favorites teach the ranking. The engine makes the feed of each user, and
the app rueckschau shows it.

## Scopes that do not exist yet

- **Place over time.** One place, a few photos per visit.
- **Topic.** A text query to the SigLIP 2 text tower.
- **Day out.** Each day outside the trips with many photos.
- **Range of dates.** The photos between two dates.
- **A hook in Memories** for an own view of results. Memories keeps its
  list of views in its code (`ClustersBackend/Manager.php`), so this
  needs a change upstream.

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
  - A step `place` after `index` searches the dated photos of all
    years for each undated photo:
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
  - Unplaced photos stay out of the suggestions.
  - Cost: nothing embeds again; the split by file time stays. The
    search over about 50 000 dated photos takes seconds per 1000
    undated photos.
  - Tests: the generator scrambles the dates of a share of photos, with
    its own random stream and unchanged output by default. Copies land in
    their true moment. Wrong placements stay under the calibrated share.
- **Prune the index.** Delete the rows of photos that left the manifests
  of all users. This happens when an admin deletes a user or a user
  turns the feed off. No page shows them, but the host keeps their features.
- **Stops of a trip.** Split a long trip by its towns or countries, and
  spread the picks over the stops.
- **Stable trip key.** The key of a trip is its first date. The app finds the
  decision of a trip again when an earlier photo moves that date. It loses the
  decision when the photos of the first day go. A key that survives this
  keeps the saved and hidden state of the trip.
- **Feed pages redesign.** The user plans a new design of the feed
  pages. Open points:
  - undo of a photo hide;
  - the error rows of the scopes form;
  - a hint on the button "Favorite": a favorite from the feed does not
    count in the taste check;
  - the text of "Hide": name the effect on the photo and the result;
  - the date of the last run on a result;
  - a grace time before a delete, and the delete view of a saved result;
  - sharper covers on a phone (a `srcset` with the 1024 preview).
- **Picks from the burst tops.** In taste mode before a burst pass, the
  pick and the best photo of one motive can differ. This needs shared
  photos in a burst. Take the picks from the burst tops and the favorites.
- **A cap for the number of results.** The adapter refuses a
  `photos.tsv` above 256 MiB. A user with 50
  scopes over 60,000 photos can pass it, and the feed then stays old.
  Cap
  the number in the engine and say so in the status.
- **Small photos.** Nextcloud makes no 1024 preview for a photo of 1024
  pixels or less, only the `max` preview. So the index never sees small
  messenger copies. Let the export fall back to the `max` preview.
- **A steady taste check.** Near the margin, the feed can change between
  taste and quality from week to week. After a pass, fall back only when
  the margin drops below half of the required margin.
- **PHP tests in CI.** The CI of rueckschau runs no test of the PHP code.
  Set up PHPUnit with a server and PostgreSQL before step 4.
- **Small points of the app.** The two feed files change in two moves,
  not in one step. After a database error, the list of favorites is empty instead of
  unreadable. The settings do not say that the files of group folders and
  external storages stay out.
- **A signing key of its own.** All images of the author share one key,
  so a leak in one repository signs an image for each of them. Give
  photosieve its own key, and let the host accept that key only for this
  image.
- **Junk in the trash review.** Screenshots, receipts and pocket shots
  as delete candidates. It needs the SigLIP 2 text tower or labels of
  the user.
- **Eyes check.** Face Landmarker blink scores on Recognize face boxes.
  It needs 3 to 5 more examples from the user and a read-only measure
  on the host before it changes picks.
- **Identical files.** In a library of 67,000 own photos, 8,123 files
  have the size, capture second and pixels of another file (32.6 GB).
  Most of them are in the same folder. They are weak shots already. A
  shortcut in "Clean up" can compare their content at the click and
  move all of them at once.
- **Messenger copies stay out.** The same library has only about 30
  smaller copies with another capture time (cosine at least 0.98, dHash
  distance at most 4). That is too few for a rule of their own.
- **Candidate models.** A pairwise favorite-over-sibling ranker, MMR,
  Recognize faces, MediaPipe eyes and smile, and object tags. Each needs
  an ablation that shows a gain.

## Open review findings

1. Unchecked until the first host run: the cgroup delegation of
   `MemoryMax` and `CPUQuota`, the effect of `OOMPolicy`, the memory peak.
