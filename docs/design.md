# Design

photosieve extracts features of photos and uses them to group and grade the
photos. A view in an app is then a query on one table: a filter, a group and an
order. Trips, best and weakest photos are angles of the same data.

## Data flow

```
photos (folder or table) -> extract -> store (SQLite) -> rate -> grades.tsv
                                                      -> fit  -> taste.json -> rate --taste
                                                      -> compare (counts on the screen)
```

`extract` is slow and runs once per photo. `rate` reads the whole store and takes
minutes. So a change of a limit or a weight never reads a picture again.

## Input

A folder, or a tab-separated table with a header. The columns go by name and the
order is free. photosieve ignores other columns.

| Column | Meaning | When missing |
|---|---|---|
| `path` | image file, relative to the table; empty: no picture to read | required |
| `id` | identity of the photo | `path`; for a folder the path below it |
| `version` | changes when the file changes | empty; for a folder the file time |
| `taken` | local capture time, `YYYY-MM-DD HH:MM:SS`; empty when unknown | empty; for a folder from EXIF |
| `name` | original file name; it gives the day when `taken` is empty | name of `path` |
| `lat`, `lon` | position in degrees | empty; for a folder from EXIF |
| `width`, `height` | pixels of the original | empty; for a folder from the file |
| `own` | 1, or 0 for a photo of another person | 1 |
| `liked` | 1 for a favorite | 0 |

A wrong value or a table without photos stops the command, and the old output stays.

## Output

One row per photo with `id`, `version`, the groups, the grades and the weighted
grades. An empty field means "unknown" and never 0. The file appears under its
name only when it is complete.

The label of a motif or scene is the smallest `id` in it. The label of a place is
the smallest `id` of an own photo in it. The label of a trip is its first day,
with `-2` for a second trip that starts on that day.

## Models

| Model | Input | Result | Origin |
|---|---|---|---|
| SigLIP 2, ViT-B/16 | the picture at 224 x 224 pixels | 768 numbers | trained, in the image |
| YuNet | the picture within 1024 pixels | position, eyes, nose and mouth of each face | trained, in the image |
| MediaPipe Face Landmarker | one cut-out per face at 256 x 256 pixels | turn of the head, blink, smile | trained, in the image |
| ArcFace, ResNet-50 | one upright cut-out per face at 112 x 112 pixels | 512 numbers | trained, not in the image |
| logistic regression | embedding, sharpness and exposure | taste | `fit` trains it from the favorites |

The Containerfile pins its models by checksum. The usual weights of ArcFace are for
noncommercial research only, so you add that file yourself and name it in
`features.faces.identify`. Without it, the faces have no vector.

## Features

`extract` measures each photo once.

| Feature | Rule |
|---|---|
| `embedding` | the vector of SigLIP 2, scaled to length 1; the similarity of two photos is the cosine |
| `dhash` | 64 bits: is a pixel of the 9 x 8 gray picture brighter than its left neighbor? The distance is the number of different bits |
| `sharpness` | log variance of the Laplacian at 512 pixels |
| `exposure` | 1 minus the larger share of the pixels: below 3 % or above 97 % brightness |
| `faces` | per face the position, the turn and tilt of the head, the mean blink and the mean smile of both sides, and the vector |

The cut-out for the landmarker is twice as large as the face. A face is readable when the
landmarker gives a result. A face below 24 pixels gets a position only.

## Groups

`rate` makes the groups in this order. The names in code font are options, see
[Config](#config).

### Place

1. The own photos fall into cells of about 2 km.
2. The cells with photos on the most days become centers. A cell within `radius_km`
   of a center makes no new one.
3. Each own photo joins the closest center. A photo of another person joins only
   within `radius_km`.

### Trip

1. A place is regular in a month when it has photos in `regular_months` months of a
   window of 12 months around it. In a month without such a place, the place
   with the most months is regular. No setting names a home.
2. The own photos away from the regular places form runs. A run ends when the time
   to the next photo is longer than the limit in the table.
3. A run is a trip when it spans a night, or when no place holds `main_share` of its
   photos. A night ends at 5:00.
4. A trip needs `min_photos` photos with an embedding.
5. A photo without a position joins the trip of its time. When only the file name
   gives the day, `trip_source` is `name`, else `time`.

| Case | Limit |
|---|---|
| less than `near_km` from a regular place | 12 hours |
| farther away | 3 days and 1 day per 1000 km, at most `max_gap_days` |
| a photo at a regular place in between | 1 day per 200 km, at most 1 day |

### Motif

A motif holds photos that show the same thing.

1. An event is one day, or one month of a trip. In an event, all photos of a motif
   have a similarity of at least `min_cos` to each other.
2. Two motifs of different events of a year join when two of their photos reach
   `link_cos`.
3. A photo without a day joins the motif of its closest dated photo at `link_cos`.
   The other photos without a day form their own motifs.

### Scene

A scene holds the shots of one moment. Two shots of one motif that follow each other
join when both rules hold:

- At most `gap_s` seconds lie between them.
- At most `max_hamming` bits of `dhash` differ, or the similarity is at least
  `min_cos`.

A photo without a time has no scene.

### Duplicate

A copy and its original match in three ways: at most `max_hamming` different bits, a
similarity of at least `min_cos`, and an aspect ratio within `max_aspect`. An unknown
size does not exclude a match.

The original is an own photo with the most pixels, then one with a time, then the
smallest `id`. `duplicate` holds the `id` of the original and is empty for an original.
`duplicate_source` is `time` for times within `gap_s` seconds, else `undated` or
`other`.

`duplicate` is a hint. Two frames of one burst can pass its test. An app must
compare the content of the files before it selects one for deletion. When the
original of an undated copy lies in a trip, the app can show the copy there.

## Grades

Each grade goes from 0 to 100, and higher is better.

| Grade | Rule |
|---|---|
| `sharpness` | share of the library that is not sharper |
| `exposure` | the feature as a percentage |
| `eyes` | share of the people with open eyes who face the camera: blink at most `max_blink`, turn at most `max_yaw` degrees |
| `smile` | share of the people with a smile of at least `min_smile` |
| `taste` | share of the library that the taste model does not put higher |

The shot with the most readable faces says how many people a scene has. A person
whose face is missing in a shot fails there. A face smaller than `min_size` of the
largest one of the scene is in the background and does not count. A scene without
a readable face has no `eyes` and no `smile`.

A weighted grade is the weighted mean of other grades:

| Grade | Mean of | Use |
|---|---|---|
| `quality` | sharpness, exposure | any two photos |
| `shot` | quality, eyes, smile | the best shot of a scene |
| `best` | quality, taste | the order of a view |

- A missing grade stays out of the mean, so a landscape loses nothing.
- With `within: scene`, a grade counts only when all shots of the scene have it.

Example: shot A has quality 85, eyes 100 and smile 20, so its `shot` is 68. Shot B
has 80, 100 and 100, so 93. Shot B wins.

An app puts the favorites first, because a favorite can change between two runs.

### Limits of the grades

- `quality` is technical. A night shot or a wanted blur gets a low grade.
- In a scene, `smile` and `eyes` decide more often than `quality`, because they
  differ more between the shots.
- `eyes` tests the head and the lids. It does not see eyes that look elsewhere.
- A person who joins for one shot lowers the grades of the other shots.

## Config

`src/photosieve/config.yaml` holds the limits and weights. A file for `--config`
names only the options that differ. It can add a weighted grade, and a weighted
grade can read another one. An unknown name is an error. Safety rules are not in
the config. They belong to the app that deletes files.

| Option | Default |
|---|---|
| `groups.place.radius_km` | 10 |
| `groups.trip.regular_months` | 6 |
| `groups.trip.main_share` | 0.8 |
| `groups.trip.near_km` | 50 |
| `groups.trip.max_gap_days` | 14 |
| `groups.trip.min_photos` | 20 |
| `groups.motif.min_cos` | 0.9 |
| `groups.motif.link_cos` | 0.95 |
| `groups.scene.gap_s` | 30 |
| `groups.scene.max_hamming` | 8 |
| `groups.scene.min_cos` | 0.95 |
| `groups.duplicate.max_hamming` | 4 |
| `groups.duplicate.min_cos` | 0.98 |
| `groups.duplicate.max_aspect` | 0.01 |
| `groups.duplicate.gap_s` | 2 |
| `grades.eyes.max_blink` | 0.5 |
| `grades.eyes.max_yaw` | 25 |
| `grades.eyes.min_size` | 0.33 |
| `grades.smile.min_smile` | 0.75 |
| `grades.smile.min_size` | 0.33 |
| `weighted.quality.weights.sharpness` | 1 |
| `weighted.quality.weights.exposure` | 1 |
| `weighted.shot.within` | scene |
| `weighted.shot.weights.quality` | 1 |
| `weighted.shot.weights.eyes` | 1 |
| `weighted.shot.weights.smile` | 1 |
| `weighted.best.weights.quality` | 1 |
| `weighted.best.weights.taste` | 1 |
| `fit.taste.min_liked` | 50 |
| `fit.taste.min_years` | 3 |
| `fit.taste.min_gain` | 0.1 |
| `fit.taste.alpha` | 1000 |

`compare` tests a config. It counts how often each grade puts a favorite on top of
its scene, beside what chance gives.

## Code

```
cli.py        arguments
main.py       extract, rate, fit, compare
config.py     the limits and weights
photos.py     the table of the photos, and their pixels
store.py      the SQLite file
features/     photo -> value
groups/       table -> labels
grades/       table -> 0 to 100, or empty
```

Imports go down only. Each file in `features/`, `groups/` and `grades/` has a
public function with the name of the file. `extract` and `rate` go through the
dictionaries `FEATURES`, `GROUPS` and `GRADES`. `rate` then calls `taste` and
`weighted`. `test_style.py` checks the layout.

The store keeps one value per feature and photo. The key of a value holds the
`VERSION` of the feature, the file names of its models and the inputs it read. A
new face model thus recomputes `faces` only. A photo that a feature cannot read gets another try in the next run.

## Taste

`fit` trains the logistic regression with the strength `alpha`. A larger `alpha` keeps the
model simpler. The other shots in the scene of a favorite are no counterexamples:
the user picked one shot of a scene that they like.

Each year with `min_liked` favorites is the test year once, and the model learns from
the others. The test needs `min_years` such years. It counts the favorites among the
best photos, one per scene and twice as many as there are favorites. `fit` writes the
model only when it finds `min_gain` more of the favorites than `quality` does. Else it
deletes the old file, because that model no longer wins. Without a model, `taste` is
empty and `best` equals `quality`.
