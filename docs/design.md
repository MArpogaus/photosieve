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
| `faces` | JSON list of `[x, y, width, height]`, as shares of the picture | no eyes and smile |
| `liked` | 1 for a favorite | 0 |

A wrong value or a table without photos stops the command, and the old output stays.

## Output

One row per photo with `id`, `version`, the groups, the grades and the weighted
grades. An empty field means "unknown" and never 0. The file appears under its
name only when it is complete.

The label of a motif or scene is the smallest `id` in it. The label of a place is
the smallest `id` of an own photo in it. The label of a trip is its first day,
with `-2` for a second trip that starts on that day.

| Group | Rule |
|---|---|
| `place` | photos around a common center, within about `radius_km` |
| `trip` | a run of own photos away from the places of everyday life; it spans a night or has no main place |
| `trip_source` | `time`, or `name` when only the file name gives the day |
| `motif` | photos of one day, or of one month of a trip, that all look alike; near copies of other days of the year join |
| `scene` | look-alike shots of one motif within `gap_s` seconds of each other |
| `duplicate` | the `id` of the original; empty for an original |
| `duplicate_source` | `time` (same moment), `undated` or `other` |

A place is regular in a month when it has photos in `regular_months` months of a year
around it. No setting names a home.

A photo without a day joins the motif of its closest dated photo when their
similarity is at least `link_cos`. It has no scene and no trip. When it is a
`duplicate` of a photo of a trip, the app can show it there as a copy.

`duplicate` is a hint. Two frames of one burst can pass its test. An app must
compare the content of the files before it selects one for deletion.

| Grade | Meaning, 0 to 100 |
|---|---|
| `sharpness` | share of the library that is less sharp |
| `exposure` | 100 minus the larger share of the pixels, black or white |
| `eyes` | share of the readable faces with open eyes; a smiling face counts as open |
| `smile` | share of the readable faces that smile |
| `taste` | share of the library that the taste model puts lower |
| `quality`, `shot`, `best` and own ones | weighted mean of other grades |

A weighted grade leaves out a missing grade. With `within: scene`, it compares only
the shots of one scene, and only by the grades that all of them have. So a face
that one shot lacks never decides. An app puts the favorites first, because a
favorite can change between two runs.

## Config

`src/photosieve/config.yaml` holds the limits and weights. A file for `--config`
names only the options that differ. A weighted grade can read another one. An
unknown name is an error. Safety rules are not in the config. They belong to the app that deletes files.

`compare` tests a config. It counts how often each grade puts a favorite on top of
its scene, beside what chance gives.

## Code

```
cli.py        arguments
main.py       extract, rate
config.py     the limits and weights
learn.py      fit, compare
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
`VERSION` of the feature, the file names of its models and the inputs it read. New
face positions thus recompute `faces` only. A photo that a feature cannot read gets another try in the next run.

## Taste

`fit` trains a logistic regression on the embedding, the sharpness and the
exposure. The other shots in the scene of a favorite are no counterexamples:
the user picked one shot of a scene that they like. Each year with enough favorites
is the test year once, and the model learns from the others. `fit` writes the
model only when it finds more favorites than `quality` does. Else it deletes the old
file, because that model no longer wins.

## Faces

The model misses small faces in a whole photo. It gets each face as a cut-out at
the position in the table, down to 24 pixels. So photosieve needs an app that finds
the faces, such as Recognize.
