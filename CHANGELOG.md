## v0.8.0 (2026-12-27)

### Feat

- write the day of each photo
- name the faces like the faces that have a name
- find the faces and rate the people of a scene
- let open eyes and smiles choose the best shot of a scene
- rewrite the engine as extract, rate, fit and compare

### Fix

- set the measured limit for a name by likeness
- accept a library with only tiny faces
- count only undated photos for the blocks of a motif
- keep a scene together when two phones shoot at once
- apply the first review round
- close the face model before Python ends
- fit the taste with one regression and grade scenes by quality

### Refactor

- keep every command in main
- hold all top level functions in the main module

## v0.7.0 (2026-12-26)

### BREAKING CHANGE

- remove params.yaml, the option --all-years and the
column score of photos.tsv. Contract 12.

### Feat

- add a result of the whole library with all weak shots

### Refactor

- shorten the docstrings of the engine
- move the scope rules to scopes.py and split the tests
- filter the rows of a year with YearData.take
- one run context for the taste check and the feed
- drop years, window, variant and the params file
- read each year from the manifest, drop split files
- rename motives.copy to motives.link
- drop the per_moment switch, move select to metrics
- inline the scope entry checks

## v0.6.0 (2026-12-25)

### Feat

- name a trip after each country it visits
- add collections of people and groups

### Fix

- show only photos of the group in its collection
- refuse people without a scope that takes them

## v0.5.1 (2026-12-24)

### Fix

- **ci**: name the image of a release after its tag

## v0.5.0 (2026-12-24)

### BREAKING CHANGE

- feed/photos.tsv has the columns etag and keeper_etag
after keeper. The engine reports contract 7.
- the engine has no target evaluate. scopes.yaml takes
only the key scopes; book_years and assisted_years stop the run with
exit 2. params/feed.yaml needs the block taste. The engine ignores the
blocks books and assisted of params.yaml.
- the manifest needs the column feed_favorite after own.
The engine reports contract 6.
- contract 5. The adapter needs the release that runs
only the targets index, feed, evaluate and contract.
- params/topk.yaml, event.yaml and motive.yaml and the
key variants of params.yaml go. The modules scenes and surprise, the
fitted event exponent and the measures of the motive variant go too.
- the target collection, the select/ files, the modules
collection and transparency, and the blocks collections and copies of
params.yaml go.
- the target import-npz and index.import_npz go. A state
with old cache files only must run the target index again.
- contract 4. photos.tsv has the column keeper, so the
adapter needs the matching release.
- the manifest has 15 columns and the contract is 3. An
adapter adds the column own to its export and checks contract 3.
- the contract number is 2. The new target and its
output files need an adapter that knows contract 2.
- the collection entries and the target change. Replace
the collections in params.yaml with the entries year and trips of the
template. The files move from select/<year>.* to select/<year>-year.*.
- the target <year> and the params keys k and embed are
gone. Run import-npz once, then index, then collection book.

### Feat

- group the photos by place and trip of all years
- **feed**: give each photo row its local time
- group the feed by trips and homes with a share of picks
- add the etags of the delete candidates in contract 7
- replace evaluate with the taste check of the feed
- add the manifest column feed_favorite in contract 6
- engine contract 5
- drop the variants topk, event and motive, surprise and scenes
- drop the target collection
- drop the target import-npz
- **feed**: strict copies join the view delete
- **feed**: name the keeper of each delete candidate
- **feed**: delete only own photos and keep the top own one
- **feed**: share the scope rules with the adapter as cases
- **feed**: run the feed for each user on one shared index
- **feed**: make the results of the scopes of one user
- print the contract of the targets and files
- pick each collection for one year, with a trips filter
- index the photo features and pick collections
- write the strict copies of a year
- **metrics**: backtest leaves one year out
- **select**: cap picks per scene
- **motives**: merge copies of a photo across events

### Fix

- keep a trip open until its first year is in the index
- keep the names of places and trips steady
- **feed**: find the copy of each large shot
- **feed**: take an export without photos
- **taste**: leave missing feed favorites out of the check
- **feed**: keep the last feed only while the index lost a year of it
- **feed**: train on the newest years with favorites of any kind
- **taste**: judge the bursts with a paired sign test
- **trips**: take the home of a year from its last 12 months
- **feed**: let the taste check wait for the index
- **feed**: keep the last feed over a thin index
- **feed**: keep the results open while the index lacks photos
- **feed**: show each motive of a part in best and picks
- **feed**: keep a photo with an unknown size out of delete
- **feed**: one verdict per photo and so-far results
- **feed**: keep the sharp and the large shot of each burst
- **feed**: keep the host window and trips out of user runs
- **feed**: write typed tables and fit one taste model
- **image**: put the scope template into the build context
- **collection**: name the template path for an old params.yaml
- **collection**: name the summary key size, as in the entry
- **collection**: point an old params.yaml to the template
- name the collection and its keys when an entry is bad
- a copy has the capture time of its keeper
- a copy has fewer pixels than its keeper
- list only copies that reach the limit
- reject a copies block that is no mapping
- no copies for unknown sizes and no code default for copies.cos
- **metrics**: assisted years later than the test year do not train it

### Refactor

- move the test data generator to the tests
- **metrics**: drop the baselines that decide nothing
- **run**: drop the checks of the start script
- **feed**: drop checks and fields that no run uses
- **models**: drop the ranker fields of the year run
- **run**: check the years of params.yaml with the user rule
- **feed**: drop the cover key that no reader uses
- **run**: write the extra files directly, share NAME
- split the ranking of a year out of plan
- reuse the pixel product of the keeper order
- name the engine env variables PHOTOSIEVE_*
- move the Nextcloud app and adapter out
- rename the engine package to photosieve
- **run**: drop the dead target argument of _used
- **run**: pass the target instead of a test flag
- **run**: share one number check across config checks
- **select**: make SceneCap a null object without scene keys

### Perf

- **feed**: write photos.tsv without a copy in memory
- **feed**: check for a lost year before the work
- **feed**: compare copies only inside a run of photos

## v0.4.0 (2026-12-13)

### Feat

- **motives**: fix tau at 0.9 in the config instead of a fit
- **metrics**: measure near picks and event cover in evaluate
- **run**: write the photos and shown files of a selection
- **models**: draw surprise picks inside the selection
- **models**: add the motive variant with fitted tau
- **run**: embed optional extra years after the target
- **engine**: replace DVC by a driver with a per-photo cache
- **engine**: report the embedding progress with an estimate
- **engine**: limit a year to a window of days

### Fix

- **host**: clear the job pid after each wait
- **host**: stop the inner units also after a manual stop
- **host**: send TERM only to the run script (KillMode=mixed)
- **host**: retry the stop until the container is gone
- **host**: stop the named engine and export containers on TERM
- **metrics**: decide the verdict on the reported margin
- **motives**: widen the float32 tolerance of the cut to 1e-5
- **motives**: merge float32 copies at the tau bound
- **run**: check embed and select.surprise in the config check
- **transparency**: replace the shown file whole
- **run**: read the embed years inside the config check
- **models**: plan a target year without previews as empty
- **models**: never draw a negative surprise budget
- **models**: check the training years in fit again
- **run**: read the manifest outside the config check
- **run**: one variant-name rule and one exit path
- **run**: accept only plain variant names and 4-digit years
- **run**: keep cached rows outside a window, load the model lazily
- **run**: recompute in full a cache file that cannot be read
- **entrypoint**: keep the state directory off sys.path
- **run**: require every used book year in years
- **run**: give an empty embedding the width of the embedder
- **run**: judge unreadable previews over the whole year list
- **host**: check for symlinks before the export too
- **engine**: time the progress from the loaded model
- **host**: check for symlinks before the engine run too
- **host**: count a failed tag add and go on in apply
- **sql**: count only favorite images and videos as not indexed
- **ci**: name the base images by tag for the image builder
- **host**: follow no symlink from the engine's state

### Refactor

- **metrics**: build the trip rule once per backtest
- **models**: pass the events down; plan replaces suggest
- **motives**: one linkage per event, inclusive cosine bound
- **models**: drop the double training check and a dead filter
- **run**: drop the fileid sort of both cache files
- **run**: sort both caches by fileid, empty typed quality
- **run**: build the embedder up front, require keep
- **run**: share the training checks with the engine
- **engine**: count the photos with a preview in one place
- **simulations**: drop the sort of rows that are already in order
- **models**: move the pick loop of select_events into a helper
- **trips**: split detect into away runs and trip rows
- **simulations**: split warm_taste into helpers

## v0.3.0 (2026-12-12)

### Feat

- **engine**: let params.yaml override the trip thresholds and fix the home
- **app**: show the trips of each year run
- **engine**: detect trips per year, report them and add the event variant

### Fix

- **host**: refuse an empty trips table
- **engine**: measure trips by the median distance, find home by months and report the trip rule

## v0.2.0 (2026-12-12)

### Feat

- **app**: withdraw a waiting request and tell write errors from a busy run
- **app**: admin section with the last run, the backtest and a run request
- **host**: bridge requests and status between the app and the host runs

### Fix

- **app**: tell a refused link from a busy run and show the detail in parentheses
- **host**: keep the failed trap until the last step and write with mktemp
- **host**: let a request wait while any run is active and name inner units per instance
- **app**: treat ranked as busy, publish requests with link and explain each state
- **host**: read the verdict from the report and word the apply summary
- **host**: skip a unit run while a run of the service user is active

## v0.1.0 (2026-12-12)

### Feat

- **pipeline**: keep the backtest table and the image values
- add the host run and apply scripts and the run unit
- add the engine and its DVC pipeline
- add the manifest export and the S1 inventory queries

### Fix

- **metrics**: count favorites without a preview in the backtest K
- **host**: mount the manifest read-only into the engine
- **host**: use the service home of the host in the example
- **models**: train with years without previews

### Refactor

- drop unused options of the engine
- **metrics**: rank the test year in blind_rank
