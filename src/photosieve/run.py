# %% Description
"""Driver: the index and the feed.

``python -m photosieve.run <target>`` runs in the state directory. The
target ``index`` embeds and scores the new or changed photos of the years
in ``years``, or of each year of the manifest with ``--all-years``.
``contract`` prints the contract number. ``feed`` makes the results of
the scopes in ``scopes.yaml`` for the user of the manifest. With
``--check`` it first runs the taste check when the check is due.
"""

# %% Imports
import argparse
import contextlib
import functools
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yaml

from photosieve import index
from photosieve.data import read_manifest, split_year, year_rows
from photosieve.features import make_embedder
from photosieve.feed import (
    NAME,
    Scope,
    User,
    is_open,
    photo_table,
    quality_score,
    read_user,
    read_years,
    structure,
    year_results,
)
from photosieve.metrics import report, taste_check
from photosieve.models import Ranker, fit
from photosieve.trips import TripRule, with_overrides, year_rule

# %% Globals
CONTRACT = 7
TASTE_KEYS = ("min_favorites", "recheck_days")
MAX_MISSING = 0.05


# %% Classes
@dataclass(frozen=True)
class YearState:
    """What a feed run knows about one year before it loads the year.

    Attributes
    ----------
    photos : int
        Photos with a preview.
    missing : int
        Those of them without a current index row.
    rule : TripRule
        The trip rule with the home of the year.
    """

    photos: int
    missing: int
    rule: TripRule


# %% Private helpers
def _window(windows: dict, year: int) -> tuple[str, str] | None:
    window = windows.get(year)
    return None if window is None else (str(window[0]), str(window[1]))


def _fail(err: Exception) -> int:
    print(f"photosieve: {err}", file=sys.stderr)
    return 2


def _check_years(params: dict) -> None:
    if not read_years(params.get("years"), "years"):
        raise ValueError("years must not be empty")


def _check_number(
    value: object, name: str, key: str, ok: Callable[[float], bool], what: str
) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not ok(value):
        raise ValueError(f"{key} of {name} must be {what}")


def _check_copies(feed: dict) -> None:
    block = feed.get("copies")
    _check_number(
        block.get("cos") if isinstance(block, dict) else None,
        "feed",
        "copies.cos",
        lambda v: 0 < v <= 1,
        "a number in (0, 1]",
    )


def _check_taste(feed: dict) -> None:
    block = feed.get("taste")
    for key in TASTE_KEYS:
        _check_number(
            block.get(key) if isinstance(block, dict) else None,
            "feed",
            f"taste.{key}",
            lambda v: isinstance(v, int) and v > 0,
            "a positive integer",
        )


def _user(state: Path, src: Path) -> User:
    path = state / "scopes.yaml"
    template = yaml.safe_load((src / "scopes.yaml").read_text())
    if not path.is_file():
        return read_user(None, template)
    try:
        content = yaml.safe_load(path.read_text())
        return read_user({} if content is None else content, template)
    except (yaml.YAMLError, ValueError) as err:
        raise ValueError(f"scopes.yaml: {err}") from err


def _with_user(params: dict, state: Path) -> dict:
    if not (state / "scopes.yaml").is_file():
        return params
    return {**{k: v for k, v in params.items() if k != "trips"}, "window": {}}


def _check_names(names: list) -> None:
    bad = [n for n in names if not NAME.fullmatch(str(n))]
    if bad:
        raise ValueError(f"bad variant name {bad[0]!r}")


@contextlib.contextmanager
def _stopper(deadline: float | None) -> Iterator[Callable[[], bool]]:
    term: list[bool] = []
    start: list[float] = []

    def stop() -> bool:
        now = time.monotonic()
        start.append(now)
        return bool(term) or (deadline is not None and now - start[0] >= deadline)

    previous = signal.signal(signal.SIGTERM, lambda *_: term.append(True))
    try:
        yield stop
    finally:
        signal.signal(signal.SIGTERM, previous)


def _seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not 0 < seconds < float("inf"):
        raise argparse.ArgumentTypeError(f"not a positive number of seconds: {value}")
    return seconds


# %% Public functions
def split(
    manifest: pd.DataFrame, year: int, state: Path, window: tuple[str, str] | None
) -> None:
    """Write the list, meta and label files of one year and print a line.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`photosieve.data.read_manifest`.
    year : int
        Calendar year.
    state : Path
        State directory; the files go to ``split/``.
    window : tuple[str, str] | None
        First and last day to keep, or ``None`` for the whole year.
    """
    n = split_year(manifest, year, state / "split", window)
    extent = f" from {window[0]} to {window[1]}" if window else ""
    print(f"split {year}: {n} photos{extent}")


def index_photos(
    manifest: pd.DataFrame,
    params: dict,
    features: dict,
    state: Path,
    deadline: float | None = None,
    get_embedder: Callable[[], index.Embedder] | None = None,
) -> int:
    """Index the new or changed photos of every year in ``years``.

    A year with a ``window`` gives only the photos of its window. The run
    commits after each batch. A deadline or SIGTERM ends it after
    the current batch; the next run goes on from there. The deadline
    counts from the first batch, so each run indexes at least one batch.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`photosieve.data.read_manifest`.
    params : dict
        Content of ``params.yaml``: ``years`` and the optional ``window``.
    features : dict
        ``params/features.yaml``: ``embedder``, ``weights``, ``previews``,
        ``model_sha256`` and ``features_version``.
    state : Path
        State directory; the index is ``index.sqlite`` there, or in
        ``PHOTOSIEVE_INDEX_DIR`` when it is set.
    deadline : float | None, optional
        Seconds after the start of the first batch at which the run stops
        after the current batch. By default the run has no deadline.
    get_embedder : Callable[[], Embedder] | None, optional
        Builds the embedder; by default :func:`photosieve.features.make_embedder`
        with the values of ``features``.

    Returns
    -------
    int
        0, also after a stop.
    """
    if get_embedder is None:
        get_embedder = functools.cache(
            lambda: make_embedder(
                features["embedder"],
                Path(features["weights"]),
                features["model_sha256"],
            )
        )
    windows = params.get("window") or {}
    rows = pd.concat(
        [manifest.iloc[:0]]
        + [year_rows(manifest, y, _window(windows, y)) for y in params["years"]]
    )
    order = rows.sort_values(["year", "fileid"], ascending=[False, True])
    files = order[index.KEYS].reset_index(drop=True)
    start = time.monotonic()
    with _stopper(deadline) as stop, closing(index.connect(state, write=True)) as con:
        left = index.update(
            con, files, Path(features["previews"]), index.Model.of(features),
            get_embedder, stop,
        )  # fmt: skip
    took = time.monotonic() - start
    if left:
        print(f"index: stopped after {took:.0f} s; {left} photos left for the next run")
    else:
        print(f"index: done in {took:.0f} s")
    return 0


def book_years(manifest: pd.DataFrame, minimum: int, feed: bool = False) -> list[int]:
    """Return the book years: the years with enough favorites.

    A favorite that the user made in the feed does not count. With ``feed``
    it counts too: these years train the model of the feed. The count takes
    each photo of the year in the manifest, with or without a preview.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`photosieve.data.read_manifest`.
    minimum : int
        ``taste.min_favorites`` of ``params/feed.yaml``.
    feed : bool, optional
        Count the favorites that the user made in the feed, by default not.

    Returns
    -------
    list[int]
        The years with at least ``minimum`` such favorites, sorted.
    """
    liked = manifest["favorite"] & (feed | ~manifest["feed_favorite"])
    counts = manifest.loc[liked, "year"].value_counts()
    return sorted(int(y) for y in counts.index[counts >= minimum])


def _stored(state: Path, model: index.Model) -> object:
    try:
        verdict = json.loads((state / "feed" / "taste.json").read_text())
        return verdict if verdict["model"] == asdict(model) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _passes(verdict: object, key: str) -> bool:
    try:
        return verdict[key]["pass"] is True
    except (KeyError, TypeError):
        return False


def _due(stored: object, books: list[int], today: date, days: int) -> bool:
    try:
        age = (today - date.fromisoformat(stored["date"])).days
        return stored["book_years"] != books or age >= days
    except (KeyError, TypeError, ValueError):
        return True


def taste(
    state: Path, name: str, config: dict, feed: dict, years: dict[int, YearState],
    books: list[int], model: index.Model, today: date, check: bool,
) -> object:  # fmt: skip
    """Return the verdict of the taste check, after a new check when it is due.

    The check is due without ``feed/taste.json``, for other book years,
    for another ``model``, or when its ``date`` lies ``taste.recheck_days``
    or more before ``today``. Only ``check`` runs a due check. It replaces
    ``feed/taste.json`` and ``feed/taste.txt``. Too few book years or a fit
    that fails give a verdict that does not pass, with a ``reason``.
    Without ``check`` the stored verdict stays. It stays also while the index
    lacks more than ``MAX_MISSING`` of the photos of a book year. A stored
    verdict of another ``model`` counts as none.

    Parameters
    ----------
    state : Path
        State directory with the split files and the index.
    name : str
        Variant name, for the report.
    config : dict
        Variant config.
    feed : dict
        Content of ``params/feed.yaml``.
    years : dict[int, YearState]
        Years with photos and split.
    books : list[int]
        The book years among ``years``, see :func:`book_years`.
    model : index.Model
        The current version of the features.
    today : date
        The date of the run.
    check : bool
        Run a due check.

    Returns
    -------
    object
        The verdict (see :func:`photosieve.metrics.taste_check`) with
        ``date``, ``model`` and ``book_years``. It is the content of
        ``feed/taste.json``, or ``None`` without a verdict for ``model``.
    """
    stored = _stored(state, model)
    if not _due(stored, books, today, int(feed["taste"]["recheck_days"])):
        return stored
    if not check:
        print("feed: the taste check is due and waits for --check")
        return stored
    if any(years[y].missing > MAX_MISSING * years[y].photos for y in books):
        print("feed: the taste check is due and waits for the index")
        return stored
    loaded = {y: index.load_year(state, y, model, partial=True) for y in books}
    verdict = {"date": today.isoformat(), "model": asdict(model), "book_years": books}
    try:
        rules = {y: years[y].rule for y in books}
        verdict |= taste_check(loaded, config, feed, rules)
    except ValueError as err:
        verdict["reason"] = str(err)
        text = f"book years {books}: no taste check: {err}"
    else:
        text = report(name, verdict)
    out = state / "feed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "taste.json").write_text(json.dumps(verdict, indent=1))
    (out / "taste.txt").write_text(text + "\n")
    print(text)
    return verdict


def _last_years(state: Path) -> int:
    try:
        last = json.loads((state / "feed" / "results.json").read_text())
        return len({r["year"] for r in last["results"]})
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _ranker(
    state: Path, names: list[int], config: dict, model: index.Model
) -> Ranker | None:
    if not names:
        return None
    train = [index.load_year(state, n, model, partial=True) for n in names]
    try:
        return fit(train, config)
    except ValueError:
        return None


def make_feed(
    state: Path, config: dict, feed: dict, years: dict[int, YearState],
    training: list[int], model: index.Model, scopes: list[Scope], today: date,
    verdict: object,
) -> int:  # fmt: skip
    """Make the results of the scopes and write the files of ``feed/``.

    When the taste check passed, one model trains on the ``n_years``
    newest years of ``training`` and gives each year the taste score. The
    feed favorites are positives there. Else, or when the fit fails, each
    year gets the quality score (see :func:`photosieve.feed.quality_score`).
    With the taste score, the taste also picks the top photo of each burst
    when the burst measure passed.

    The last feed stays when the index lacks more than ``MAX_MISSING`` of the
    photos and the new feed covers fewer years than the last one.

    Parameters
    ----------
    state : Path
        State directory with the split files and the index.
    config : dict
        Variant config.
    feed : dict
        Content of ``params/feed.yaml``.
    years : dict[int, YearState]
        Years with photos and split, the oldest first. A photo without an
        index row drops out of its year, and each result of the year is
        ``open``.
    training : list[int]
        The years among ``years`` with enough favorites of any kind, the
        oldest first (see :func:`book_years` with ``feed``).
    model : index.Model
        The current version of the features.
    scopes : list[Scope]
        The scopes of the user.
    today : date
        The date of the run; a result whose period has not ended is
        ``open`` (see :func:`photosieve.feed.is_open`).
    verdict : object
        The verdict of the taste check (see :func:`taste`).

    Returns
    -------
    int
        0, or 1 when the last feed stays.
    """
    n_years = int(config["train"]["n_years"])
    names = training[-n_years:] if _passes(verdict, "decision") else []
    ranker = _ranker(state, names, config, model)
    kind = "quality" if ranker is None else "taste"
    bursts = ranker is not None and _passes(verdict, "burst")
    results: list[dict] = []
    tables: list[pd.DataFrame] = []
    for year, held in years.items():
        target = index.load_year(state, year, model, partial=True)
        if ranker is None:
            score = quality_score(target.meta)
        else:
            score = ranker.score(target.meta, target.emb)[1]
        s = structure(target, score, kind, held.rule, feed, bursts)
        found, rows = year_results(s, scopes)
        gap = held.rule.max_gap_days
        results += [
            {**r, "open": held.missing > 0 or is_open(r, today, gap)} for r in found
        ]
        tables.append(rows)
    missing = sum(held.missing for held in years.values())
    photos = sum(held.photos for held in years.values())
    covered, last = len({r["year"] for r in results}), _last_years(state)
    if missing > MAX_MISSING * photos and covered < last:
        print(
            f"photosieve: the last feed stays: {missing} of {photos} photos have no "
            f"index row; the new feed covers {covered} years, the last one {last}",
            file=sys.stderr,
        )
        return 1
    out = state / "feed"
    out.mkdir(parents=True, exist_ok=True)
    table = photo_table(tables).to_csv(sep="\t", index=False)
    (out / "photos.tsv").write_text(table)
    (out / "results.json").write_text(json.dumps({"results": results}, indent=1))
    print(f"feed: {len(results)} results in {len(years)} years, score {kind}")
    return 0


def _all_years(manifest: pd.DataFrame) -> list[int]:
    return sorted(int(y) for y in manifest["year"].unique())


def _year_states(
    manifest: pd.DataFrame, params: dict, state: Path, model: index.Model,
    rule: TripRule,
) -> dict[int, YearState]:  # fmt: skip
    years = {}
    for year in _all_years(manifest):
        window = _window(params["window"], year)
        rows = year_rows(manifest, year, window)
        if not len(rows):
            continue
        split(manifest, year, state, window)
        missing = index.unindexed(state, year, model)
        if missing:
            noun = "photo" if missing == 1 else "photos"
            print(f"feed: {year} leaves out {missing} {noun} without an index row")
        photos = int((rows["preview"] != "").sum())
        years[year] = YearState(photos, missing, year_rule(manifest, year, rule))
    return years


def _feed(
    manifest: pd.DataFrame,
    params: dict,
    src: Path,
    state: Path,
    model: index.Model,
    scopes: list[Scope],
    check: bool,
) -> int:
    try:
        _check_names([params.get("variant")])
        config = with_overrides(
            yaml.safe_load((src / "params" / f"{params['variant']}.yaml").read_text()),
            params,
        )
        feed = yaml.safe_load((src / "params" / "feed.yaml").read_text())
        _check_copies(feed)
        _check_taste(feed)
    except ValueError as err:
        return _fail(err)
    rule = TripRule.from_config(config)
    years = _year_states(manifest, params, state, model, rule)
    minimum = feed["taste"]["min_favorites"]
    books = [y for y in book_years(manifest, minimum) if y in years]
    training = [y for y in book_years(manifest, minimum, feed=True) if y in years]
    today = datetime.now(UTC).astimezone().date()
    verdict = taste(
        state, params["variant"], config, feed, years, books, model, today, check
    )
    return make_feed(
        state, config, feed, years, training, model, scopes, today, verdict
    )


def run(args: argparse.Namespace, src: Path, state: Path) -> int:
    """Run one target.

    Parameters
    ----------
    args : argparse.Namespace
        ``target`` (``index`` or ``feed``), ``deadline`` and ``all_years``
        for ``index``, ``check`` for ``feed``.
    src : Path
        Image directory with ``params/``.
    state : Path
        State directory with ``params.yaml`` and ``export/manifest.tsv``.

    Returns
    -------
    int
        0 on success, 1 when ``feed`` keeps the last feed (see
        :func:`make_feed`), 2 when the config does not fit the target.
    """
    params = yaml.safe_load((state / "params.yaml").read_text())
    params["window"] = params.get("window") or {}
    features = yaml.safe_load((src / "params" / "features.yaml").read_text())[
        "features"
    ]
    model = index.Model.of(features)
    manifest = read_manifest(state / "export" / "manifest.tsv")
    try:
        _check_years(params)
    except ValueError as err:
        return _fail(err)
    if args.target == "index":
        if args.all_years:
            params = {**params, "years": _all_years(manifest), "window": {}}
        return index_photos(manifest, params, features, state, args.deadline)
    try:
        user = _user(state, src)
    except ValueError as err:
        return _fail(err)
    params = _with_user(params, state)
    return _feed(manifest, params, src, state, model, user.scopes, args.check)


def main(argv: list[str] | None = None) -> int:
    """Parse the target and run it in the current directory.

    Parameters
    ----------
    argv : list[str] or None, optional
        Arguments; ``None`` reads ``sys.argv``. By default ``None``.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(prog="photosieve.run", description=__doc__)
    targets = parser.add_subparsers(dest="target", required=True)
    indexing = targets.add_parser("index", help="index new or changed photos")
    indexing.add_argument(
        "--deadline", type=_seconds, help="stop after the batch that passes it"
    )
    indexing.add_argument(
        "--all-years", action="store_true", help="index each year of the manifest"
    )
    feeding = targets.add_parser("feed", help="make the results of the scopes")
    feeding.add_argument(
        "--check", action="store_true", help="run the taste check when it is due"
    )
    targets.add_parser("contract", help="print the contract number")
    args = parser.parse_args(argv)
    if args.target == "contract":
        print(CONTRACT)
        return 0
    src = Path(os.environ.get("PHOTOSIEVE_SRC", "/opt/photosieve"))
    return run(args, src, Path.cwd())


if __name__ == "__main__":
    sys.exit(main())
