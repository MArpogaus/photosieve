# %% Description
"""Driver: the index, the collections, the backtest and the feed.

``python -m photosieve.run <target>`` runs in the state directory. The
target ``index`` embeds and scores the new or changed photos of the years
in ``years``, or of each year of the manifest with ``--all-years``.
``collection <name> <year>`` and ``evaluate`` only read the index.
``import-npz`` moves the rows of the old cache files into the index.
``contract`` prints the contract number. ``feed`` makes the results of
the scopes in ``scopes.yaml`` for the user of the manifest.
"""

# %% Imports
import argparse
import contextlib
import functools
import json
import os
import re
import signal
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from photosieve import index
from photosieve.collection import NAME, Collection, find, pick
from photosieve.copies import copies
from photosieve.data import read_manifest, split_year, year_rows
from photosieve.features import make_embedder
from photosieve.feed import (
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
from photosieve.metrics import (
    backtest,
    backtest_training,
    backtest_years,
    check_backtest,
    report,
)
from photosieve.models import Ranker, check_training, fit, training_years
from photosieve.transparency import write_shown
from photosieve.trips import TripRule, table, with_overrides

# %% Globals
CONTRACT = 4


# %% Private helpers
def _names(params: dict, year: int, config: dict, target: str = "") -> list[int]:
    books = params["books"]["book_years"]
    n_years = int(config["train"]["n_years"])
    if target == "evaluate":
        return backtest_training(
            year, books, params["assisted"]["assisted_years"], n_years
        )
    return training_years(year, books, n_years)


def _window(windows: dict, year: int) -> tuple[str, str] | None:
    window = windows.get(year)
    return None if window is None else (str(window[0]), str(window[1]))


def _used(params: dict, targets: list[int], configs: dict) -> list[int]:
    names = (_names(params, t, c) for t in targets for c in configs.values())
    return sorted({*targets, *(n for group in names for n in group)})


def _favorites(manifest: pd.DataFrame, params: dict, year: int) -> int:
    rows = year_rows(manifest, year, _window(params["window"], year))
    return int((rows["favorite"] & (rows["preview"] != "")).sum())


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


def _check_surprise(configs: dict) -> None:
    for name, config in configs.items():
        share = config["select"].get("surprise", 0)
        _check_number(
            share, name, "select.surprise", lambda v: 0 <= v <= 1, "a number in 0..1"
        )


def _check_scene(configs: dict) -> None:
    for name, config in configs.items():
        select = config["select"]
        if "scene_gap_s" not in select and "per_scene" not in select:
            continue
        gap = select.get("scene_gap_s")
        _check_number(
            gap, name, "select.scene_gap_s", lambda v: v > 0, "a positive number"
        )
        cap = select.get("per_scene")
        _check_number(
            cap,
            name,
            "select.per_scene",
            lambda v: isinstance(v, int) and v > 0,
            "a positive integer",
        )


def _check_tau(configs: dict) -> None:
    for name, config in configs.items():
        if "motives" not in config:
            continue
        for key in ("tau", "copy"):
            _check_number(
                config["motives"].get(key),
                name,
                f"motives.{key}",
                lambda v: 0 < v <= 1,
                "a number in (0, 1]",
            )


def _check_copies(params: dict) -> None:
    block = params.get("copies")
    _check_number(
        block.get("cos") if isinstance(block, dict) else None,
        "params",
        "copies.cos",
        lambda v: 0 < v <= 1,
        "a number in (0, 1]",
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


def _with_user(params: dict, user: User) -> dict:
    if user.book_years is None or user.assisted_years is None:
        return params
    return {
        **{k: v for k, v in params.items() if k != "trips"},
        "window": {},
        "books": {**params["books"], "book_years": user.book_years},
        "assisted": {**params["assisted"], "assisted_years": user.assisted_years},
        "years": sorted({*params["years"], *user.book_years, *user.assisted_years}),
        "variants": [params["variant"]],
    }


def _check_names(names: list) -> None:
    bad = [n for n in names if not NAME.fullmatch(str(n))]
    if bad:
        raise ValueError(f"bad variant name {bad[0]!r}")


def _check_training(
    manifest: pd.DataFrame, params: dict, year: int, config: dict, target: str = ""
) -> None:
    names = _names(params, year, config, target)
    missing = [y for y in (year, *names) if y not in params["years"]]
    if missing:
        raise ValueError(f"{missing} must be in years {params['years']}")
    labeled = [n for n in names if _favorites(manifest, params, n)]
    check_training(names, labeled)


def _check_evaluate(manifest: pd.DataFrame, params: dict, configs: dict) -> None:
    books = params["books"]["book_years"]
    tests = check_backtest(books, params["assisted"]["assisted_years"])
    for config in configs.values():
        for year in tests:
            _check_training(manifest, params, year, config, "evaluate")


def _write(
    out: Path,
    name: str,
    ids: np.ndarray,
    summary: dict,
    photos: pd.DataFrame,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.txt").write_text("".join(f"{i}\n" for i in ids))
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
    photos.to_csv(out / f"{name}.photos.tsv", sep="\t", index=False)
    slot = photos.set_index("fileid")["slot"]
    write_shown(
        out / f"{name}.shown.tsv",
        ids,
        slot.loc[ids].to_numpy(),
        datetime.now(UTC).date().isoformat(),
    )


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


def _year(value: str) -> int:
    if not re.fullmatch(r"[0-9]{4}", value):
        raise argparse.ArgumentTypeError(f"not a 4-digit year: {value}")
    return int(value)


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


def select_collection(
    collection: Collection,
    year: int,
    state: Path,
    params: dict,
    config: dict,
    model: index.Model,
) -> int:
    """Pick the photos of one collection in one year and write its files.

    The files are ``select/<year>-<name>.txt``, ``.json``, ``.photos.tsv``,
    ``.shown.tsv`` (see :mod:`photosieve.transparency`) and ``.trips.txt``.
    The filter ``year`` also writes ``.copies.tsv`` (see
    :mod:`photosieve.copies`).

    Parameters
    ----------
    collection : Collection
        The collection.
    year : int
        Year of the photos.
    state : Path
        State directory with the split files and the index.
    params : dict
        Content of ``params.yaml``: ``books``, ``variant`` and ``copies.cos``.
    config : dict
        Variant config with the trip overrides.
    model : index.Model
        The current version of the features.

    Returns
    -------
    int
        0.
    """
    names = _names(params, year, config)
    years = {y: index.load_year(state, y, model) for y in {year, *names}}
    books = params["books"]["book_years"]
    ids, summary, photos = pick(years, year, collection, books, config)
    summary = {"variant": params["variant"], **summary}
    trips = table(year, summary["trips"], summary["outside_trips"])
    same = None
    if collection.filter == "year":
        target = years[year]
        same = copies(target.meta, target.emb, params["copies"]["cos"])
    out, name = state / "select", f"{year}-{collection.name}"
    _write(out, name, ids, summary, photos)
    (out / f"{name}.trips.txt").write_text(trips + "\n")
    if same is not None:
        same.to_csv(out / f"{name}.copies.tsv", sep="\t", index=False)
    print(
        f"collection {collection.name} {year}: {summary['selected']} of "
        f"{summary['ranked']} photos, {summary['kept_favorites']} of "
        f"{summary['favorites']} favorites kept, {len(summary['missing'])} "
        f"without preview, {len(summary['trips'])} trips"
    )
    return 0


def _passed(state: Path, variant: str) -> bool:
    path = state / "evaluate" / f"{variant}.json"
    try:
        return json.loads(path.read_text())["decision"]["pass"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
    state: Path, params: dict, config: dict, feed: dict, years: list[int],
    model: index.Model, scopes: list[Scope], today: date,
) -> int:  # fmt: skip
    """Make the results of the scopes and write the files of ``feed/``.

    When the last backtest of ``variant`` passed, one model trains on the
    ``n_years`` newest book years in ``years`` and gives each year the taste
    score. Else, or when the fit fails, each year gets the quality score
    (see :func:`photosieve.feed.quality_score`).

    Parameters
    ----------
    state : Path
        State directory with the split files and the index.
    params : dict
        Content of ``params.yaml``: ``books`` and ``variant``.
    config : dict
        Variant config with the trip overrides.
    feed : dict
        Content of ``params/feed.yaml``.
    years : list[int]
        Years with photos and split, the oldest first. A photo without an
        index row drops out of its year.
    model : index.Model
        The current version of the features.
    scopes : list[Scope]
        The scopes of the user.
    today : date
        The date of the run; a result whose period has not ended is
        ``open`` (see :func:`photosieve.feed.is_open`).

    Returns
    -------
    int
        0.
    """
    books = [y for y in years if y in params["books"]["book_years"]]
    n_years = int(config["train"]["n_years"])
    names = books[-n_years:] if _passed(state, params["variant"]) else []
    ranker = _ranker(state, names, config, model)
    kind = "quality" if ranker is None else "taste"
    gap = TripRule.from_config(config).max_gap_days
    results: list[dict] = []
    tables: list[pd.DataFrame] = []
    for year in years:
        target = index.load_year(state, year, model, partial=True)
        if ranker is None:
            score = quality_score(target.meta)
        else:
            score = ranker.score(target.meta, target.emb)[1]
        found, rows = year_results(structure(target, score, kind, config, feed), scopes)
        results += [{**r, "open": is_open(r, today, gap)} for r in found]
        tables.append(rows)
    out = state / "feed"
    out.mkdir(parents=True, exist_ok=True)
    photos = photo_table(tables).to_csv(sep="\t", index=False)
    (out / "photos.tsv").write_text(photos)
    (out / "results.json").write_text(json.dumps({"results": results}, indent=1))
    print(f"feed: {len(results)} results in {len(years)} years, score {kind}")
    return 0


def evaluate_variants(
    state: Path, params: dict, configs: dict, used: list[int], model: index.Model
) -> None:
    """Run the backtest of each variant and write ``evaluate/<variant>.{json,txt}``.

    Parameters
    ----------
    state : Path
        State directory with the split files and the index.
    params : dict
        Content of ``params.yaml``: ``books`` and ``assisted``.
    configs : dict
        Variant name to variant config with the trip overrides.
    used : list[int]
        Years to load: the test years and their training years.
    model : index.Model
        The current version of the features.
    """
    books = params["books"]["book_years"]
    assisted = params["assisted"]["assisted_years"]
    years = {y: index.load_year(state, y, model) for y in used}
    outdir = state / "evaluate"
    outdir.mkdir(parents=True, exist_ok=True)
    for name, config in configs.items():
        result = backtest(years, books, assisted, config)
        summary = {"variant": name, "trips": config.get("trips"), **result}
        (outdir / f"{name}.json").write_text(json.dumps(summary, indent=1))
        text = report(name, result)
        (outdir / f"{name}.txt").write_text(text + "\n")
        print(text)


def _configs(
    args: argparse.Namespace, params: dict, src: Path, manifest: pd.DataFrame
) -> tuple[dict, Collection | None]:
    evaluate = args.target == "evaluate"
    names = params["variants"] if evaluate else [params["variant"]]
    _check_names(names)
    configs = {
        n: with_overrides(
            yaml.safe_load((src / "params" / f"{n}.yaml").read_text()), params
        )
        for n in names
    }
    _check_copies(params)
    _check_surprise(configs)
    _check_tau(configs)
    _check_scene(configs)
    if evaluate:
        _check_evaluate(manifest, params, configs)
        return configs, None
    collection = find(params, args.name)
    _check_training(manifest, params, args.year, configs[params["variant"]])
    return configs, collection


def _unindexed(state: Path, used: list[int], model: index.Model) -> str:
    counts = {y: index.unindexed(state, y, model) for y in used}
    counts = {y: n for y, n in counts.items() if n}
    if not counts:
        return ""
    each = ", ".join(f"{y}: {n}" for y, n in counts.items())
    return (
        f"{sum(counts.values())} photos have no index row ({each}); "
        "run the target index first"
    )


def _all_years(manifest: pd.DataFrame) -> list[int]:
    return sorted(int(y) for y in manifest["year"].unique())


def _feed(
    manifest: pd.DataFrame,
    params: dict,
    src: Path,
    state: Path,
    model: index.Model,
    scopes: list[Scope],
) -> int:
    try:
        _check_names([params.get("variant")])
        config = with_overrides(
            yaml.safe_load((src / "params" / f"{params['variant']}.yaml").read_text()),
            params,
        )
    except ValueError as err:
        return _fail(err)
    feed = yaml.safe_load((src / "params" / "feed.yaml").read_text())
    years = []
    for year in _all_years(manifest):
        window = _window(params["window"], year)
        if not len(year_rows(manifest, year, window)):
            continue
        split(manifest, year, state, window)
        left = index.unindexed(state, year, model)
        if left:
            noun = "photo" if left == 1 else "photos"
            print(f"feed: {year} leaves out {left} {noun} without an index row")
        years.append(year)
    return make_feed(
        state,
        params,
        config,
        feed,
        years,
        model,
        scopes,
        datetime.now(UTC).astimezone().date(),
    )


def run(args: argparse.Namespace, src: Path, state: Path) -> int:
    """Run one target.

    Parameters
    ----------
    args : argparse.Namespace
        ``target`` (``index``, ``import-npz``, ``collection``, ``evaluate`` or
        ``feed``),
        ``deadline`` and ``all_years`` for ``index``, ``name`` and ``year``
        for ``collection``.
    src : Path
        Image directory with ``params/``.
    state : Path
        State directory with ``params.yaml`` and ``export/manifest.tsv``.

    Returns
    -------
    int
        0 on success, 2 when the config does not fit the target or a photo
        that the target needs has no index row.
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
    if args.target == "import-npz":
        with closing(index.connect(state, write=True)) as con:
            moved = index.import_npz(con, state, manifest, model)
        print(f"import-npz: {moved} rows")
        return 0
    try:
        user = _user(state, src)
    except ValueError as err:
        return _fail(err)
    params = _with_user(params, user)
    if args.target == "feed":
        return _feed(manifest, params, src, state, model, user.scopes)
    try:
        configs, collection = _configs(args, params, src, manifest)
    except ValueError as err:
        return _fail(err)
    targets = (
        backtest_years(
            params["books"]["book_years"], params["assisted"]["assisted_years"]
        )
        if collection is None
        else [args.year]
    )
    used = _used(params, targets, configs)
    for year in used:
        split(manifest, year, state, _window(params["window"], year))
    message = _unindexed(state, used, model)
    if message:
        return _fail(ValueError(message))
    if collection is None:
        evaluate_variants(state, params, configs, used, model)
        return 0
    return select_collection(
        collection, args.year, state, params, configs[params["variant"]], model
    )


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
    targets.add_parser("import-npz", help="move the old cache files into the index")
    chosen = targets.add_parser("collection", help="pick the photos of a collection")
    chosen.add_argument("name", help="name of an entry of collections")
    chosen.add_argument("year", type=_year, help="year of the photos")
    targets.add_parser("evaluate", help="run the backtest")
    targets.add_parser("feed", help="make the results of the scopes")
    targets.add_parser("contract", help="print the contract number")
    args = parser.parse_args(argv)
    if args.target == "contract":
        print(CONTRACT)
        return 0
    src = Path(os.environ.get("PHOTOSIEVE_SRC", "/opt/photosieve"))
    return run(args, src, Path.cwd())


if __name__ == "__main__":
    sys.exit(main())
