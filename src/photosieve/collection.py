# %% Description
"""Collections: named selections that read the index in different ways.

A collection is one entry of ``collections`` in ``params.yaml``: a name, a
filter, a size and a spread rule. The target ``collection <name> <year>``
picks among the photos of one year. The filter ``year`` takes all photos
of the year. The filter ``trips`` takes each trip of the year on its own,
and the size then holds per trip. The spread rule ``variant`` picks the way
the variant of the run says. The rule ``days`` gives each day an equal
share of the size, one photo per moment or motive. Favorites stay in the
picks and count toward the size. A filter with more favorites than the
size picks among its favorites only.
"""

# %% Imports
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from photosieve.data import YearData
from photosieve.models import (
    K_MAX,
    Ranked,
    choose_slots,
    motive_info,
    rank,
    scene_info,
    select_events,
    trip_summary,
)
from photosieve.scenes import scene_of
from photosieve.transparency import photos_table
from photosieve.trips import day_of, trip_of

# %% Globals
FIELDS = ("name", "filter", "size", "spread")
FILTERS = ("year", "trips")
SPREADS = ("variant", "days")
NAME = re.compile(r"[a-z0-9_-]+")


# %% Classes
@dataclass(frozen=True)
class Collection:
    """One entry of ``collections`` in ``params.yaml``.

    Attributes
    ----------
    name : str
        Name of the collection, the argument of the target ``collection``.
    filter : str
        ``year`` for all photos of the year, ``trips`` for each trip.
    size : int
        Number of picks, kept favorites included; per trip for ``trips``.
    spread : str
        ``variant`` or ``days``.
    """

    name: str
    filter: str
    size: int
    spread: str


# %% Private helpers
def _entry(entry: object) -> Collection:
    keys = sorted(map(str, entry)) if isinstance(entry, dict) else []
    if keys != sorted(FIELDS):
        name = entry.get("name") if isinstance(entry, dict) else None
        raise ValueError(
            f"collection {name!r} needs exactly the keys {', '.join(FIELDS)}; "
            f"it has {', '.join(keys) or 'none'}"
        )
    name = str(entry["name"])
    if not NAME.fullmatch(name):
        raise ValueError(f"bad collection name {name!r}")
    if entry["filter"] not in FILTERS:
        raise ValueError(f"filter of collection {name} must be year or trips")
    size = entry["size"]
    if type(size) is not int or not 1 <= size <= K_MAX:
        raise ValueError(f"size of collection {name} must be in 1..{K_MAX}")
    if entry["spread"] not in SPREADS:
        raise ValueError(f"spread of collection {name} must be variant or days")
    return Collection(name, entry["filter"], size, entry["spread"])


def _parts(ranked: Ranked, collection: Collection) -> list[np.ndarray]:
    if collection.filter == "year":
        return [np.ones(len(ranked.target.fileid), dtype=bool)]
    trip = trip_of(ranked.target.meta, ranked.trips)
    return [trip == i for i in range(len(ranked.trips))]


def _choose(
    ranked: Ranked, rows: np.ndarray, collection: Collection, config: dict
) -> tuple[np.ndarray, np.ndarray]:
    target, k = ranked.target, collection.size
    favorite = rows & target.favorite
    over = int(favorite.sum()) > k
    if over:
        rows = favorite
    keep = np.zeros(0, np.int64) if over else target.fileid[favorite]
    meta = target.meta[rows].reset_index(drop=True)
    score, group = ranked.score[rows], ranked.group[rows]
    if collection.spread == "variant":
        _, event = np.unique(ranked.event[rows], return_inverse=True)
        ids, slots = choose_slots(
            ranked.ranker, meta, score, group, event, k, config, keep, target.year
        )
    else:
        _, day = np.unique(day_of(meta), return_inverse=True)
        ids = select_events(
            meta["fileid"].to_numpy(), score, group, day, k, 0.0, keep,
            *scene_of(meta, config),
        )  # fmt: skip
        slots = np.asarray(["kept"] * len(keep) + ["exploit"] * (len(ids) - len(keep)))
    if over:
        slots = np.full(len(ids), "kept")
    return ids, slots.astype(str)


# %% Public functions
def find(params: dict, name: str) -> Collection:
    """Check the ``collections`` block of ``params.yaml`` and return one entry.

    Parameters
    ----------
    params : dict
        Content of ``params.yaml``.
    name : str
        Name of the collection.

    Returns
    -------
    Collection
        The entry named ``name``.

    Raises
    ------
    ValueError
        If the block is no list of entries, an entry is malformed, two
        entries share a name, or no entry has ``name``.
    """
    block = params.get("collections")
    if not isinstance(block, list) or not block:
        raise ValueError(
            "collections must be a list of entries; add the block collections "
            "of the template /opt/photosieve/params.yaml"
        )
    found = [_entry(entry) for entry in block]
    names = [c.name for c in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"two collections have the name {twice[0]!r}")
    for collection in found:
        if collection.name == name:
            return collection
    raise ValueError(f"no collection {name!r}; the collections are {', '.join(names)}")


def pick(
    years: dict[int, YearData],
    year: int,
    collection: Collection,
    book_years: list[int],
    config: dict,
) -> tuple[np.ndarray, dict, pd.DataFrame]:
    """Pick the photos of one collection in one year.

    The collection ranks the whole year, then picks in each part of its
    filter: the year, or each trip.

    Parameters
    ----------
    years : dict[int, YearData]
        Loaded years; must hold ``year`` and its training years.
    year : int
        Year of the photos.
    collection : Collection
        The collection.
    book_years : list[int]
        Years whose favorites train the model.
    config : dict
        Variant config with the trip overrides.

    Returns
    -------
    tuple[np.ndarray, dict, pd.DataFrame]
        Fileids, the summary and the table of the photos of the filter (see
        :func:`photosieve.transparency.photos_table`).

    Raises
    ------
    ValueError
        If a check of :func:`photosieve.models.rank` fails.
    """
    ranked = rank(years, year, book_years, config)
    target, ranker = ranked.target, ranked.ranker
    parts = _parts(ranked, collection)
    chosen = [_choose(ranked, rows, collection, config) for rows in parts]
    ids = np.concatenate([np.zeros(0, np.int64), *(c[0] for c in chosen)])
    slots = np.concatenate([np.zeros(0, str), *(c[1] for c in chosen)])
    rows = np.logical_or.reduce([np.zeros(len(target.fileid), bool), *parts])
    whole = collection.filter == "year"
    summary = {
        "collection": collection.name,
        "filter": collection.filter,
        "year": year,
        "spread": collection.spread,
        "size": collection.size,
        "selected": len(ids),
        "favorites": int((rows & target.favorite).sum()),
        "kept_favorites": int(np.isin(ids, target.fileid[target.favorite]).sum()),
        "ranked": int(rows.sum()),
        "missing": target.missing.tolist(),
        "training_years": ranker.years,
        "moment_rule": ranker.rule.__dict__,
        "moments": len(np.unique(ranked.moment[rows])),
        **motive_info(ranker, ranked.group[rows]),
        **scene_info(config),
        "alpha": ranker.alpha,
        "exponent": ranker.exponent,
        **trip_summary(target.meta, ids, config),
    }
    meta = target.meta[rows].reset_index(drop=True)
    table = photos_table(
        meta,
        ranked.score[rows],
        ranked.moment[rows],
        ranked.group[rows],
        ranked.event[rows],
        trip_of(target.meta, ranked.trips)[rows],
        ids,
        slots,
        target.missing if whole else np.zeros(0, np.int64),
        ranker.tau is not None,
        *scene_of(meta, config),
    )
    return ids, summary, table
