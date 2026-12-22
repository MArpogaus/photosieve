# %% Description
"""Recall metrics, baselines and the taste check.

The taste check leaves one book year out. It compares the model with the
quality score of the feed in 2 measures: the recall of the favorites,
and a sign test on the bursts whose top photo is a favorite. The rows of
the favorites that the user made in the feed leave the check: they echo
the order of the feed.
"""

# %% Imports
from dataclasses import replace
from math import comb

import numpy as np
import pandas as pd

from photosieve.data import YearData
from photosieve.feed import Structure, quality_score, structure
from photosieve.models import Ranker, fit, select
from photosieve.trips import TripRule

# %% Globals
RANDOM_REPEATS = 20
PASS_MARGIN = 0.10
DECISION = "recall@2fav"
BASELINE = "quality"
MIN_BOOK_YEARS = 3
BURST_MIN = 100
BURST_P = 0.05
LEGEND = (
    "means over the test years; recall: share of the favorites picked; "
    "mrecall: share of the moments with a favorite that have a pick; "
    "@2fav: K = 2 x favorites; @fav: K = favorites"
)


# %% Private helpers
def _column_order(metric: str) -> tuple[bool, bool]:
    family, k = metric.split("@")
    return family != "recall", k != "2fav"


def _without_feed(target: YearData) -> YearData:
    if not target.feed_favorite.any():
        return target
    keep = ~target.feed_favorite
    return replace(
        target,
        meta=target.meta[keep].reset_index(drop=True),
        emb=target.emb[keep],
        favorite=target.favorite[keep],
        feed_favorite=target.feed_favorite[keep],
    )


def _firsts(
    rows: np.ndarray, group: np.ndarray, fileid: np.ndarray, score: np.ndarray
) -> np.ndarray:
    order = rows[np.lexsort((fileid[rows], -score[rows], group[rows]))]
    first = np.r_[True, group[order][1:] != group[order][:-1]]
    return order[first[: len(order)]]


def _verdict(passed: bool) -> str:
    return "pass" if passed else "fail"


# %% Public functions
def recall(selected: np.ndarray, positives: np.ndarray) -> float:
    """Share of positives that were selected.

    Parameters
    ----------
    selected : np.ndarray
        Selected fileids.
    positives : np.ndarray
        Favorite fileids.

    Returns
    -------
    float
        Recall; NaN without positives.
    """
    if len(positives) == 0:
        return float("nan")
    return float(np.isin(positives, selected).mean())


def moment_recall(
    selected: np.ndarray, positives: np.ndarray, fileid: np.ndarray, moment: np.ndarray
) -> float:
    """Share of moments with a favorite in which something was selected.

    Parameters
    ----------
    selected : np.ndarray
        Selected fileids.
    positives : np.ndarray
        Favorite fileids.
    fileid : np.ndarray
        All fileids of the year.
    moment : np.ndarray
        Moment label per fileid.

    Returns
    -------
    float
        Moment recall; NaN without positives.
    """
    fav_moments = np.unique(moment[np.isin(fileid, positives)])
    if len(fav_moments) == 0:
        return float("nan")
    hit = np.unique(moment[np.isin(fileid, selected)])
    return float(np.isin(fav_moments, hit).mean())


def baseline_random(fileid: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Pick ``k`` photos uniformly at random.

    Parameters
    ----------
    fileid : np.ndarray
        Fileids.
    k : int
        Number of photos.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Selected fileids.
    """
    rng = np.random.default_rng(seed)
    return rng.choice(fileid, size=min(k, len(fileid)), replace=False)


def baseline_time(fileid: np.ndarray, moment: np.ndarray, k: int) -> np.ndarray:
    """Pick moments evenly spread in time, the middle photo of each.

    Parameters
    ----------
    fileid : np.ndarray
        Fileids sorted by time.
    moment : np.ndarray
        Moment labels, increasing in time.
    k : int
        Number of photos; at most one per moment.

    Returns
    -------
    np.ndarray
        Selected fileids.
    """
    if len(fileid) == 0:
        return fileid[:0]
    n_moments = int(moment.max()) + 1
    picked = np.unique(np.linspace(0, n_moments - 1, min(k, n_moments)).round())
    starts = np.searchsorted(moment, picked, side="left")
    ends = np.searchsorted(moment, picked, side="right")
    return fileid[(starts + ends - 1) // 2]


def baseline_quality(meta: pd.DataFrame, moment: np.ndarray, k: int) -> np.ndarray:
    """Pick the photos with the best quality score, at most one per moment.

    The score is the one of the feed (:func:`photosieve.feed.quality_score`),
    so the taste check compares the taste with the order that it replaces.

    Parameters
    ----------
    meta : pd.DataFrame
        Quality columns, rows in moment order.
    moment : np.ndarray
        Moment labels.
    k : int
        Number of photos.

    Returns
    -------
    np.ndarray
        Selected fileids.
    """
    score = quality_score(meta)
    return select(meta["fileid"].to_numpy(), score, moment, k, per_moment=True)


def training_years(year: int, book_years: list[int], n_years: int) -> list[int]:
    """Return the ``n_years`` book years nearest to ``year``, before or after.

    Parameters
    ----------
    year : int
        Test year.
    book_years : list[int]
        Years with enough favorites.
    n_years : int
        Most training years.

    Returns
    -------
    list[int]
        Sorted training years; ``year`` is never one of them. At equal
        distance the earlier year comes first.
    """
    others = sorted(set(book_years) - {year}, key=lambda b: (abs(b - year), b))
    return sorted(others[:n_years])


def blind_rank(
    years: dict[int, YearData], year: int, book_years: list[int], config: dict
) -> tuple[Ranker, np.ndarray, np.ndarray]:
    """Fit on the training years of ``year`` and rank it without labels.

    The training years come from :func:`training_years`.

    Parameters
    ----------
    years : dict[int, YearData]
        Loaded years.
    year : int
        Year to rank.
    book_years : list[int]
        Years with enough favorites.
    config : dict
        Variant config, the content of ``params/<variant>.yaml``.

    Returns
    -------
    tuple[Ranker, np.ndarray, np.ndarray]
        The fitted model, then moment labels and scores of the rows of
        ``years[year]``.
    """
    names = training_years(year, book_years, int(config["train"]["n_years"]))
    ranker = fit([years[t] for t in names], config)
    target = years[year]
    return ranker, *ranker.score(target.meta, target.emb)


def burst_hits(s: Structure) -> tuple[int, int, int, int]:
    """Count the bursts that test the top photo of a burst.

    Such a burst holds an own favorite and an own photo that is no
    favorite. Only the own photos of a burst count, as for the keeper.

    Parameters
    ----------
    s : Structure
        A year with the out-of-fold taste score as ``score``.

    Returns
    -------
    tuple[int, int, int, int]
        The number of these bursts, then the number of them where both scores
        put a favorite on top, only the taste score does, and only the
        quality score does. Ties go to the smaller fileid.
    """
    target = s.target
    own = np.flatnonzero(target.meta["own"].to_numpy(bool))
    burst, favorite = s.burst[own], target.favorite[own]
    tested = np.intersect1d(burst[favorite], burst[~favorite])
    rows = own[np.isin(burst, tested)]
    taste, quality = (
        target.favorite[_firsts(rows, s.burst, target.fileid, score)]
        for score in (s.score, s.quality)
    )
    hits = (taste & quality, taste & ~quality, quality & ~taste)
    return len(tested), *(int(hit.sum()) for hit in hits)


def burst_measure(counts: list[tuple[int, int, int, int]]) -> dict:
    """Join the burst counts of the test years into the burst verdict.

    The verdict is a paired one-sided sign test. It takes the bursts where
    only one of the two scores puts a favorite on top.

    Parameters
    ----------
    counts : list[tuple[int, int, int, int]]
        Output of :func:`burst_hits` per test year.

    Returns
    -------
    dict
        ``bursts`` (the tested bursts), ``taste`` and ``quality`` (the
        shares of them with a favorite on top), ``p`` and ``pass``. ``p`` is
        the chance that a fair coin gives the taste score at least as many of
        the bursts that one score alone finds. It is 1 without such a burst.
        The measure passes with at least ``BURST_MIN`` bursts and ``p`` of at
        most ``BURST_P``.
    """
    bursts, both, taste, quality = (sum(c[i] for c in counts) for i in range(4))
    throws = taste + quality
    p = sum(comb(throws, i) for i in range(taste, throws + 1)) / 2**throws
    return {
        "bursts": bursts,
        "taste": round((both + taste) / max(bursts, 1), 4),
        "quality": round((both + quality) / max(bursts, 1), 4),
        "p": round(p, 4),
        "pass": bursts >= BURST_MIN and p <= BURST_P,
    }


def taste_check(
    years: dict[int, YearData], config: dict, feed: dict, rules: dict[int, TripRule]
) -> dict:
    """Run the taste check: leave one book year out.

    Each book year Y is a test year. The rows of feed favorites leave every
    year first. The check fits on the training years of
    :func:`training_years`, ranks Y without its labels and compares the
    picks with the favorites of Y at K = |fav| and K = 2 |fav|. It also
    counts the bursts of Y (:func:`burst_hits`).

    Parameters
    ----------
    years : dict[int, YearData]
        The book years, loaded.
    config : dict
        Variant config, the content of ``params/<variant>.yaml``.
    feed : dict
        Content of ``params/feed.yaml``, for the bursts.
    rules : dict[int, TripRule]
        The trip rule of each book year, the one of the feed, for the bursts.

    Returns
    -------
    dict
        ``book_years``, ``rows`` (one per test year, method and metric),
        ``summary`` (means per method and metric), ``coverage`` (photos and
        favorites without a preview per test year), ``decision`` (the
        margin over the baseline ``quality`` and pass) and ``burst`` (see
        :func:`burst_measure`).

    Raises
    ------
    ValueError
        With fewer than ``MIN_BOOK_YEARS`` book years, or when a fit fails.
    """
    books = sorted(years)
    if len(books) < MIN_BOOK_YEARS:
        raise ValueError(f"need at least {MIN_BOOK_YEARS} book years, have {books}")
    years = {y: _without_feed(d) for y, d in years.items()}
    per_moment = bool(config["select"]["per_moment"])
    rows, coverage, counts = [], {}, []
    for year in books:
        _, moment, score = blind_rank(years, year, books, config)
        target = years[year]
        coverage[year] = {
            "photos": len(target.fileid) + len(target.missing),
            "without_preview": len(target.missing),
            "favorites": int(target.favorite.sum()) + len(target.missing_favorites),
            "favorites_without_preview": len(target.missing_favorites),
        }
        fileid = target.fileid
        positives = fileid[target.favorite]
        book = len(positives) + len(target.missing_favorites)
        for mult in (1, 2):
            k = mult * book
            picks = {
                "model": select(fileid, score, moment, k, per_moment),
                "time": baseline_time(fileid, moment, k),
                "quality": baseline_quality(target.meta, moment, k),
            }
            for method, chosen in picks.items():
                rows.append(
                    (
                        year,
                        method,
                        mult,
                        recall(chosen, positives),
                        moment_recall(chosen, positives, fileid, moment),
                    )
                )
            randoms = [
                baseline_random(fileid, k, seed) for seed in range(RANDOM_REPEATS)
            ]
            rows.append((
                year, "random", mult,
                float(np.mean([recall(c, positives) for c in randoms])),
                float(np.mean(
                    [moment_recall(c, positives, fileid, moment) for c in randoms]
                )),
            ))  # fmt: skip
        counts.append(burst_hits(structure(target, score, "taste", rules[year], feed)))
    df = pd.DataFrame(rows, columns=["year", "method", "mult", "recall", "mrecall"])
    long = df.melt(id_vars=["year", "method", "mult"], var_name="metric")
    long["metric"] = long["metric"] + "@" + long["mult"].map({1: "fav", 2: "2fav"})
    table = long.pivot_table(index="method", columns="metric", values="value")
    margin = round(
        float(table.loc["model", DECISION] - table.loc[BASELINE, DECISION]), 4
    )
    return {
        "book_years": books,
        "rows": long.drop(columns="mult").to_dict(orient="records"),
        "summary": table.round(4).to_dict(orient="index"),
        "coverage": coverage,
        "decision": {
            "metric": DECISION,
            "per_moment": per_moment,
            "margin": margin,
            "required": PASS_MARGIN,
            "pass": bool(per_moment and margin >= PASS_MARGIN),
        },
        "burst": burst_measure(counts),
    }


def report(name: str, result: dict) -> str:
    """Format a taste check as plain text.

    Parameters
    ----------
    name : str
        Variant name.
    result : dict
        Output of :func:`taste_check`.

    Returns
    -------
    str
        Preview coverage, a legend, the table of the mean metrics, then the
        margin with "pass" or "fail" and the burst measure with "pass" or
        "fail".
    """
    d, b = result["decision"], result["burst"]
    table = pd.DataFrame.from_dict(result["summary"], orient="index")
    table = table[sorted(table.columns, key=_column_order)]
    verdict = _verdict(d["pass"])
    if not d["per_moment"]:
        verdict += " (only a per-moment variant can pass)"
    lines = [f"variant {name}, test years {result['book_years']}"]
    for year, c in result["coverage"].items():
        lines.append(
            f"{year}: {c['without_preview']} of {c['photos']} photos and "
            f"{c['favorites_without_preview']} of {c['favorites']} favorites "
            "without preview"
        )
    lines += [LEGEND, table.to_string(float_format=lambda v: f"{v:.3f}")]
    lines.append(
        f"margin {d['metric']}: {d['margin']:+.3f} over the quality score "
        f"(required {d['required']:+.2f}): {verdict}"
    )
    lines.append(
        f"bursts with an own favorite and another own photo: {b['bursts']} "
        f"(required {BURST_MIN}); favorite on top: taste {b['taste']:.3f}, "
        f"quality {b['quality']:.3f}; sign test p {b['p']:.4f} "
        f"(required <= {BURST_P}): {_verdict(b['pass'])}"
    )
    return "\n".join(lines)
