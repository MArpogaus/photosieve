# %% Description
"""Recall metrics, baselines and the leave-one-year-out backtest."""

# %% Imports
import numpy as np
import pandas as pd

from photosieve.data import YearData
from photosieve.models import Ranker, choose, fit, groups, select
from photosieve.trips import TripRule, detect, events

# %% Globals
NEAR = (0.80, 0.85, 0.90)
RANDOM_REPEATS = 20
PASS_MARGIN = 0.10
DECISION = "recall@2fav"
BASELINES = ("random", "time", "quality")
LEGEND = (
    "means over the test years; recall: share of the favorites picked; "
    "mrecall: share of the moments with a favorite that have a pick; "
    "@2fav: K = 2 x favorites; @fav: K = favorites"
)
MEASURE_LEGEND = (
    "measures at K = 2 x favorites, means over the test years; "
    "near@t: share of photos with another one of the set at cosine >= t; "
    "events: share of events with a photo of the set; "
    "picks: the model with the configured surprise; "
    "moment: the same model with moments, no surprise; "
    "favorites: the favorites of the test year"
)


# %% Private helpers
def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def _quiet(config: dict) -> dict:
    return {**config, "select": {**config["select"], "surprise": 0}}


def _measure(emb: np.ndarray, event: np.ndarray, mask: np.ndarray) -> dict:
    rows = emb[mask]
    best = np.full(len(rows), -1.0)
    if len(rows) > 1:
        sim = rows @ rows.T
        np.fill_diagonal(sim, -1.0)
        best = sim.max(axis=1)
    out = {f"near@{t:.2f}": float((best >= t).mean()) for t in NEAR}
    out["events"] = len(np.unique(event[mask])) / len(np.unique(event))
    return out


def _year_measures(
    ranker: Ranker,
    target: YearData,
    scored: tuple[np.ndarray, np.ndarray, np.ndarray],
    event: np.ndarray,
    k: int,
    config: dict,
    year: int,
) -> dict:
    moment, group, score = scored
    meta, fileid = target.meta, target.fileid
    sets = {
        "picks": choose(ranker, meta, score, group, event, k, config, year=year),
        "moment": choose(
            ranker, meta, score, moment, event, k, _quiet(config), year=year
        ),
        "favorites": fileid[target.favorite],
    }
    return {
        name: _measure(target.emb, event, np.isin(fileid, ids))
        for name, ids in sets.items()
    }


def _mean_measures(per_year: list[dict]) -> dict:
    return {
        name: {
            key: round(float(np.mean([y[name][key] for y in per_year])), 4)
            for key in per_year[0][name]
        }
        for name in per_year[0]
    }


def _column_order(metric: str) -> tuple[bool, bool]:
    family, k = metric.split("@")
    return family != "recall", k != "2fav"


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
    """Pick the best-exposed sharp photos, at most one per moment.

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
    score = (
        _zscore(meta["sharpness"].to_numpy(float))
        + _zscore(meta["contrast"].to_numpy(float))
        - _zscore((meta["dark"] + meta["bright"]).to_numpy(float))
    )
    return select(meta["fileid"].to_numpy(), score, moment, k, per_moment=True)


def backtest_years(book_years: list[int], assisted_years: list[int]) -> list[int]:
    """Book years to test: every book year that is not an assisted year.

    Parameters
    ----------
    book_years : list[int]
        Years with complete favorites.
    assisted_years : list[int]
        Years whose favorites were picked from this tool's suggestions.

    Returns
    -------
    list[int]
        Sorted test years.
    """
    return sorted(set(book_years) - set(assisted_years))


def backtest_training(
    year: int, book_years: list[int], assisted_years: list[int], n_years: int
) -> list[int]:
    """Return the ``n_years`` book years nearest to ``year``, before or after.

    An assisted year later than ``year`` is left out: its favorites echo a
    model that saw the labels of ``year``.

    Parameters
    ----------
    year : int
        Test year.
    book_years : list[int]
        Years with complete favorites.
    assisted_years : list[int]
        Years whose favorites were picked from this tool's suggestions.
    n_years : int
        Most training years.

    Returns
    -------
    list[int]
        Sorted training years; ``year`` is never one of them. At equal
        distance the earlier year comes first.
    """
    later = {a for a in assisted_years if a > year}
    others = sorted(set(book_years) - {year} - later, key=lambda b: (abs(b - year), b))
    return sorted(others[:n_years])


def check_backtest(book_years: list[int], assisted_years: list[int]) -> list[int]:
    """Return the test years and check that there are at least 2.

    Parameters
    ----------
    book_years : list[int]
        Years with complete favorites.
    assisted_years : list[int]
        Years whose favorites were picked from this tool's suggestions.

    Returns
    -------
    list[int]
        Sorted test years, see :func:`backtest_years`.

    Raises
    ------
    ValueError
        With fewer than 2 test years.
    """
    tests = backtest_years(book_years, assisted_years)
    if len(tests) < 2:
        raise ValueError(
            f"need at least 2 test years, have {tests}: a test year is a book "
            "year that is not an assisted year"
        )
    return tests


def blind_rank(
    years: dict[int, YearData],
    year: int,
    book_years: list[int],
    assisted_years: list[int],
    config: dict,
) -> tuple[Ranker, np.ndarray, np.ndarray]:
    """Fit on the training years of ``year`` and rank it without labels.

    The training years come from :func:`backtest_training`.

    Parameters
    ----------
    years : dict[int, YearData]
        Loaded years.
    year : int
        Year to rank.
    book_years : list[int]
        Years with complete favorites.
    assisted_years : list[int]
        Years whose favorites were picked from this tool's suggestions.
    config : dict
        Variant config, the content of ``params/<variant>.yaml``.

    Returns
    -------
    tuple[Ranker, np.ndarray, np.ndarray]
        The fitted model, then moment labels and scores of the rows of
        ``years[year]``.
    """
    names = backtest_training(
        year, book_years, assisted_years, int(config["train"]["n_years"])
    )
    ranker = fit([years[t] for t in names], config)
    target = years[year]
    return ranker, *ranker.score(target.meta, target.emb)


def backtest(
    years: dict[int, YearData],
    book_years: list[int],
    assisted_years: list[int],
    config: dict,
) -> dict:
    """Run the leave-one-year-out backtest of one variant.

    For each test year Y, fit on the training years of
    :func:`backtest_training`, rank Y without its labels, and compare the
    picks with the favorites of Y at K = |fav| and K = 2 |fav|.

    Parameters
    ----------
    years : dict[int, YearData]
        All book years.
    book_years : list[int]
        Years with complete favorites.
    assisted_years : list[int]
        Years that are never tested and train only later test years.
    config : dict
        Variant config, the content of ``params/<variant>.yaml``.

    Returns
    -------
    dict
        ``rows`` (one per test year, method and metric), ``summary`` (means
        per method and metric), ``coverage`` (photos and favorites without
        a preview per test year) and ``decision`` (margin and pass). The
        recall of ``model`` uses surprise 0. A variant with a ``motives``
        block also has ``measures``: for ``picks``, ``moment`` and
        ``favorites`` the means over the test years of ``near@0.80``,
        ``near@0.85``, ``near@0.90`` and ``events``, at K = 2 x favorites.

    Raises
    ------
    ValueError
        With fewer than 2 test years.
    """
    tests = check_backtest(book_years, assisted_years)
    per_moment = bool(config["select"]["per_moment"])
    quiet = _quiet(config)
    rule = TripRule.from_config(config)
    measures = []
    rows = []
    coverage = {}
    for year in tests:
        ranker, moment, score = blind_rank(
            years, year, book_years, assisted_years, config
        )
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
        event = events(target.meta, detect(target.meta, rule))
        group = groups(ranker, fileid, target.emb, moment, event)
        for mult in (1, 2):
            k = mult * book
            picks = {
                "model": choose(
                    ranker, target.meta, score, group, event, k, quiet, year=year
                ),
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
        if "motives" in config:
            scored = (moment, group, score)
            measures.append(
                _year_measures(ranker, target, scored, event, 2 * book, config, year)
            )
    df = pd.DataFrame(rows, columns=["year", "method", "mult", "recall", "mrecall"])
    long = df.melt(id_vars=["year", "method", "mult"], var_name="metric")
    long["metric"] = long["metric"] + "@" + long["mult"].map({1: "fav", 2: "2fav"})
    table = long.pivot_table(index="method", columns="metric", values="value")
    decision_scores = table[DECISION]
    best_baseline = float(decision_scores.loc[list(BASELINES)].max())
    margin = round(float(decision_scores.loc["model"]) - best_baseline, 4)
    return {
        "test_years": tests,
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
        **({"measures": _mean_measures(measures)} if measures else {}),
    }


def report(name: str, result: dict) -> str:
    """Format a backtest result as a plain-text table.

    Parameters
    ----------
    name : str
        Variant name.
    result : dict
        Output of :func:`backtest`.

    Returns
    -------
    str
        Preview coverage, a legend, the table of the mean metrics, then the
        margin and "pass" or "fail".
    """
    d = result["decision"]
    table = pd.DataFrame.from_dict(result["summary"], orient="index")
    table = table[sorted(table.columns, key=_column_order)]
    verdict = "pass" if d["pass"] else "fail"
    if not d["per_moment"]:
        verdict += " (only a per-moment variant can pass)"
    lines = [f"variant {name}, test years {result['test_years']}"]
    for year, c in result["coverage"].items():
        lines.append(
            f"{year}: {c['without_preview']} of {c['photos']} photos and "
            f"{c['favorites_without_preview']} of {c['favorites']} favorites "
            "without preview"
        )
    lines += [LEGEND, table.to_string(float_format=lambda v: f"{v:.3f}")]
    if "measures" in result:
        measures = pd.DataFrame(result["measures"]).T
        lines += [MEASURE_LEGEND, measures.to_string(float_format=lambda v: f"{v:.3f}")]
    lines.append(
        f"margin {d['metric']}: {d['margin']:+.3f} over the best baseline "
        f"(required {d['required']:+.2f}): {verdict}"
    )
    return "\n".join(lines)
