# %% Description
"""Moments, the taste model and the selection of suggestions.

A moment is a run of photos taken close together that look alike: a burst
or a series of near-duplicates. The model learns from the favorites of
other book years. Selection never reads the labels of the year it ranks.
"""

# %% Imports
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from photosieve.data import YearData
from photosieve.features import QUALITY_COLUMNS, hamming
from photosieve.trips import quotas

# %% Globals
K_MAX = 500
ALPHAS = np.logspace(3, -3, 13)


@dataclass(frozen=True)
class MomentRule:
    """Join two neighbours in time into one moment.

    Neighbours join when ``gap <= gap_s`` and either their dHash distance is
    at most ``max_hamming`` or their embedding cosine is at least
    ``min_cos``.

    Attributes
    ----------
    gap_s : float
        Largest time gap in seconds.
    max_hamming : int
        Largest dHash distance in bits.
    min_cos : float
        Smallest cosine similarity.
    """

    gap_s: float
    max_hamming: int
    min_cos: float


NO_JOIN = MomentRule(gap_s=-1.0, max_hamming=-1, min_cos=2.0)


# %% Private helpers
def _neighbours(meta: pd.DataFrame, emb: np.ndarray) -> tuple[np.ndarray, ...]:
    epoch = meta["epoch"].to_numpy()
    dh = meta["dhash"].to_numpy()
    gap = np.diff(epoch).astype(np.float64)
    ham = hamming(dh[1:], dh[:-1])
    cos = np.einsum("ij,ij->i", emb[1:], emb[:-1])
    return gap, ham, cos


def _labels(join: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(~join)]).astype(np.int64)


def _join(gap, ham, cos, rule: MomentRule) -> np.ndarray:
    return (gap <= rule.gap_s) & ((ham <= rule.max_hamming) | (cos >= rule.min_cos))


def _rank_in_moment(values: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Rank 0 for the largest value of each moment, scaled to [0, 1]."""
    order = np.lexsort((-values, moment))
    rank = np.empty(len(values), dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(moment[order])) + 1]
    sizes = np.diff(np.r_[starts, len(values)])
    within = np.arange(len(values)) - np.repeat(starts, sizes)
    rank[order] = within / np.maximum(np.repeat(sizes, sizes) - 1, 1)
    return rank


def _pick(
    order: np.ndarray,
    moment: np.ndarray,
    event: np.ndarray,
    room: int,
    used: set,
    room_of: np.ndarray | None = None,
) -> list[int]:
    """Return up to ``room`` indices in ``order``, one per unused moment.

    The picks add their moments to ``used``. With ``room_of``, each pick
    takes one place of its event, and an event without a place gets none.
    """
    picks = []
    for i in order:
        if len(picks) >= room:
            break
        if moment[i] in used:
            continue
        if room_of is not None:
            if room_of[event[i]] <= 0:
                continue
            room_of[event[i]] -= 1
        picks.append(int(i))
        used.add(moment[i])
    return picks


def _labeled(train: list[YearData]) -> list[int]:
    return [y.year for y in train if y.favorite.any()]


# %% Public functions
def moments(meta: pd.DataFrame, emb: np.ndarray, rule: MomentRule) -> np.ndarray:
    """Label the moments of one year.

    Parameters
    ----------
    meta : pd.DataFrame
        Rows sorted by ``epoch``, with ``epoch`` and ``dhash``.
    emb : np.ndarray
        L2-normalized embeddings in the same row order.
    rule : MomentRule
        Join rule.

    Returns
    -------
    np.ndarray
        Moment index per row, increasing in time, starting at 0.
    """
    if len(meta) == 0:
        return np.zeros(0, dtype=np.int64)
    return _labels(_join(*_neighbours(meta, emb), rule))


def fit_moment_rule(
    years: list[YearData], grid: dict, max_fav_share: float
) -> MomentRule:
    """Pick the loosest rule that keeps favorites in separate moments.

    Loosest means the most joins over all training years. A rule is
    allowed when at most ``max_fav_share`` of the favorites share their
    moment with another favorite.

    Parameters
    ----------
    years : list[YearData]
        Training years.
    grid : dict
        Candidate values: lists under ``gap_s``, ``max_hamming`` and
        ``min_cos``.
    max_fav_share : float
        Allowed share of favorites that share a moment.

    Returns
    -------
    MomentRule
        The chosen rule, or ``NO_JOIN`` when no candidate is allowed.
    """
    pre = [(*_neighbours(y.meta, y.emb), y.favorite) for y in years if len(y.meta)]
    n_fav = sum(int(fav.sum()) for *_, fav in pre)
    best, best_joins = NO_JOIN, -1
    candidates = itertools.product(
        sorted(grid["gap_s"]),
        sorted(grid["max_hamming"]),
        sorted(grid["min_cos"], reverse=True),
    )
    for gap_s, max_ham, min_cos in candidates:
        rule = MomentRule(float(gap_s), int(max_ham), float(min_cos))
        joins = shared = 0
        for gap, ham, cos, fav in pre:
            join = _join(gap, ham, cos, rule)
            label = _labels(join)
            counts = np.bincount(label[fav], minlength=label[-1] + 1)
            shared += int((counts[label[fav]] > 1).sum())
            joins += int(join.sum())
        if n_fav and shared / n_fav <= max_fav_share and joins > best_joins:
            best, best_joins = rule, joins
    return best


def features(meta: pd.DataFrame, emb: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Build the model input of one year.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata and quality columns, rows sorted by ``epoch``.
    emb : np.ndarray
        Embeddings in the same row order.
    moment : np.ndarray
        Moment labels from :func:`moments`.

    Returns
    -------
    np.ndarray
        Embedding, quality, metadata and context columns, float64.
    """
    q = meta[list(QUALITY_COLUMNS)].to_numpy(np.float64)
    sharp = meta["sharpness"].to_numpy(np.float64)
    w = meta["w"].to_numpy(np.float64)
    h = meta["h"].to_numpy(np.float64)
    aspect = np.where((w > 0) & (h > 0), np.log(np.maximum(w, 1) / np.maximum(h, 1)), 0)
    taken = pd.to_datetime(meta["datetaken"])
    hour = (taken.dt.hour + taken.dt.minute / 60).to_numpy(np.float64)
    size = np.bincount(moment)[moment].astype(np.float64)
    sharp_mean = np.bincount(moment, weights=sharp)[moment] / size
    context = np.column_stack(
        [
            np.log1p(meta["faces"].to_numpy(np.float64)),
            meta["face_max_area"].to_numpy(np.float64),
            aspect,
            meta["lat"].notna().to_numpy(np.float64),
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.log(size),
            _rank_in_moment(sharp, moment),
            sharp - sharp_mean,
        ]
    )
    return np.hstack([emb.astype(np.float64), q, context])


def training_mask(favorite: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Rows to train on: favorites and photos of moments without a favorite.

    The siblings of a favorite are no negatives: the user may have liked the
    scene and only picked one shot of it.

    Parameters
    ----------
    favorite : np.ndarray
        Boolean labels.
    moment : np.ndarray
        Moment labels.

    Returns
    -------
    np.ndarray
        Boolean mask.
    """
    return favorite | ~np.isin(moment, moment[favorite])


def check_training(names: list[int], labeled: list[int]) -> None:
    """Check that a model can be trained on these years.

    Parameters
    ----------
    names : list[int]
        Training years.
    labeled : list[int]
        The training years with favorites that have a preview.

    Raises
    ------
    ValueError
        If fewer than 2 training years exist or have favorites.
    """
    if len(names) < 2:
        raise ValueError(f"need 2 book years, have {names}")
    if len(labeled) < 2:
        raise ValueError(f"need 2 years with favorites, have {labeled} of {names}")


@dataclass
class Ranker:
    """A fitted taste model with its moment rule.

    Attributes
    ----------
    rule : MomentRule
        Moment rule fitted on the training years.
    pipeline : Pipeline
        Scaler and logistic regression.
    years : list[int]
        Training years.
    """

    rule: MomentRule
    pipeline: Pipeline
    years: list[int]

    def score(self, meta: pd.DataFrame, emb: np.ndarray) -> tuple[np.ndarray, ...]:
        """Score the photos of one year without its labels.

        Parameters
        ----------
        meta : pd.DataFrame
            Metadata and quality, rows sorted by ``epoch``.
        emb : np.ndarray
            Embeddings in the same row order.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Moment labels and scores (log-odds) per row.
        """
        moment = moments(meta, emb, self.rule)
        if len(meta) == 0:
            return moment, np.zeros(0)
        return moment, self.pipeline.decision_function(features(meta, emb, moment))

    @property
    def alpha(self) -> float:
        """Regularization strength chosen by cross-validation."""
        return float(self.pipeline[-1].alpha_)


def fit(train: list[YearData], config: dict) -> Ranker:
    """Fit the moment rule and the taste model.

    Parameters
    ----------
    train : list[YearData]
        Training years with labels.
    config : dict
        Variant config: ``train.seed``, ``moments.grid`` and
        ``moments.max_fav_share``.

    Returns
    -------
    Ranker
        The fitted model.

    Raises
    ------
    ValueError
        If :func:`check_training` fails.
    """
    check_training([y.year for y in train], _labeled(train))
    seed = int(config["train"]["seed"])
    rule = fit_moment_rule(
        train, config["moments"]["grid"], float(config["moments"]["max_fav_share"])
    )
    xs, ys, groups = [], [], []
    for y in train:
        moment = moments(y.meta, y.emb, rule)
        mask = training_mask(y.favorite, moment)
        xs.append(features(y.meta, y.emb, moment)[mask])
        ys.append(y.favorite[mask])
        groups.append(np.full(int(mask.sum()), y.year))
    x, target, group = np.vstack(xs), np.concatenate(ys), np.concatenate(groups)
    del xs
    n_splits = min(5, len(np.unique(group)))
    clf = LogisticRegressionCV(
        alphas=ALPHAS,
        cv=list(GroupKFold(n_splits=n_splits).split(x, target, group)),
        scoring="average_precision",
        class_weight="balanced",
        max_iter=5000,
        random_state=seed,
    )
    pipeline = make_pipeline(StandardScaler(), clf).fit(x, target)
    return Ranker(rule=rule, pipeline=pipeline, years=[y.year for y in train])


def select(
    fileid: np.ndarray,
    score: np.ndarray,
    moment: np.ndarray,
    k: int,
    per_moment: bool,
    keep: np.ndarray | None = None,
) -> np.ndarray:
    """Pick up to ``k`` photos by score.

    Parameters
    ----------
    fileid : np.ndarray
        Fileids.
    score : np.ndarray
        Scores, higher is better.
    moment : np.ndarray
        Moment labels.
    k : int
        Number of photos, kept photos included.
    per_moment : bool
        Take at most one photo per moment; a kept photo takes its moment.
    keep : np.ndarray, optional
        Fileids that stay in the result, by default none.

    Returns
    -------
    np.ndarray
        Kept fileids first, then the picks in descending score.
    """
    keep_mask = np.isin(fileid, keep if keep is not None else [])
    chosen = list(fileid[keep_mask])
    used = set(moment[keep_mask].tolist())
    order = np.lexsort((fileid, -score))
    for i in order:
        if len(chosen) >= k:
            break
        if keep_mask[i] or (per_moment and moment[i] in used):
            continue
        chosen.append(fileid[i])
        used.add(moment[i])
    return np.asarray(chosen, dtype=np.int64)


def select_events(
    fileid: np.ndarray,
    score: np.ndarray,
    moment: np.ndarray,
    event: np.ndarray,
    k: int,
    exponent: float,
    keep: np.ndarray | None = None,
) -> np.ndarray:
    """Pick up to ``k`` photos, one per moment, within per-event limits.

    Parameters
    ----------
    fileid : np.ndarray
        Fileids.
    score : np.ndarray
        Scores, higher is better.
    moment : np.ndarray
        Moment labels.
    event : np.ndarray
        Event labels 0..E-1 (see :func:`photosieve.trips.events`).
    k : int
        Number of photos, kept photos included.
    exponent : float
        Exponent of the quotas (see :func:`photosieve.trips.quotas`).
    keep : np.ndarray, optional
        Fileids that stay in the result and use their event's quota, by
        default none.

    Returns
    -------
    np.ndarray
        Kept fileids first, then the picks in descending score. Slots that
        the limits leave go to the best photos of unused moments.
    """
    keep_mask = np.isin(fileid, keep if keep is not None else [])
    chosen = list(fileid[keep_mask])
    used = set(moment[keep_mask].tolist())
    n_events = int(event.max()) + 1 if len(event) else 0
    pairs = np.unique(np.stack([event, moment]), axis=1)
    cap = np.bincount(pairs[0], minlength=n_events)
    quota = quotas(np.bincount(event, minlength=n_events), k, exponent, cap)
    room_of = quota - np.bincount(event[keep_mask], minlength=n_events)
    order = np.lexsort((fileid, -score))
    room = k - len(chosen)
    strict = _pick(order, moment, event, room, used, room_of)
    loose = _pick(order, moment, event, room - len(strict), used)
    picked = np.zeros(len(fileid), dtype=bool)
    picked[strict + loose] = True
    return np.asarray(chosen + list(fileid[order][picked[order]]), dtype=np.int64)
