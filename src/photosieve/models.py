# %% Description
"""Moments, the taste model and the selection of suggestions.

A moment is a run of photos taken close together that look alike: a burst
or a series of near-duplicates. The model learns from the favorites of
other book years. Selection never reads the labels of the year it ranks.
"""

# %% Imports
import dataclasses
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
from photosieve.motives import motives
from photosieve.scenes import SceneCap, scene_of
from photosieve.surprise import surprise
from photosieve.trips import (
    TripRule,
    detect,
    events,
    fit_exponent,
    quotas,
    trip_of,
)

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
    cap: SceneCap,
    room_of: np.ndarray | None = None,
) -> list[int]:
    """Return up to ``room`` indices in ``order``, one per unused moment.

    The picks add their moments to ``used``. A photo in a full scene of
    ``cap`` gets none. With ``room_of``, each pick takes one place of its
    event, and an event without a place gets none.
    """
    picks = []
    for i in order:
        if len(picks) >= room:
            break
        if moment[i] in used:
            continue
        if cap.full(i):
            continue
        if room_of is not None:
            if room_of[event[i]] <= 0:
                continue
            room_of[event[i]] -= 1
        picks.append(int(i))
        used.add(moment[i])
        cap.take(i)
    return picks


def motive_info(ranker: "Ranker", group: np.ndarray) -> dict:
    """Describe the motives of a ranked year for its summary.

    Parameters
    ----------
    ranker : Ranker
        The fitted model.
    group : np.ndarray
        Moment or motive label per photo (see :func:`groups`).

    Returns
    -------
    dict
        ``motives``, ``tau`` and ``copy``; empty without a ``tau``.
    """
    if ranker.tau is None:
        return {}
    return {
        "motives": len(np.unique(group)),
        "tau": ranker.tau,
        "copy": ranker.copy,
    }


def scene_info(config: dict) -> dict:
    """Describe the scene cap of a variant for its summary.

    Parameters
    ----------
    config : dict
        Variant config.

    Returns
    -------
    dict
        ``scene_gap_s`` and ``per_scene``; empty without a cap.
    """
    select = config["select"]
    if "per_scene" not in select:
        return {}
    return {"scene_gap_s": select["scene_gap_s"], "per_scene": select["per_scene"]}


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


def training_years(year: int, book_years: list[int], n_years: int) -> list[int]:
    """Return the ``n_years`` latest book years before ``year``.

    Parameters
    ----------
    year : int
        Year to rank.
    book_years : list[int]
        Years with complete favorites.
    n_years : int
        Most training years.

    Returns
    -------
    list[int]
        Sorted training years; ``year`` is never one of them.
    """
    return sorted(b for b in set(book_years) if b < year)[-n_years:]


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
    exponent : float | None
        Exponent of the event quotas; ``None`` without events.
    tau : float | None
        Smallest cosine similarity inside a motive; ``None`` without a
        ``motives`` block.
    copy : float | None
        Smallest cosine similarity of two photos of different events that
        make their motives one; ``None`` without a ``motives`` block.
    """

    rule: MomentRule
    pipeline: Pipeline
    years: list[int]
    exponent: float | None = None
    tau: float | None = None
    copy: float | None = None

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


def event_exponent(train: list[YearData], config: dict) -> float:
    """Fit the exponent of the event limits on the training years.

    Parameters
    ----------
    train : list[YearData]
        Training years with labels.
    config : dict
        Variant config with an optional ``trips`` block.

    Returns
    -------
    float
        ``b`` of :func:`photosieve.trips.fit_exponent` over the photos and
        favorites per event of each year.
    """
    rule = TripRule.from_config(config)
    sizes, favorites = [], []
    for y in train:
        event = events(y.meta, detect(y.meta, rule))
        n_events = int(event.max()) + 1 if len(event) else 0
        sizes.append(np.bincount(event, minlength=n_events))
        favorites.append(np.bincount(event[y.favorite], minlength=n_events))
    return fit_exponent(sizes, favorites)


def fit(train: list[YearData], config: dict) -> Ranker:
    """Fit the moment rule and the taste model.

    Parameters
    ----------
    train : list[YearData]
        Training years with labels.
    config : dict
        Variant config: ``train.seed``, ``moments.grid``,
        ``moments.max_fav_share``; with ``select.events`` also the
        ``trips`` block for the quota exponent; with ``motives`` also
        ``motives.tau``.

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
    exponent = event_exponent(train, config) if config["select"].get("events") else None
    tau = float(config["motives"]["tau"]) if "motives" in config else None
    copy = float(config["motives"]["copy"]) if "motives" in config else None
    return Ranker(
        rule=rule,
        pipeline=pipeline,
        years=[y.year for y in train],
        exponent=exponent,
        tau=tau,
        copy=copy,
    )


def select(
    fileid: np.ndarray,
    score: np.ndarray,
    moment: np.ndarray,
    k: int,
    per_moment: bool,
    keep: np.ndarray | None = None,
    scene: np.ndarray | None = None,
    per_scene: int | None = None,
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
        Take at most one photo per moment (variant ii); a kept photo takes
        its moment.
    keep : np.ndarray, optional
        Fileids that stay in the result, by default none.
    scene : np.ndarray, optional
        Scene id per photo (see :func:`photosieve.scenes.scene_ids`).
    per_scene : int, optional
        Most picks per scene, kept photos included; no cap by default.

    Returns
    -------
    np.ndarray
        Kept fileids first, then the picks in descending score.
    """
    keep_mask = np.isin(fileid, keep if keep is not None else [])
    chosen = list(fileid[keep_mask])
    used = set(moment[keep_mask].tolist())
    cap = SceneCap(scene, per_scene, keep_mask)
    order = np.lexsort((fileid, -score))
    for i in order:
        if len(chosen) >= k:
            break
        if keep_mask[i] or (per_moment and moment[i] in used):
            continue
        if cap.full(i):
            continue
        chosen.append(fileid[i])
        used.add(moment[i])
        cap.take(i)
    return np.asarray(chosen, dtype=np.int64)


def select_events(
    fileid: np.ndarray,
    score: np.ndarray,
    moment: np.ndarray,
    event: np.ndarray,
    k: int,
    exponent: float,
    keep: np.ndarray | None = None,
    scene: np.ndarray | None = None,
    per_scene: int | None = None,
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
    scene : np.ndarray, optional
        Scene id per photo (see :func:`photosieve.scenes.scene_ids`).
    per_scene : int, optional
        Most picks per scene, kept photos included; no cap by default.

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
    cap = SceneCap(scene, per_scene, keep_mask)
    strict = _pick(order, moment, event, room, used, cap, room_of)
    loose = _pick(order, moment, event, room - len(strict), used, cap)
    picked = np.zeros(len(fileid), dtype=bool)
    picked[strict + loose] = True
    return np.asarray(chosen + list(fileid[order][picked[order]]), dtype=np.int64)


def groups(
    ranker: Ranker,
    fileid: np.ndarray,
    emb: np.ndarray,
    moment: np.ndarray,
    event: np.ndarray,
) -> np.ndarray:
    """Return the labels that the selection treats as one shot.

    Parameters
    ----------
    ranker : Ranker
        The fitted model.
    fileid : np.ndarray
        Fileids of the ranked year, rows sorted by ``epoch``.
    emb : np.ndarray
        Embeddings in the same row order.
    moment : np.ndarray
        Moment labels per row.
    event : np.ndarray
        Event label per row (see :func:`photosieve.trips.events`).

    Returns
    -------
    np.ndarray
        The motive labels (see :func:`photosieve.motives.motives`) when the
        ranker has a ``tau``, else ``moment``.
    """
    if ranker.tau is None:
        return moment
    return motives(fileid, emb, event, ranker.tau, ranker.copy)


def _exploit(
    ranker: Ranker,
    meta: pd.DataFrame,
    score: np.ndarray,
    group: np.ndarray,
    event: np.ndarray,
    k: int,
    config: dict,
    keep: np.ndarray | None,
    scene: np.ndarray | None,
    per_scene: int | None,
) -> np.ndarray:
    fileid = meta["fileid"].to_numpy()
    if ranker.exponent is None:
        per_moment = bool(config["select"]["per_moment"])
        return select(fileid, score, group, k, per_moment, keep, scene, per_scene)
    return select_events(
        fileid, score, group, event, k, ranker.exponent, keep, scene, per_scene
    )


def choose_slots(
    ranker: Ranker,
    meta: pd.DataFrame,
    score: np.ndarray,
    group: np.ndarray,
    event: np.ndarray,
    k: int,
    config: dict,
    keep: np.ndarray | None = None,
    year: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the suggestions the way the variant says and name their slots.

    ``select.surprise`` (default 0) is the share ``s`` of the places that
    kept photos leave. The surprise budget is ``round(s * (k - kept))``.
    The model fills the other places. Surprise picks follow
    :func:`photosieve.surprise.surprise`, with the best shot measured by
    ``sharpness``. Fewer places go to surprise when too few groups
    qualify.

    Parameters
    ----------
    ranker : Ranker
        The fitted model; event quotas when it has an exponent.
    meta : pd.DataFrame
        Metadata of the ranked year, rows sorted by ``epoch``.
    score : np.ndarray
        Scores per row.
    group : np.ndarray
        Moment or motive labels per row (see :func:`groups`).
    event : np.ndarray
        Event label per row (see :func:`photosieve.trips.events`).
    k : int
        Number of photos, kept photos included.
    config : dict
        Variant config: ``select.per_moment``, ``select.surprise``,
        ``train.seed`` and the optional ``select.scene_gap_s`` and
        ``select.per_scene``.
    keep : np.ndarray, optional
        Fileids that stay in the result, by default none.
    year : int, optional
        Year to rank, for the draw of the surprise picks. By default 0.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Fileids (see :func:`select` and :func:`select_events`), then the
        slot of each: ``kept``, ``exploit`` or ``surprise``.
    """
    fileid = meta["fileid"].to_numpy()
    n_kept = int(np.isin(fileid, keep if keep is not None else []).sum())
    share = float(config["select"].get("surprise", 0))
    budget = max(0, round(share * (k - n_kept)))
    scene, per_scene = scene_of(meta, config)
    ids = _exploit(
        ranker, meta, score, group, event, k - budget, config, keep, scene, per_scene
    )
    slots = ["kept"] * n_kept + ["exploit"] * (len(ids) - n_kept)
    if budget:
        extra = surprise(
            fileid,
            score,
            group,
            event,
            meta["sharpness"].to_numpy(np.float64),
            ids,
            budget,
            int(config["train"]["seed"]),
            year,
            scene,
            per_scene,
        )
        ids = np.concatenate([ids, extra])
        slots += ["surprise"] * len(extra)
    return ids, np.asarray(slots)


def choose(
    ranker: Ranker,
    meta: pd.DataFrame,
    score: np.ndarray,
    group: np.ndarray,
    event: np.ndarray,
    k: int,
    config: dict,
    keep: np.ndarray | None = None,
    year: int = 0,
) -> np.ndarray:
    """Pick the suggestions the way the variant says.

    Parameters
    ----------
    ranker : Ranker
        The fitted model; event quotas when it has an exponent.
    meta : pd.DataFrame
        Metadata of the ranked year, rows sorted by ``epoch``.
    score : np.ndarray
        Scores per row.
    group : np.ndarray
        Moment or motive labels per row (see :func:`groups`).
    event : np.ndarray
        Event label per row (see :func:`photosieve.trips.events`).
    k : int
        Number of photos, kept photos included.
    config : dict
        Variant config (see :func:`choose_slots`).
    keep : np.ndarray, optional
        Fileids that stay in the result, by default none.
    year : int, optional
        Year to rank. By default 0.

    Returns
    -------
    np.ndarray
        Fileids (see :func:`choose_slots`).
    """
    return choose_slots(ranker, meta, score, group, event, k, config, keep, year)[0]


def trip_summary(meta: pd.DataFrame, ids: np.ndarray, config: dict) -> dict:
    """Describe the trips of a ranked year and the suggestions in them.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata of the ranked year.
    ids : np.ndarray
        Suggested fileids.
    config : dict
        Variant config with an optional ``trips`` block.

    Returns
    -------
    dict
        ``trip_rule`` (the thresholds used), ``trips`` (rows of
        :func:`photosieve.trips.detect` plus ``suggested``) and
        ``outside_trips`` (``photos``, ``suggested``).
    """
    rule = TripRule.from_config(config)
    found = detect(meta, rule)
    trip = trip_of(meta, found)
    picked = np.isin(meta["fileid"].to_numpy(), ids)
    rows = []
    for i, row in enumerate(found.to_dict(orient="records")):
        mine = trip == i
        rows.append(
            {
                "start": row["start"],
                "end": row["end"],
                "days": int(row["days"]),
                "photos": int(row["photos"]),
                "suggested": int(picked[mine].sum()),
                "place": row["place"],
                "km": int(row["km"]),
            }
        )
    outside = trip < 0
    return {
        "trip_rule": dataclasses.asdict(rule),
        "trips": rows,
        "outside_trips": {
            "photos": int(outside.sum()),
            "suggested": int(picked[outside].sum()),
        },
    }


@dataclass
class Ranked:
    """One year scored by the taste model, with its moments, trips and events.

    Attributes
    ----------
    target : YearData
        The ranked year.
    ranker : Ranker
        The model, fitted on the training years.
    moment : np.ndarray
        Moment label per row of ``target``.
    score : np.ndarray
        Score per row.
    trips : pd.DataFrame
        The trips of the year (see :func:`photosieve.trips.detect`).
    event : np.ndarray
        Event label per row (see :func:`photosieve.trips.events`).
    group : np.ndarray
        Moment or motive label per row (see :func:`groups`).
    """

    target: YearData
    ranker: Ranker
    moment: np.ndarray
    score: np.ndarray
    trips: pd.DataFrame
    event: np.ndarray
    group: np.ndarray


def rank(
    years: dict[int, YearData], year: int, book_years: list[int], config: dict
) -> Ranked:
    """Fit the model on the latest book years before ``year`` and score ``year``.

    Parameters
    ----------
    years : dict[int, YearData]
        Loaded years; must hold ``year`` and its training years.
    year : int
        Year to rank.
    book_years : list[int]
        Years with complete favorites.
    config : dict
        Variant config, the content of ``params/<variant>.yaml``.

    Returns
    -------
    Ranked
        The scores and the structure of the year.

    Raises
    ------
    ValueError
        If :func:`check_training` fails.
    """
    names = training_years(year, book_years, int(config["train"]["n_years"]))
    train = [years[n] for n in names]
    check_training(names, _labeled(train))
    target = years[year]
    ranker = fit(train, config)
    moment, score = ranker.score(target.meta, target.emb)
    found = detect(target.meta, TripRule.from_config(config))
    event = events(target.meta, found)
    group = groups(ranker, target.fileid, target.emb, moment, event)
    return Ranked(target, ranker, moment, score, found, event, group)
