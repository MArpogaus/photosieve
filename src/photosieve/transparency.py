# %% Description
"""The files that show why a photo is a suggestion or not.

``select/<year>-<name>.photos.tsv`` lists every photo of the collection's parts,
the year or its trips, with its slot and the numbers behind it.
``select/<year>-<name>.shown.tsv`` only grows: it holds the first date on which a
photo was a suggestion.
"""

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd

from photosieve.motives import group_ids
from photosieve.scenes import SceneCap

# %% Globals
PHOTO_COLUMNS = (
    "fileid",
    "event",
    "trip",
    "moment",
    "motive",
    "scene",
    "score",
    "slot",
    "reason",
)
SHOWN_COLUMNS = ("fileid", "first_date", "slot")
EMPTY = "empty"


# %% Private helpers
def _kept(row: pd.Series, kind: str) -> str:
    return f"favorite kept; score {row.score:.2f}"


def _exploit(row: pd.Series, kind: str) -> str:
    return f"top score {row.score:.2f} of {kind} {row.gid} ({row.shots} shots)"


def _surprise(row: pd.Series, kind: str) -> str:
    return (
        f"drawn from {kind} {row.gid} ({row.shots} shots) without pick; "
        f"sharpness {row.sharp:.1f} >= median {row.median:.1f}"
    )


def _empty(row: pd.Series, kind: str) -> str:
    head = f"{kind} {row.gid} ({row.shots} shots), score {row.score:.2f}"
    if row.pick:
        return f"{head}; pick {row.pick} has {row.pick_score:.2f}"
    if row.capped:
        return f"{head}; scene {row.scene} already has {row.scene_picks} picks"
    if row.best_sharp < row.median:
        sharp = f"{row.best_sharp:.1f} < median {row.median:.1f}"
        return f"{head}; no pick, best shot sharpness {sharp}"
    return f"{head}; no pick, not drawn"


REASONS = {
    "kept": _kept,
    "exploit": _exploit,
    "surprise": _surprise,
    EMPTY: _empty,
}


def _frame(
    meta: pd.DataFrame,
    score: np.ndarray,
    group: np.ndarray,
    ids: np.ndarray,
    slots: np.ndarray,
    scene: np.ndarray | None,
    per_scene: int | None,
) -> pd.DataFrame:
    fileid = meta["fileid"].to_numpy()
    slot = pd.Series(slots, index=ids).reindex(fileid).fillna(EMPTY).to_numpy()
    frame = pd.DataFrame(
        {
            "fileid": fileid,
            "group": group,
            "gid": group_ids(fileid, group),
            "score": score,
            "sharp": meta["sharpness"].to_numpy(np.float64),
            "slot": slot,
            "scene": fileid if scene is None else scene,
        }
    )
    taken = (frame["slot"] != EMPTY).groupby(frame["scene"]).transform("sum")
    frame["scene_picks"] = taken
    cap = SceneCap(scene, per_scene, (frame["slot"] != EMPTY).to_numpy())
    frame["capped"] = [cap.full(i) for i in range(len(frame))]
    frame["shots"] = frame.groupby("group")["fileid"].transform("size")
    top = frame.sort_values(["score", "fileid"], ascending=[False, True])
    best = top.drop_duplicates("group").set_index("group")
    frame["best_sharp"] = frame["group"].map(best["sharp"])
    picked = frame[frame["slot"] != EMPTY].drop_duplicates("group").set_index("group")
    frame["pick"] = frame["group"].map(picked["fileid"]).fillna(0).astype(np.int64)
    frame["pick_score"] = frame["group"].map(picked["score"])
    return frame


# %% Public functions
def photos_table(
    meta: pd.DataFrame,
    score: np.ndarray,
    moment: np.ndarray,
    group: np.ndarray,
    event: np.ndarray,
    trip: np.ndarray,
    ids: np.ndarray,
    slots: np.ndarray,
    missing: np.ndarray,
    has_motives: bool,
    scene: np.ndarray | None = None,
    per_scene: int | None = None,
) -> pd.DataFrame:
    """Describe every photo of the year.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata with ``fileid`` and ``sharpness`` of the ranked photos.
    score : np.ndarray
        Score per row.
    moment : np.ndarray
        Moment label per row.
    group : np.ndarray
        Moment or motive label per row that the selection used.
    event : np.ndarray
        Event label per row.
    trip : np.ndarray
        Trip index per row, -1 outside trips.
    ids : np.ndarray
        Picked fileids.
    slots : np.ndarray
        Slot of each picked fileid: ``kept``, ``exploit`` or ``surprise``.
    missing : np.ndarray
        Fileids of the year without a preview or features.
    has_motives : bool
        Whether ``group`` holds motives.
    scene : np.ndarray, optional
        Scene id per row (see :func:`photosieve.scenes.scene_ids`); the
        ``scene`` column is empty without it.
    per_scene : int, optional
        Most picks per scene. A photo without a pick in a scene with that
        many picks gets the reason "scene already has".

    Returns
    -------
    pd.DataFrame
        One row per photo with ``PHOTO_COLUMNS``; the ``slot`` is
        ``empty`` for a photo that is no pick. ``motive`` is empty
        without motives.
    """
    frame = _frame(meta, score, group, ids, slots, scene, per_scene)
    frame["median"] = float(np.median(frame["sharp"])) if len(frame) else 0.0
    kind = "motive" if has_motives else "moment"
    reason = [REASONS[row.slot](row, kind) for row in frame.itertuples()]
    ranked = pd.DataFrame(
        {
            "fileid": frame["fileid"],
            "event": event,
            "trip": trip,
            "moment": moment,
            "motive": frame["gid"].astype(str) if has_motives else "",
            "scene": frame["scene"].astype(str) if scene is not None else "",
            "score": frame["score"].round(4),
            "slot": frame["slot"],
            "reason": reason,
        }
    )
    lost = pd.DataFrame(
        {
            "fileid": np.sort(missing),
            "event": "",
            "trip": "",
            "moment": "",
            "motive": "",
            "scene": "",
            "score": "",
            "slot": EMPTY,
            "reason": "no preview or features",
        }
    )
    return pd.concat([ranked, lost], ignore_index=True)[list(PHOTO_COLUMNS)]


def write_shown(path: Path, ids: np.ndarray, slots: np.ndarray, today: str) -> None:
    """Add the picks that the file does not list yet.

    Rows that the file holds stay as they are. The file is replaced whole.

    Parameters
    ----------
    path : Path
        ``select/<year>-<name>.shown.tsv``; a run creates it with a header line.
    ids : np.ndarray
        Picked fileids.
    slots : np.ndarray
        Slot of each pick.
    today : str
        Date to write for new rows.
    """
    new = path.exists()
    known = set(pd.read_csv(path, sep="\t")["fileid"]) if new else set()
    head = path.read_text() if new else "\t".join(SHOWN_COLUMNS) + "\n"
    rows = [
        f"{i}\t{today}\t{s}\n"
        for i, s in zip(ids, slots, strict=True)
        if i not in known
    ]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(head + "".join(rows))
    tmp.replace(path)
