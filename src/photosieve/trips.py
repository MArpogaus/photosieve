# %% Description
"""Homes, trips and events of one year.

A home is a place of everyday life, found from the GPS positions of the
photos: a place with photos in many months. A user can have more than one.
A trip is a run of days away from each home. Each day outside trips belongs
to one home. An event is a trip or one day outside trips.
"""

# %% Imports
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

# %% Globals
EARTH_KM = 6371.0088
TRIP_COLUMNS = ("start", "end")


@dataclass(frozen=True)
class TripRule:
    """Thresholds of the trip detection.

    Attributes
    ----------
    away_km : float
        A day is away when the median distance of its GPS photos from the
        nearest home exceeds this. Two homes are farther apart than this.
    min_days : int
        Shortest trip in calendar days.
    max_gap_days : int
        Most days without GPS photos between two away days of one trip.
    cell_deg : float
        Grid cell of the home estimate in degrees.
    home_months : int
        Fewest months with photos, of 12, that make a cell a home.
    homes : tuple[tuple[float, float], ...]
        Positions of the homes; without one there are no trips.
        :func:`year_rule` estimates them.
    """

    away_km: float = 50.0
    min_days: int = 2
    max_gap_days: int = 1
    cell_deg: float = 0.1
    home_months: int = 6
    homes: tuple[tuple[float, float], ...] = ()

    @classmethod
    def from_config(cls, config: dict) -> "TripRule":
        """Build the rule from the ``trips`` block of a variant config.

        Parameters
        ----------
        config : dict
            Variant config; a missing block or key keeps the default.

        Returns
        -------
        TripRule
            The rule.
        """
        block = config.get("trips") or {}
        return cls(
            away_km=float(block.get("away_km", cls.away_km)),
            min_days=int(block.get("min_days", cls.min_days)),
            max_gap_days=int(block.get("max_gap_days", cls.max_gap_days)),
            cell_deg=float(block.get("cell_deg", cls.cell_deg)),
            home_months=int(block.get("home_months", cls.home_months)),
        )


# %% Private helpers
def _dates(meta: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(meta["datetaken"]).dt.normalize()


def _home_distances(meta: pd.DataFrame, homes) -> np.ndarray:
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    return np.stack([distance_km(*home, lat, lon) for home in homes])


def _away_runs(known: pd.Series, rule: TripRule) -> list[list[pd.Timestamp]]:
    runs, current, last = [], [], None
    for day, km in known.items():
        away = km > rule.away_km
        gap = (day - last).days - 1 if last is not None else 0
        if current and (not away or gap > rule.max_gap_days):
            runs.append(current)
            current = []
        if away:
            current.append(day)
        last = day
    if current:
        runs.append(current)
    return runs


# %% Public functions
def with_overrides(config: dict, params: dict | None) -> dict:
    """Put the ``trips`` keys of ``params.yaml`` over those of a variant.

    Parameters
    ----------
    config : dict
        Variant config.
    params : dict | None
        Content of ``params.yaml``; its optional ``trips`` block wins.

    Returns
    -------
    dict
        A copy of ``config`` with the merged ``trips`` block.
    """
    overrides = (params or {}).get("trips") or {}
    return {**config, "trips": {**(config.get("trips") or {}), **overrides}}


def distance_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance by the haversine formula.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : array_like
        Positions in degrees.

    Returns
    -------
    np.ndarray
        Distances in km.
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.subtract(lon2, lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def cell_of(lat, lon, cell_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Grid cell of each position.

    Parameters
    ----------
    lat, lon : array_like
        Positions in degrees.
    cell_deg : float
        Cell size in degrees.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Row and column of the cells.
    """
    row, col = np.floor(np.divide(lat, cell_deg)), np.floor(np.divide(lon, cell_deg))
    return row.astype(np.int64), col.astype(np.int64)


def homes(meta: pd.DataFrame, rule: TripRule) -> tuple[tuple[float, float], ...]:
    """Estimate the homes: the cells with GPS photos in many distinct months.

    The cell with the most months is always a home. Each other cell with
    ``home_months`` months or more is one too, unless a home with more months
    lies within ``away_km``.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``, ``lat`` and ``lon``.
    rule : TripRule
        Thresholds.

    Returns
    -------
    tuple[tuple[float, float], ...]
        Median position of the photos of each cell, the home with the most
        months first; empty without GPS. Ties go to the cell with more
        distinct days, then more photos, then the smaller cell key. Months
        come first, so a holiday of a few weeks does not beat a home with
        sparse GPS photos over the year.
    """
    gps = meta[meta["lat"].notna() & meta["lon"].notna()]
    row, col = cell_of(gps["lat"].to_numpy(), gps["lon"].to_numpy(), rule.cell_deg)
    cells = pd.DataFrame(
        {
            "row": row,
            "col": col,
            "lat": gps["lat"].to_numpy(),
            "lon": gps["lon"].to_numpy(),
            "date": _dates(gps).to_numpy(),
        }
    )
    cells["month"] = cells["date"].dt.to_period("M")
    stats = cells.groupby(["row", "col"]).agg(
        months=("month", "nunique"),
        days=("date", "nunique"),
        photos=("date", "size"),
        lat=("lat", "median"),
        lon=("lon", "median"),
    )
    stats = stats.reset_index().sort_values(
        ["months", "days", "photos", "row", "col"],
        ascending=[False, False, False, True, True],
    )
    found: list[tuple[float, float]] = []
    for cell in stats.itertuples(index=False):
        if found and cell.months < rule.home_months:
            break
        if all(distance_km(*h, cell.lat, cell.lon) > rule.away_km for h in found):
            found.append((float(cell.lat), float(cell.lon)))
    return tuple(found)


def year_rule(manifest: pd.DataFrame, year: int, rule: TripRule) -> TripRule:
    """Return the trip rule with the homes of one year.

    The estimate takes the own GPS photos of the 12 months that end at the
    last own GPS photo of the year. So a year that starts with a holiday
    keeps the homes of the year before.

    Parameters
    ----------
    manifest : pd.DataFrame
        The photos of all years: ``year``, ``datetaken``, ``lat``, ``lon`` and
        ``own``.
    year : int
        Calendar year.
    rule : TripRule
        The thresholds.

    Returns
    -------
    TripRule
        The rule with the homes, or without one when the year has no own GPS
        photo.
    """
    own = manifest[manifest["own"] & manifest["lat"].notna() & manifest["lon"].notna()]
    last = own.loc[own["year"] == year, "datetaken"].max()
    since = last - pd.DateOffset(months=12)
    recent = own[(own["datetaken"] > since) & (own["datetaken"] <= last)]
    return replace(rule, homes=homes(recent, rule))


def detect(meta: pd.DataFrame, rule: TripRule) -> pd.DataFrame:
    """Find the trips of one year.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``, ``lat`` and ``lon``.
    rule : TripRule
        Thresholds and the homes (see :func:`year_rule`).

    Returns
    -------
    pd.DataFrame
        One row per trip in time order with ``TRIP_COLUMNS``: first and
        last local date.
    """
    empty = pd.DataFrame({c: [] for c in TRIP_COLUMNS})
    if not rule.homes or meta.empty:
        return empty
    date = _dates(meta)
    dist = _home_distances(meta, rule.homes).min(axis=0)
    known = pd.Series(dist, index=date.to_numpy()).dropna()
    known = known.groupby(level=0).median().sort_index()
    rows = [
        (run[0].date().isoformat(), run[-1].date().isoformat())
        for run in _away_runs(known, rule)
        if (run[-1] - run[0]).days + 1 >= rule.min_days
    ]
    return pd.DataFrame(rows, columns=list(TRIP_COLUMNS)) if rows else empty


def trip_of(meta: pd.DataFrame, trips: pd.DataFrame) -> np.ndarray:
    """Trip index per photo, -1 outside trips.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``.
    trips : pd.DataFrame
        Output of :func:`detect`.

    Returns
    -------
    np.ndarray
        Index into ``trips`` per row.
    """
    date = _dates(meta).to_numpy()
    label = np.full(len(meta), -1, dtype=np.int64)
    for i, (start, end) in enumerate(zip(trips["start"], trips["end"], strict=True)):
        inside = (date >= np.datetime64(start)) & (date <= np.datetime64(end))
        label[inside] = i
    return label


def home_of(meta: pd.DataFrame, trip: np.ndarray, homes) -> np.ndarray:
    """Home index per photo, -1 in trips.

    A day belongs to the home that is nearest to most of its own GPS photos.
    A day without one takes the home of the day before, and the first days
    take the home of the day after. So the trips and the homes split the
    year.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``, ``lat``, ``lon`` and ``own``.
    trip : np.ndarray
        Trip index per row (see :func:`trip_of`).
    homes : tuple[tuple[float, float], ...]
        Positions of the homes.

    Returns
    -------
    np.ndarray
        Index into ``homes`` per row; -1 for each row when no day outside
        trips has a position.
    """
    label = np.full(len(meta), -1, dtype=np.int64)
    date = _dates(meta)
    known = (trip < 0) & (meta["own"] & meta["lat"].notna()).to_numpy(bool)
    if not homes or not known.any():
        return label
    nearest = _home_distances(meta[known], homes).argmin(axis=0)
    of_day = (
        pd.Series(nearest)
        .groupby(date[known].to_numpy())
        .agg(lambda found: np.bincount(found).argmax())
    )
    outside = trip < 0
    days = np.unique(date[outside].to_numpy())
    of_day = of_day.reindex(days).ffill().bfill()
    label[outside] = of_day.loc[date[outside].to_numpy()].to_numpy(np.int64)
    return label


def day_of(meta: pd.DataFrame) -> np.ndarray:
    """Local date of each photo.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``.

    Returns
    -------
    np.ndarray
        ``YYYY-MM-DD`` per row.
    """
    return _dates(meta).dt.strftime("%Y-%m-%d").to_numpy()


def events(meta: pd.DataFrame, trips: pd.DataFrame) -> np.ndarray:
    """Event label per photo: its trip, else its local date.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``.
    trips : pd.DataFrame
        Output of :func:`detect`.

    Returns
    -------
    np.ndarray
        Labels 0..E-1; trips first, then the days outside trips in time
        order.
    """
    trip = trip_of(meta, trips)
    day = _dates(meta).to_numpy()
    outside = trip < 0
    _, day_label = np.unique(day[outside], return_inverse=True)
    label = trip.copy()
    label[outside] = len(trips) + day_label
    return label
