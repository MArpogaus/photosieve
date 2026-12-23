# %% Description
"""Trips, events and per-event quotas of one year.

A trip is a run of days away from home, found from the GPS positions of
the photos. An event is a trip or one day outside trips. The quotas limit
each event to a share of the suggestions that grows with its photo count
to the power ``b``; ``b`` is fitted on the favorites of the training years.
"""

# %% Imports
from dataclasses import dataclass

import numpy as np
import pandas as pd

# %% Globals
EARTH_KM = 6371.0088
EXPONENTS = np.round(np.arange(0, 1.5001, 0.05), 2)
TRIP_COLUMNS = ("start", "end", "days", "photos", "place", "km")


@dataclass(frozen=True)
class TripRule:
    """Thresholds of the trip detection.

    Attributes
    ----------
    away_km : float
        A day is away when the median distance of its GPS photos from home
        exceeds this.
    min_days : int
        Shortest trip in calendar days.
    max_gap_days : int
        Most days without GPS photos between two away days of one trip.
    cell_deg : float
        Grid cell of the home estimate in degrees.
    home : tuple[float, float] | None
        Fixed home position; ``None`` estimates it.
    """

    away_km: float = 50.0
    min_days: int = 2
    max_gap_days: int = 1
    cell_deg: float = 0.1
    home: tuple[float, float] | None = None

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
        home = block.get("home")
        return cls(
            away_km=float(block.get("away_km", cls.away_km)),
            min_days=int(block.get("min_days", cls.min_days)),
            max_gap_days=int(block.get("max_gap_days", cls.max_gap_days)),
            cell_deg=float(block.get("cell_deg", cls.cell_deg)),
            home=None if home is None else (float(home[0]), float(home[1])),
        )


# %% Private helpers
def _dates(meta: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(meta["datetaken"]).dt.normalize()


def _mode(values: pd.Series) -> str:
    named = values[values != ""]
    if named.empty:
        return ""
    counts = named.value_counts()
    return str(min(counts[counts == counts.max()].index))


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


def _trip_row(
    meta: pd.DataFrame,
    date: pd.Series,
    dist: np.ndarray,
    run: list[pd.Timestamp],
    away_km: float,
) -> dict:
    start, end = run[0], run[-1]
    inside = ((date >= start) & (date <= end)).to_numpy()
    away = inside & (dist > away_km)
    return {
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "days": (end - start).days + 1,
        "photos": int(inside.sum()),
        "place": _mode(meta["place"][inside]),
        "km": round(float(np.median(dist[away]))),
    }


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


def home(meta: pd.DataFrame, cell_deg: float) -> tuple[float, float] | None:
    """Estimate home: the cell with GPS photos in the most distinct months.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``, ``lat`` and ``lon``.
    cell_deg : float
        Cell size in degrees.

    Returns
    -------
    tuple[float, float] | None
        Median position of the photos of that cell; ``None`` without GPS.
        Ties go to the cell with more distinct days, then more photos, then
        the smaller cell key. Months come first, so a holiday of a few weeks
        does not beat a home with sparse GPS photos over the year.
    """
    gps = meta[meta["lat"].notna() & meta["lon"].notna()]
    if gps.empty:
        return None
    cells = pd.DataFrame(
        {
            "row": np.floor(gps["lat"].to_numpy() / cell_deg).astype(np.int64),
            "col": np.floor(gps["lon"].to_numpy() / cell_deg).astype(np.int64),
            "date": _dates(gps).to_numpy(),
        }
    )
    cells["month"] = cells["date"].dt.to_period("M")
    stats = cells.groupby(["row", "col"]).agg(
        months=("month", "nunique"), days=("date", "nunique"), photos=("date", "size")
    )
    stats = stats.reset_index().sort_values(
        ["months", "days", "photos", "row", "col"],
        ascending=[False, False, False, True, True],
    )
    best = stats.iloc[0]
    inside = (cells["row"] == best["row"]).to_numpy() & (
        cells["col"] == best["col"]
    ).to_numpy()
    return (
        float(np.median(gps["lat"].to_numpy()[inside])),
        float(np.median(gps["lon"].to_numpy()[inside])),
    )


def detect(meta: pd.DataFrame, rule: TripRule) -> pd.DataFrame:
    """Find the trips of one year.

    Parameters
    ----------
    meta : pd.DataFrame
        Photos with ``datetaken``, ``lat``, ``lon`` and ``place``.
    rule : TripRule
        Thresholds and an optional fixed home.

    Returns
    -------
    pd.DataFrame
        One row per trip in time order with ``TRIP_COLUMNS``: first and
        last local date, calendar days, photos (GPS or not), the most
        frequent place and the median distance of its away photos in km.
    """
    empty = pd.DataFrame({c: [] for c in TRIP_COLUMNS})
    base = rule.home if rule.home is not None else home(meta, rule.cell_deg)
    if base is None or meta.empty:
        return empty
    date = _dates(meta)
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    dist = distance_km(base[0], base[1], lat, lon)
    known = pd.Series(dist, index=date.to_numpy()).dropna()
    known = known.groupby(level=0).median().sort_index()
    rows = [
        _trip_row(meta, date, dist, run, rule.away_km)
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


def fit_exponent(
    sizes: list[np.ndarray], favorites: list[np.ndarray], grid=EXPONENTS
) -> float:
    """Fit ``b`` of quota ∝ n^b by the multinomial likelihood.

    Parameters
    ----------
    sizes : list[np.ndarray]
        Photos per event, one array per training year.
    favorites : list[np.ndarray]
        Favorites per event, aligned with ``sizes``.
    grid : array_like, optional
        Candidate exponents, by default 0 to 1.5 in steps of 0.05.

    Returns
    -------
    float
        The candidate with the largest likelihood; the smallest on ties.
    """
    best, best_ll = float(grid[0]), -np.inf
    for b in grid:
        ll = 0.0
        for n, f in zip(sizes, favorites, strict=True):
            keep = n > 0
            log_n = np.log(n[keep])
            weight = b * log_n
            norm = np.logaddexp.reduce(weight)
            ll += float((f[keep] * (weight - norm)).sum())
        if ll > best_ll + 1e-9:
            best, best_ll = float(b), ll
    return best


def quotas(sizes: np.ndarray, k: int, b: float, cap: np.ndarray) -> np.ndarray:
    """Most slots per event: its share of ``k`` by ``size ** b``, rounded up.

    Parameters
    ----------
    sizes : np.ndarray
        Photos per event, all positive.
    k : int
        Slots.
    b : float
        Exponent.
    cap : np.ndarray
        Most slots per event, such as its number of moments.

    Returns
    -------
    np.ndarray
        ``ceil(k * size**b / sum(size**b))``, at most ``cap``. The sum is at
        least ``k`` unless the caps bind, so the scores decide inside the
        limits.
    """
    if len(sizes) == 0 or k <= 0:
        return np.zeros(len(sizes), dtype=np.int64)
    weight = np.exp(b * np.log(sizes.astype(np.float64)))
    share = np.ceil(k * weight / weight.sum() - 1e-9).astype(np.int64)
    return np.minimum(share, cap)


def table(year: int, trips: list[dict], outside: dict) -> str:
    """Format the trips of a year as a plain-text table.

    Parameters
    ----------
    year : int
        Calendar year.
    trips : list[dict]
        Rows of :func:`detect` plus ``suggested``.
    outside : dict
        ``photos`` and ``suggested`` outside trips.

    Returns
    -------
    str
        The table; two lines when no trip was found.
    """
    tail = (
        f"Outside trips: {outside['photos']} photos, {outside['suggested']} suggested."
    )
    if not trips:
        return f"Trips of {year}: none found.\n{tail}"
    lines = [
        f"Trips of {year}: {len(trips)}.",
        (
            f"{'start':<10}  {'end':<10}  {'days':>4}  {'photos':>6}  "
            f"{'suggested':>9}  {'km':>5}  place"
        ),
    ]
    lines.extend(
        f"{t['start']:<10}  {t['end']:<10}  {t['days']:>4}  {t['photos']:>6}  "
        f"{t['suggested']:>9}  {t['km']:>5}  {t['place']}".rstrip()
        for t in trips
    )
    return "\n".join([*lines, tail])
