# %% Description
"""Places and trips of all years of one user.

A place is a cluster of positions within ``RADIUS_KM`` of its centre. A
place with photos in many months is regular for that time: it is a place of
everyday life, found without a setting. A trip is a run of photos away from
each regular place in one time frame. It spans a night, or no place
holds ``MAIN_SHARE`` of its photos. All other photos belong to their place.
An event is one month of a trip, or one day outside trips.
"""

# %% Imports
import numpy as np
import pandas as pd

# %% Globals
EARTH_KM = 6371.0088
CELL_DEG = 0.02
RADIUS_KM = 10.0
REGULAR_MONTHS = 6
MAIN_SHARE = 0.8
COUNTRY_SHARE = 0.2
NIGHT_END_H = 5
NEAR_KM = 50.0
MAX_GAP_DAYS = 14.0
PLACE_COLUMNS = ("trip", "town", "name")


# %% Private helpers
def _nearest(lat: np.ndarray, lon: np.ndarray, centres: np.ndarray):
    place, best = np.full(len(lat), -1, np.int64), np.full(len(lat), np.inf)
    for i, centre in enumerate(centres):
        km = distance_km(*centre, lat, lon)
        closer = km < best
        place[closer], best[closer] = i, km[closer]
    return place, best


def _cluster(own: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cell = [np.floor(own[c] / CELL_DEG).rename(f"{c}_cell") for c in ("lat", "lon")]
    cells = own.groupby(cell)
    bins = cells.agg(
        days=("date", "nunique"), lat=("lat", "median"), lon=("lon", "median")
    )
    order = np.argsort(-bins["days"].to_numpy(), kind="stable")
    lat, lon = bins["lat"].to_numpy(), bins["lon"].to_numpy()
    centres = np.zeros((0, 2))
    for i in order:
        km = distance_km(lat[i], lon[i], centres[:, 0], centres[:, 1])
        if not (km <= RADIUS_KM).any():
            centres = np.vstack([centres, [lat[i], lon[i]]])
    return centres, _nearest(lat, lon, centres)[0][cells.ngroup().to_numpy()]


def _regular(own: pd.DataFrame, n: int) -> np.ndarray:
    month = own["month"].to_numpy()
    seen = np.zeros((n, month.max() + 23), np.int8)
    seen[own["place"], month + 11] = 1
    windows = np.lib.stride_tricks.sliding_window_view
    count = windows(windows(seen, 12, axis=1).sum(axis=2), 12, axis=1).max(axis=2)
    days = own.groupby("place")["date"].nunique().reindex(range(n)).to_numpy()
    best = np.lexsort((np.broadcast_to(days[:, None], count.shape), count), axis=0)[-1]
    regular = count >= REGULAR_MONTHS
    bare = np.flatnonzero(~regular.any(axis=0))
    regular[best[bare], bare] = True
    return regular


def _runs(away: pd.DataFrame, regular_before: np.ndarray) -> np.ndarray:
    gap = away["datetaken"].diff().dt.total_seconds().to_numpy() / 86400
    km = np.minimum(away["km"], away["km"].shift()).to_numpy()
    limit = np.where(km < NEAR_KM, 0.5, np.minimum(MAX_GAP_DAYS, 3 + km / 1000))
    via_regular = np.diff(regular_before, prepend=0) > 0
    limit = np.where(via_regular, np.minimum(1.0, km / 200), limit)
    return np.cumsum(gap > limit)


def _names(photos: pd.DataFrame, by: str, column: str) -> pd.Series:
    named = photos[photos[column] != ""]
    counts = named.groupby([by, column]).size().reset_index(name="n")
    counts = counts.sort_values([by, "n", column], ascending=[True, False, True])
    return counts.drop_duplicates(by).set_index(by)[column]


def _trip_name(
    run: pd.DataFrame, towns: pd.Series, countries: pd.Series, regular: np.ndarray
) -> str:
    share = run["place"].value_counts(normalize=True).sort_index()
    town = towns.get(share.idxmax(), "")
    known = run.loc[run["country"] != "", "country"]
    country = known.value_counts().sort_index().idxmax() if len(known) else ""
    months = regular[:, run["month"].min() : run["month"].max() + 1]
    everyday = set(countries.reindex(np.flatnonzero(months.any(axis=1))))
    if share.max() >= MAIN_SHARE or country in everyday:
        return town or country
    part = known.map(known.value_counts(normalize=True))
    visited = known[part >= COUNTRY_SHARE].unique()
    return ", ".join(c for c in visited if c not in everyday) or country or town


def _add_trips(
    found: pd.DataFrame, photos: pd.DataFrame, own: pd.DataFrame, place: pd.Series,
    centres: np.ndarray, towns: pd.Series, min_photos: int,
) -> None:  # fmt: skip
    regular = _regular(own, len(centres))
    lat, lon, month = (own[c].to_numpy() for c in ("lat", "lon", "month"))
    km = np.full(len(own), np.inf)
    for i in np.flatnonzero(regular.any(axis=1)):
        on = regular[i, month]
        km[on] = np.minimum(km[on], distance_km(*centres[i], lat[on], lon[on]))
    everyday = regular[own["place"], month]
    away = own.assign(km=km)[~everyday]
    countries = _names(own, "place", "country")
    taken, shown = photos["datetaken"], photos["preview"] != ""
    for _, run in away.groupby(_runs(away, np.cumsum(everyday)[~everyday])):
        first, last = run["datetaken"].iloc[0], run["datetaken"].iloc[-1]
        night = pd.Timedelta(hours=NIGHT_END_H)
        one_day = (first - night).date() == (last - night).date()
        one_day |= first.date() == last.date()
        if one_day and run["place"].value_counts(normalize=True).max() >= MAIN_SHARE:
            continue
        inside = taken.between(first, last)
        member = inside & (photos["lat"].isna() | place.isin(run["place"].unique()))
        if (member & shown).sum() < min_photos:
            continue
        key = str(first.date())
        while (found["trip"] == key).any():
            key = f"{first.date()}-{int(key[11:] or 1) + 1}"
        found.loc[member, "trip"] = key
        found.loc[member, "town"] = ""
        found.loc[member, "name"] = _trip_name(run, towns, countries, regular)


# %% Public functions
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


def locate(manifest: pd.DataFrame, min_photos: int | None) -> pd.DataFrame:
    """Give each photo of a user its trip or its place.

    The own photos with a position make the places and the trips, in the
    order of their local time:

    1. The cells of ``CELL_DEG`` with the most days become the centres of the
       places. A cell within ``RADIUS_KM`` of a centre joins it.
    2. A place is regular in a month when it has photos in at least
       ``REGULAR_MONTHS`` months of a window of 12 months around it. Without
       such a place, the one with the most months is regular.
    3. The photos outside the regular places form runs. A run ends when the
       time to the next such photo passes a limit. The limit follows the
       distance of the nearer photo from the regular places. With a photo at
       a regular place in between, it is the time that a way home and back
       takes, at most 1 day. Such a photo within less time comes from
       another person. Else the limit is 12 hours within ``NEAR_KM``, and
       3 days plus 1 day per 1000 km farther away, at most ``MAX_GAP_DAYS``.
    4. A run is a trip when it spans a night, or when no place holds
       ``MAIN_SHARE`` of its photos.
    5. A photo between the first and the last photo of a trip joins it when
       it has no position or lies at a place of the trip.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`photosieve.data.read_manifest`, all years.
    min_photos : int | None
        Fewest photos with a preview of a trip; the photos of a smaller one
        belong to their places. ``None`` makes no trips.

    Returns
    -------
    pd.DataFrame
        One row per photo with the index ``fileid`` and ``PLACE_COLUMNS``:
        ``trip`` is the key of the trip, its first date, with ``-2`` for a
        second trip of that date. ``town`` is the name of the place of a
        photo outside trips, the most frequent one of its year. ``name`` is
        the name of the trip: the town with ``MAIN_SHARE`` of its photos,
        else each country with ``COUNTRY_SHARE`` of them in the order of the
        visit, without a country of a regular place. When most photos lie in
        such a country, it is the main town. Each is empty when there is none.
    """
    photos = manifest.sort_values(["datetaken", "fileid"]).reset_index(drop=True)
    found = pd.DataFrame("", index=photos.index, columns=list(PLACE_COLUMNS))
    has_gps = photos["lat"].notna() & photos["lon"].notna()
    own = photos[has_gps & photos["own"]].rename(columns={"place": "town"})
    own = own.assign(date=own["datetaken"].dt.normalize())
    if len(own):
        month = own["datetaken"].dt.year * 12 + own["datetaken"].dt.month
        own["month"] = month - month.min()
        centres, own["place"] = _cluster(own)
        shared = photos[has_gps & ~photos["own"]]
        place = pd.Series(-1, index=photos.index)
        place[own.index] = own["place"]
        near, km = _nearest(shared["lat"].to_numpy(), shared["lon"].to_numpy(), centres)
        place[shared.index] = np.where(km <= RADIUS_KM, near, -1)
        towns = _names(own, "place", "town")
        by_year = place * 10_000 + photos["datetaken"].dt.year
        names = _names(own.assign(by_year=by_year), "by_year", "town")
        town = by_year.map(names).astype(object)
        found["town"] = town.fillna(place.map(towns).astype(object)).fillna("")
        if min_photos is not None:
            _add_trips(found, photos, own, place, centres, towns, min_photos)
    return found.set_index(photos["fileid"])


def events(trip: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Event label per photo: one month of its trip, else its local date.

    The motives of an event need the distances of all its photo pairs, so
    the months keep a long trip small.

    Parameters
    ----------
    trip : np.ndarray
        Key of the trip per row, empty outside trips.
    day : np.ndarray
        Local date per row, ``YYYY-MM-DD``.

    Returns
    -------
    np.ndarray
        Labels 0..E-1.
    """
    names = [f"{t}/{d[:7]}" if t else d for t, d in zip(trip, day, strict=True)]
    return pd.factorize(np.array(names, dtype=object))[0].astype(np.int64)
