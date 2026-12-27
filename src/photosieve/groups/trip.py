# %% Description
"""Trip: a run of photos away from the places of everyday life.

A place with photos in many months of a year is regular for that time. The own
photos away from the regular places form runs. A run is a trip when it spans a
night, or when no place holds most of its photos.
"""

# %% Imports
import numpy as np
import pandas as pd
from pandas.api.indexers import FixedForwardWindowIndexer

from photosieve.groups.place import distance_km

# %% Globals
COLUMNS = ["trip", "trip_source"]
WINDOW = 12
FORWARD = FixedForwardWindowIndexer(window_size=WINDOW)
NIGHT_END = pd.Timedelta(hours=5)
NEAR_LIMIT_DAYS = 0.5
FAR_LIMIT_DAYS = 3
KM_PER_DAY = 1000
HOME_KM_PER_DAY = 200


# %% Private helpers
def _regular(own: pd.DataFrame, months: int) -> pd.DataFrame:
    seen = own.groupby(["place", "month"]).size().unstack(fill_value=0) > 0
    span = range(own["month"].min() - WINDOW + 1, own["month"].max() + WINDOW)
    seen = seen.reindex(columns=span, fill_value=False).astype(int)
    ahead = seen.T.rolling(FORWARD, min_periods=1).sum()
    count = ahead.rolling(WINDOW, min_periods=1).max().T
    count = count[range(own["month"].min(), own["month"].max() + 1)]
    days = own.groupby("place")["day"].nunique()
    regular = count >= months
    bare = regular.columns[~regular.any()]
    order = count.assign(days=days)
    for month in bare:
        top = order.sort_values([month, "days"], ascending=False, kind="stable")
        regular.loc[top.index[0], month] = True
    return regular


def _km_to_regular(own: pd.DataFrame, regular: pd.DataFrame) -> pd.Series:
    spots = own[["lat", "lon"]].to_numpy()
    centers = own.groupby("place")[["lat", "lon"]].median()
    km = pd.Series(np.inf, index=own.index)
    for name in regular.index[regular.any(axis=1)]:
        on = regular.loc[name].reindex(own["month"]).to_numpy()
        away = distance_km(spots, centers.loc[name].to_numpy())
        km = km.where(~on, np.minimum(km, away))
    return km


def _runs(
    away: pd.DataFrame, visits: pd.Series, near_km: float, max_gap_days: float
) -> pd.Series:
    gap = away["taken"].diff().dt.total_seconds() / 86400
    km = np.minimum(away["km"], away["km"].shift())
    far = np.minimum(max_gap_days, FAR_LIMIT_DAYS + km / KM_PER_DAY)
    limit = np.where(km < near_km, NEAR_LIMIT_DAYS, far)
    via_home = np.minimum(1, km / HOME_KM_PER_DAY)
    limit = np.where(visits.diff() == 0, limit, via_home)
    return (gap > limit).cumsum()


def _is_trip(run: pd.DataFrame, main_share: float) -> bool:
    first, last = run["taken"].iloc[0], run["taken"].iloc[-1]
    one_day = (first - NIGHT_END).date() == (last - NIGHT_END).date()
    one_day |= first.date() == last.date()
    return not one_day or run["place"].value_counts(normalize=True).max() < main_share


def _members(table: pd.DataFrame, run: pd.DataFrame) -> pd.Series:
    first, last = run["taken"].iloc[0], run["taken"].iloc[-1]
    timed = table["taken"].between(first, last)
    named = table["taken"].isna() & table["day"].between(first.normalize(), last)
    here = table["lat"].isna() | table["place"].isin(run["place"].unique())
    return (timed | named) & here


# %% Public functions
def trip(
    table: pd.DataFrame,
    regular_months: int,
    main_share: float,
    near_km: float,
    max_gap_days: float,
    min_photos: int,
) -> pd.DataFrame:
    """Label the trip of each photo with the date of its first day.

    A photo without a position joins the trip of its time. ``trip_source`` is
    ``time``, or ``name`` for a date from the file name. A run ends when the time
    to the next photo away from the regular places is too long. That limit grows
    with the distance, up to ``max_gap_days``. A run with fewer than
    ``min_photos`` photos is no trip.
    """
    found = pd.DataFrame(pd.NA, index=table.index, columns=COLUMNS, dtype=object)
    own = table[table["own"] & table["place"].notna() & table["taken"].notna()]
    if own.empty:
        return found
    own = own.sort_index().sort_values("taken", kind="stable")
    own = own.assign(month=own["taken"].dt.year * 12 + own["taken"].dt.month)
    regular = _regular(own, regular_months)
    everyday = pd.Series(
        [regular.at[p, m] for p, m in zip(own["place"], own["month"], strict=True)],
        index=own.index,
    )
    away = own.assign(km=_km_to_regular(own, regular))[~everyday]
    visits = everyday.cumsum()[~everyday]
    for _, run in away.groupby(_runs(away, visits, near_km, max_gap_days)):
        member = _members(table, run) & found["trip"].isna()
        readable = member & table["embedding"].notna()
        if not _is_trip(run, main_share) or readable.sum() < min_photos:
            continue
        name = str(run["taken"].iloc[0].date())
        same = found["trip"].str.startswith(name, na=False)
        again = found.loc[same, "trip"].nunique()
        found.loc[member, "trip"] = f"{name}-{again + 1}" if again else name
        source = np.where(table["taken"].isna()[member], "name", "time")
        found.loc[member, "trip_source"] = source
    return found
