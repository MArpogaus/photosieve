# %% Description
"""Weighted grade: the mean of other grades with the weights of the config."""

# %% Imports
import pandas as pd


# %% Public functions
def weighted(
    table: pd.DataFrame, weights: dict[str, float], within: str | None = None
) -> pd.Series:
    """Return the weighted mean of the known grades of each photo.

    With ``within``, the grade compares the photos of one group only. There a
    grade counts only when all photos of the group have it. A photo without a
    group has no such grade.
    """
    grades = table[list(weights)].astype(float)
    if within:
        group = table[within].astype(object)
        complete = grades.notna().groupby(group, dropna=False).transform("all")
        grades = grades.where(complete).where(group.notna())
    share = grades.notna() * pd.Series(weights, dtype=float)
    total = share.sum(axis=1)
    return (grades.fillna(0) * share).sum(axis=1) / total.where(total > 0)
