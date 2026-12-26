# %% Description
"""Learn: compare grades with the liked photos, and fit the taste model."""

# %% Imports
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from photosieve.grades.taste import inputs, taste

# %% Globals
ALPHAS = np.logspace(3, -3, 13)


# %% Private helpers
def _top_share(grade: pd.Series, liked: pd.Series) -> float:
    top = grade == grade.max()
    return float(liked[top].mean())


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    beside = table["scene"].isin(table.loc[table["liked"], "scene"].dropna())
    return table[table["liked"] | ~beside]


def _model(table: pd.DataFrame) -> dict[str, list[float]]:
    rows = _rows(table)
    scaler = StandardScaler()
    x, year = scaler.fit_transform(inputs(rows)), rows["day"].dt.year
    folds = GroupKFold(min(5, year.nunique())).split(x, rows["liked"], year)
    ranker = LogisticRegressionCV(
        alphas=ALPHAS,
        cv=list(folds),
        scoring="average_precision",
        class_weight="balanced",
        max_iter=5000,
    ).fit(x, rows["liked"])
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": ranker.coef_[0].tolist(),
    }


def _recall(grade: pd.Series, table: pd.DataFrame) -> float:
    one = table.assign(grade=grade).sort_values("grade", ascending=False)
    shown = one[one["scene"].isna() | ~one["scene"].duplicated()]
    count = int(table["liked"].sum())
    return float(shown["liked"].head(2 * count).sum() / count)


# %% Public functions
def compare(table: pd.DataFrame, grades: list[str]) -> pd.DataFrame:
    """Count how often each grade puts a liked photo on top of its scene.

    Only scenes with liked and other photos count, and only when all photos have
    the grade and it differs. ``wins`` counts a tie by its share. ``chance`` is what
    a random order wins.
    """
    rows = []
    scenes = [s for _, s in table.groupby("scene") if 0 < s["liked"].sum() < len(s)]
    for name in grades:
        used = [s for s in scenes if s[name].notna().all() and s[name].nunique() > 1]
        wins = sum(_top_share(s[name], s["liked"]) for s in used)
        chance = sum(s["liked"].mean() for s in used)
        rows.append((name, len(scenes), len(used), round(wins, 1), round(chance, 1)))
    return pd.DataFrame(rows, columns=["grade", "scenes", "used", "wins", "chance"])


def fit(
    table: pd.DataFrame, min_liked: int, min_years: int, min_gain: float
) -> tuple[dict | None, pd.DataFrame]:
    """Fit the taste model, and test it on years that it did not learn from.

    Each year with ``min_liked`` liked photos is the test year once. The test
    counts the liked photos among the best ones, twice as many as there are liked
    photos. The model is None when it does not find ``min_gain`` more of them than
    ``quality`` does, or when fewer than ``min_years`` such years exist.
    """
    known = table[table["embedding"].notna() & table["day"].notna()]
    year = known["day"].dt.year
    liked = known.groupby(year)["liked"].sum()
    years = liked.index[liked >= min_liked]
    known, rows = known[year.isin(years)], []
    for held in years if len(years) >= min_years else []:
        test, train = (
            known[known["day"].dt.year == held],
            known[known["day"].dt.year != held],
        )
        grade = taste(test, _model(train))
        rows.append((held, _recall(grade, test), _recall(test["quality"], test)))
    report = pd.DataFrame(rows, columns=["year", "taste", "quality"]).round(3)
    gain = (report["taste"] - report["quality"]).mean()
    return (_model(known) if gain >= min_gain else None), report
