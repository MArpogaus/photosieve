# %% Description
"""Synthetic photo libraries with a planted taste, for tests.

The generator uses numpy only; Pillow encodes the JPEG files. It does not
import the model under test.

``warm_taste``: photos come in moments (bursts of near-duplicates, seconds
apart; moments are hours apart). The user likes a moment when its scene is
warm (hue near red-orange) with probability ``p_like_warm``, else with
``p_like_other``. In a liked moment the favorite is the sharpest photo.
"""

# %% Imports
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

# %% Globals
PREVIEW_W, PREVIEW_H = 96, 72
UTC_OFFSET_S = 3600
BLUR_LEVELS = (0, 1, 2, 3)
HOME = (50.0, 10.0)
HOME_PLACE = "Home town"
FIRST_FILEID = 100


# %% Private helpers
def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    k = (np.array([5.0, 3.0, 1.0]) + h * 6) % 6
    return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


def _upsample(small: np.ndarray, h: int, w: int) -> np.ndarray:
    rows = np.linspace(0, small.shape[0] - 1, h)
    cols = np.linspace(0, small.shape[1] - 1, w)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    r1 = np.minimum(r0 + 1, small.shape[0] - 1)
    c1 = np.minimum(c0 + 1, small.shape[1] - 1)
    fr, fc = (rows - r0)[:, None, None], (cols - c0)[None, :, None]
    top = small[r0][:, c0] * (1 - fc) + small[r0][:, c1] * fc
    bottom = small[r1][:, c0] * (1 - fc) + small[r1][:, c1] * fc
    return top * (1 - fr) + bottom * fr


def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    if radius == 0:
        return img
    size = 2 * radius + 1
    kernel = np.ones(size) / size
    pad = np.pad(img, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    rows = np.apply_along_axis(np.convolve, 0, pad, kernel, mode="valid")
    return np.apply_along_axis(np.convolve, 1, rows, kernel, mode="valid")


def _hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def _preview_rel(fileid: int) -> str:
    digest = hashlib.md5(str(fileid).encode()).hexdigest()[:7]
    return "/".join([*digest, str(fileid), "1024-768.jpg"])


def _offset(lat: float, lon: float, km: float, bearing: float) -> tuple[float, float]:
    dlat = km / 111.2 * np.cos(bearing)
    dlon = km / (111.2 * np.cos(np.radians(lat))) * np.sin(bearing)
    return lat + dlat, lon + dlon


def _plan_trips(rng: np.random.Generator, year: int, n: int) -> list[dict]:
    slot = 360 // n
    plan = []
    for i in range(n):
        first = slot * i + int(rng.integers(2, slot - 12))
        days = int(rng.integers(2, 10))
        lat, lon = _offset(*HOME, rng.uniform(200, 1500), rng.uniform(0, 2 * np.pi))
        plan.append(
            {
                "start": datetime(year, 1, 1, tzinfo=UTC).timestamp() + first * 86400,
                "days": days,
                "lat": lat,
                "lon": lon,
                "place": f"Trip town {year}-{i}",
                "country": "Homeland" if i % 2 else "Farland",
            }
        )
    return plan


def _trip_at(plan: list[dict], local_epoch: float) -> dict | None:
    for trip in plan:
        if trip["start"] <= local_epoch < trip["start"] + trip["days"] * 86400:
            return trip
    return None


def _moment(rng, t, hue_center, hue_halfwidth, p_like_warm, p_like_other):
    hue = rng.uniform()
    warm = _hue_distance(hue, hue_center) <= hue_halfwidth
    is_liked = rng.uniform() < (p_like_warm if warm else p_like_other)
    size = int(min(rng.geometric(0.4), 6))
    base = _hsv_to_rgb(hue, rng.uniform(0.5, 0.9), rng.uniform(0.5, 0.9))
    smooth = _upsample(rng.uniform(-1, 1, (6, 8, 3)), PREVIEW_H, PREVIEW_W)
    fine = rng.uniform(-1, 1, (PREVIEW_H, PREVIEW_W, 1))
    scene = base + 0.15 * smooth + 0.2 * fine
    blurs = rng.choice(BLUR_LEVELS, size=size)
    favorite_index = int(np.argmin(blurs)) if is_liked else -1
    shots = []
    for i in range(size):
        t += rng.uniform(1, 8)
        img = _box_blur(scene, int(blurs[i]))
        img = img + rng.normal(0, 0.01, img.shape)
        pixels = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
        shots.append((t, pixels, i == favorite_index, rng.uniform()))
    return is_liked, shots


def _trip_moments(trip_rng: np.random.Generator, trip: dict, taste: tuple) -> list:
    moments = []
    for day in range(trip["days"]):
        for _ in range(int(trip_rng.integers(1, 4))):
            hour = trip_rng.uniform(9, 20)
            t = trip["start"] + day * 86400 + hour * 3600 - UTC_OFFSET_S
            moments.append(_moment(trip_rng, t, *taste))
    return moments


def _year_moments(
    rng: np.random.Generator,
    trip_rng: np.random.Generator,
    year: int,
    plan: list[dict],
    moments_per_year: int,
    taste: tuple,
) -> list:
    start = datetime(year, 1, 1, tzinfo=UTC).timestamp() + 86400
    spacing = (365 - 2) * 86400 / moments_per_year
    moments = [
        _moment(rng, start + m * spacing + rng.uniform(0, spacing / 2), *taste)
        for m in range(moments_per_year)
    ]
    for trip in plan:
        moments.extend(_trip_moments(trip_rng, trip, taste))
    return moments


def _trip_record(trip: dict) -> dict:
    day = datetime.fromtimestamp(trip["start"], tz=UTC).date()
    return {
        "start": day.isoformat(),
        "days": trip["days"],
        "place": trip["place"],
        "country": trip["country"],
    }


def _position(
    plan: list[dict],
    trip_rng: np.random.Generator,
    local_epoch: float,
    gps_share: float,
) -> tuple:
    if not plan:
        return "", "", "", ""
    trip = _trip_at(plan, local_epoch)
    if trip is not None:
        lat, lon = trip["lat"], trip["lon"]
        place, country = trip["place"], trip["country"]
    elif trip_rng.uniform() < gps_share:
        (lat, lon), place, country = HOME, HOME_PLACE, "Homeland"
    else:
        return "", "", "", ""
    lat = round(lat + trip_rng.normal(0, 0.01), 6)
    lon = round(lon + trip_rng.normal(0, 0.01), 6)
    return lat, lon, place, country


def _save_preview(previews: Path, fileid: int, pixels: np.ndarray) -> str:
    rel = _preview_rel(fileid)
    (previews / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(previews / rel, quality=95)
    return rel


def _photo_row(
    seed: int,
    fileid: int,
    shot: tuple,
    previews: Path,
    missing_share: float,
    position: tuple,
) -> list:
    t, pixels, favorite, u = shot
    rel = _save_preview(previews, fileid, pixels) if u >= missing_share else ""
    epoch = int(t)
    local = datetime.fromtimestamp(epoch + UTC_OFFSET_S, tz=UTC)
    lat, lon, place, country = position
    return [
        fileid,
        hashlib.md5(f"{seed}:{fileid}".encode()).hexdigest(),
        local.year,
        local.strftime("%Y-%m-%d %H:%M:%S"),
        epoch, 4000, 3000, lat, lon,
        "t" if favorite else "f",
        rel, 0, 0, place, "t", "f", country, "[]",
    ]  # fmt: skip


def _write_manifest(path: Path, rows: list[list]) -> None:
    path.write_text("".join("\t".join(str(v) for v in row) + "\n" for row in rows))


# %% Public functions
def _planned_moments(rng, trip_rng, years, per_year, taste, trips):
    trips_per_year, moments_per_year = per_year
    for year in years:
        plan = _plan_trips(trip_rng, year, trips_per_year) if trips_per_year else []
        trips.extend(_trip_record(trip) for trip in plan)
        for is_liked, shots in _year_moments(
            rng, trip_rng, year, plan, moments_per_year, taste
        ):
            yield plan, is_liked, shots


def warm_taste(
    outdir: Path,
    seed: int = 0,
    years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024),
    moments_per_year: int = 60,
    p_like_warm: float = 0.85,
    p_like_other: float = 0.04,
    missing_share: float = 0.01,
    trips_per_year: int = 0,
    gps_share: float = 0.9,
) -> dict:
    """Write a manifest, previews and ``truth.json`` with a planted taste.

    With ``trips_per_year`` above 0, photos get positions: near ``HOME``,
    or at the destination of a planted trip on its days. Trips add 1 to 3
    moments per day. A second random stream draws trips and positions, so
    the photos without trips stay the same.

    Parameters
    ----------
    outdir : Path
        Gets ``manifest.tsv``, ``previews/`` and ``truth.json``.
    seed : int, optional
        Random seed, by default 0.
    years : tuple[int, ...], optional
        Calendar years, by default 2019 to 2024.
    moments_per_year : int, optional
        Moments per year, by default 60.
    p_like_warm : float, optional
        Probability to like a warm moment, by default 0.85.
    p_like_other : float, optional
        Probability to like any other moment, by default 0.04.
    missing_share : float, optional
        Share of photos without a preview, by default 0.01.
    trips_per_year : int, optional
        Planted trips per year, at most 16, by default 0.
    gps_share : float, optional
        Share of photos outside trips with a position, by default 0.9.
        Trip photos always have one.

    Returns
    -------
    dict
        The content of ``truth.json``.
    """
    rng = np.random.default_rng(seed)
    trip_rng = np.random.default_rng([seed, 1])
    hue_center, hue_halfwidth = 0.05, 0.12
    taste = (hue_center, hue_halfwidth, p_like_warm, p_like_other)
    previews = outdir / "previews"
    rows, moment_of, liked, trips = [], {}, [], []
    per_year = (trips_per_year, moments_per_year)
    moments = _planned_moments(rng, trip_rng, years, per_year, taste, trips)
    for moment_id, (plan, is_liked, shots) in enumerate(moments):
        if is_liked:
            liked.append(moment_id)
        for shot in shots:
            fileid = FIRST_FILEID + len(rows)
            position = _position(plan, trip_rng, int(shot[0]) + UTC_OFFSET_S, gps_share)
            rows.append(
                _photo_row(seed, fileid, shot, previews, missing_share, position)
            )
            moment_of[fileid] = moment_id
    outdir.mkdir(parents=True, exist_ok=True)
    _write_manifest(outdir / "manifest.tsv", rows)
    truth = {
        "generator": "warm_taste",
        "seed": seed,
        "years": list(years),
        "hue_center": hue_center,
        "hue_halfwidth": hue_halfwidth,
        "p_like_warm": p_like_warm,
        "p_like_other": p_like_other,
        "favorite_rule": "sharpest photo of a liked moment",
        "moment_of": {str(k): v for k, v in moment_of.items()},
        "liked_moments": liked,
    }
    if trips_per_year:
        truth["home"] = list(HOME)
        truth["trips"] = trips
    (outdir / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth
