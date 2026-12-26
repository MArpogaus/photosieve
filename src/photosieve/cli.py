# %% Description
"""Command line: the arguments of the commands."""

# %% Imports
import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
import yaml

from photosieve.config import read_config
from photosieve.features import FEATURES
from photosieve.grades import GRADES
from photosieve.main import (
    compare,
    extract,
    faces_to_tsv,
    fit,
    people,
    rate,
    save,
    to_tsv,
)
from photosieve.photos import read_known, read_photos
from photosieve.store import open_store


# %% Private helpers
def _names(value: str) -> list[str]:
    names = value.split(",")
    if unknown := set(names) - set(FEATURES):
        raise argparse.ArgumentTypeError(f"unknown features: {', '.join(unknown)}")
    return names


def _extract(photos: pd.DataFrame, args: argparse.Namespace, config: dict) -> None:
    with closing(open_store(args.store)) as con:
        failed = extract(photos, con, args.features, config)
    print(f"extract: done, {failed} values are missing")


def _rated(
    photos: pd.DataFrame, args: argparse.Namespace, config: dict
) -> pd.DataFrame:
    taste = getattr(args, "taste", None)
    model = json.loads(taste.read_text()) if taste else None
    with closing(open_store(args.store)) as con:
        table = rate(photos, con, config, model)
    empty = [name for name in FEATURES if table[name].isna().all()]
    if empty:
        print(f"photosieve: {args.store} has no {', '.join(empty)}", file=sys.stderr)
    return table


def _rate(photos: pd.DataFrame, args: argparse.Namespace, config: dict) -> None:
    table = _rated(photos, args, config)
    save(to_tsv(table), args.out)
    graded = int(table["quality"].notna().sum())
    print(f"rate: {len(table)} photos, {graded} with a quality grade")


def _people(photos: pd.DataFrame, args: argparse.Namespace, config: dict) -> None:
    if not config["features"]["faces"]["identify"]:
        raise ValueError("people needs an ArcFace file, set features.faces.identify")
    known = read_known(args.known)
    faces, vectors = people(_rated(photos, args, config), known, **config["people"])
    save(faces_to_tsv(faces, vectors), args.out)
    count = faces["source"].value_counts().to_dict()
    print(f"people: {len(faces)} faces, {len(known)} known, named by {count}")


def _fit(photos: pd.DataFrame, args: argparse.Namespace, config: dict) -> None:
    model, report = fit(_rated(photos, args, config), **config["fit"]["taste"])
    print(report.to_string(index=False) if len(report) else "fit: too few liked photos")
    if model:
        save(json.dumps(model), args.out)
        print("fit: the model wins")
    else:
        args.out.unlink(missing_ok=True)
        print("fit: quality stays, no model")


def _compare(photos: pd.DataFrame, args: argparse.Namespace, config: dict) -> None:
    table = _rated(photos, args, config)
    if not table["liked"].any():
        raise ValueError(f"{args.photos}: no photo has 1 in the column liked")
    grades = [*GRADES, *config["weighted"]]
    print(compare(table, grades).to_string(index=False))


COMMANDS = {
    "extract": (_extract, "compute the missing features of the photos"),
    "rate": (_rate, "write the groups and the grades of each photo"),
    "people": (_people, "name the faces like the faces that have a name"),
    "fit": (_fit, "learn your taste; keep --out only when it beats the quality"),
    "compare": (_compare, "count how often each grade finds the liked shot of a scene"),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photosieve", description="Group photos and grade them."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    added = {}
    for name, (run, text) in COMMANDS.items():
        command = added[name] = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        command.add_argument("photos", type=Path, help="a folder, or a table with path")
        command.add_argument(
            "--store",
            type=Path,
            default=Path("photosieve.sqlite"),
            help="file of the features (default: %(default)s)",
        )
        command.add_argument("--config", type=Path, help="file with own options")
    added["extract"].add_argument(
        "--features",
        type=_names,
        default=list(FEATURES),
        help=f"some of {','.join(FEATURES)} (default: all)",
    )
    added["rate"].add_argument("--taste", type=Path, help="the file that fit wrote")
    added["people"].add_argument(
        "--known",
        type=Path,
        required=True,
        help="table of the named faces: id, x, y, width, height, person",
    )
    for name in ("rate", "people", "fit"):
        added[name].add_argument(
            "--out", type=Path, required=True, help="file to write"
        )
    return parser


# %% Public functions
def cli(argv: list[str] | None = None) -> int:
    """Run one command and return the exit code."""
    try:
        args = _parser().parse_args(argv)
        args.run(read_photos(args.photos), args, read_config(args.config))
    except (OSError, ValueError, yaml.YAMLError) as err:
        print(f"photosieve: {err}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    """Run the command line and exit with its code."""
    sys.exit(cli())
