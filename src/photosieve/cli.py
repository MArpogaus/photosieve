# %% Description
"""Command line: extract features of photos, rate the photos, learn from likes."""

# %% Imports
import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

from photosieve.features import FEATURES
from photosieve.grades import GRADES
from photosieve.learn import compare, fit
from photosieve.main import extract, rate, read_config, save
from photosieve.photos import read_photos
from photosieve.store import open_store


# %% Private helpers
def _names(value: str) -> list[str]:
    names = value.split(",")
    if unknown := set(names) - set(FEATURES):
        raise argparse.ArgumentTypeError(f"unknown features: {', '.join(unknown)}")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="photosieve", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    texts = {
        "extract": "compute the missing features",
        "rate": "write the groups and the grades of each photo",
        "fit": "learn the taste from the liked photos",
        "compare": "count how often each grade finds the liked photo of a scene",
    }
    added = {name: commands.add_parser(name, help=text) for name, text in texts.items()}
    for command in added.values():
        command.add_argument("photos", type=Path, help="a folder, or a table with path")
        command.add_argument("--store", type=Path, default=Path("photosieve.sqlite"))
        command.add_argument(
            "--config", type=Path, help="replaces entries of the config"
        )
    added["extract"].add_argument("--features", type=_names, default=list(FEATURES))
    for name in ("rate", "compare"):
        added[name].add_argument("--taste", type=Path, help="a model of fit")
    for name in ("rate", "fit"):
        added[name].add_argument("--out", type=Path, required=True)
    return parser


def _run(args: argparse.Namespace) -> None:
    config, photos = read_config(args.config), read_photos(args.photos)
    with closing(open_store(args.store)) as con:
        if args.command == "extract":
            failed = extract(photos, con, args.features, config)
            print(f"extract: done, {failed} values could not be computed")
            return
        path = getattr(args, "taste", None)
        table = rate(
            photos, con, config, json.loads(path.read_text()) if path else None
        )
    if args.command == "rate":
        save(table, args.out)
    elif args.command == "compare":
        names = [*GRADES, "taste", *config["weighted"]]
        print(compare(table, names).to_string(index=False))
    else:
        model, report = fit(table, **config["fit"])
        print(report.to_string(index=False))
        print("fit: the model wins" if model else "fit: quality stays, no model")
        args.out.unlink(missing_ok=True)
        if model:
            args.out.write_text(json.dumps(model))


# %% Public functions
def main() -> None:
    """Run the command line and exit with its code."""
    sys.exit(cli())


def cli(argv: list[str] | None = None) -> int:
    """Run one command and return the exit code."""
    try:
        _run(_parser().parse_args(argv))
    except (OSError, ValueError, TypeError) as err:
        print(f"photosieve: {err}", file=sys.stderr)
        return 1
    return 0
