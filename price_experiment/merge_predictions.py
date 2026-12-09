"""Combine submission files using a specified source for each vertical."""
import argparse
import csv
from pathlib import Path

from solve import VERTICALS, load_data, write_answer


def answers(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames != ["chat_id", "target_price"]:
            raise ValueError(f"Unexpected CSV columns in {path}")
        result = {}
        for row in rows:
            identifier, price = row["chat_id"], row["target_price"]
            if None in row or not price or identifier in result or identifier not in expected:
                raise ValueError(f"Invalid prediction in {path} at line {rows.line_num}")
            result[identifier] = price
    if result.keys() != expected:
        raise ValueError(f"Missing predictions in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[], metavar="VERTICAL=CSV")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    by_vertical = dict.fromkeys(VERTICALS, args.base)
    for spec in args.override:
        vertical, delimiter, filename = spec.partition("=")
        if not delimiter or vertical not in by_vertical or not filename:
            parser.error(f"Invalid prediction source {spec!r}")
        by_vertical[vertical] = Path(filename)
    _, _, test = load_data(args.archive, None)
    expected = {row["chat_id"] for row in test}
    sources = {path: answers(path, expected) for path in set(by_vertical.values())}
    write_answer(args.output, test, [sources[by_vertical[row["vertical"]]][row["chat_id"]] for row in test])


if __name__ == "__main__":
    main()
