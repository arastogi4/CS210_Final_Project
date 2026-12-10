"""Assemble an isolated result inventory from original and MLP writer artifacts."""

import argparse
import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def append_inventory(path, rows, fields, ids, single=False):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields.update(dict.fromkeys(reader.fieldnames))
        incoming = list(reader)
    if single and (len(incoming) != 1 or incoming[0]["experiment_id"] != path.parent.name):
        raise ValueError(f"Invalid per-run inventory: {path}")
    for row in incoming:
        exp_id = row["experiment_id"]
        if not exp_id or exp_id in ids:
            raise ValueError(f"Duplicate or missing experiment ID in {path}")
        ids.add(exp_id)
        rows.append(row)


def stage(original, runs, output):
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve()) for path in (runs, original)):
        raise ValueError("Choose a new output directory outside both inputs")
    inventories = sorted(runs.glob("*/metrics_mlp.csv"))
    if not inventories:
        raise ValueError("No staged MLP metrics found")
    rows, fields, ids = [], {}, set()
    append_inventory(original / "metrics.csv", rows, fields, ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mlp-integration-", dir=output.parent) as temp:
        assembled = Path(temp) / "results"
        assembled.mkdir()
        for name in ("splits", "predictions"):
            shutil.copytree(original / name, assembled / name)
        for inventory in inventories:
            append_inventory(inventory, rows, fields, ids, single=True)
            exp_id = inventory.parent.name
            split_id = rows[-1]["split_id"]
            if not split_id or not split_id.isalnum():
                raise ValueError(f"Invalid split ID for {exp_id}")
            base = Path("splits") / f"{split_id}.csv"
            if (assembled / base).read_bytes() != (inventory.parent / base).read_bytes():
                raise ValueError(f"Base split contents differ for {exp_id}")
            for relative in (Path("splits") / f"{exp_id}_membership.csv",
                             Path("predictions") / f"{exp_id}.csv",
                             Path("predictions") / f"{exp_id}.json"):
                if (assembled / relative).exists():
                    raise ValueError(f"Conflicting artifact: {relative}")
                shutil.copyfile(inventory.parent / relative, assembled / relative)
        with (assembled / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        assembled.rename(output)
    print(f"Staged {len(rows)} unique experiments in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        stage(args.original, args.runs, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Staging failed: {error}\n")


if __name__ == "__main__":
    main()
