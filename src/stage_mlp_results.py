"""Assemble an isolated inventory of classical and neural result artifacts."""

import argparse
import csv
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory


def archive_files(directory):
    """Resolve Windows-style paths in archives extracted on macOS."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    files = {}
    for file in directory.rglob("*"):
        if not file.is_file() or file.name == ".DS_Store":
            continue
        relative = PurePosixPath(file.relative_to(directory).as_posix().replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or relative in files:
            raise ValueError(f"Invalid or duplicate archive path: {relative}")
        files[relative] = file
    return files


def append_inventory(path, rows, fields, ids, expected_id=None):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields.update(dict.fromkeys(reader.fieldnames or ()))
        incoming = list(reader)
    if expected_id is not None and (len(incoming) != 1 or incoming[0]["experiment_id"] != expected_id):
        raise ValueError(f"Invalid per-run inventory: {path}")
    for row in incoming:
        exp_id = row["experiment_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", exp_id) or exp_id in ids:
            raise ValueError(f"Duplicate or invalid experiment ID in {path}")
        ids.add(exp_id)
        rows.append(row)


def add_neural(directory, filename, assembled, rows, fields, ids):
    files = archive_files(directory)
    inventories = sorted(key for key in files if key.name == filename)
    if not inventories:
        raise ValueError(f"No {filename} files found in {directory}")
    for inventory in inventories:
        exp_id = inventory.parent.name
        append_inventory(files[inventory], rows, fields, ids, expected_id=exp_id)
        split_id = rows[-1]["split_id"]
        if not split_id.isalnum():
            raise ValueError(f"Invalid split ID for {exp_id}")
        base = PurePosixPath("splits") / f"{split_id}.csv"
        if not (assembled / base).is_file():
            raise ValueError(f"Unknown base split for {exp_id}")
        saved = files.get(inventory.parent / base)
        if saved is None and filename == "metrics_mlp.csv":
            raise ValueError(f"Missing staged base split for {exp_id}")
        if saved and (assembled / base).read_bytes() != saved.read_bytes():
            raise ValueError(f"Base split contents differ for {exp_id}")
        for relative in (PurePosixPath("splits") / f"{exp_id}_membership.csv",
                PurePosixPath("predictions") / f"{exp_id}.csv",
                PurePosixPath("predictions") / f"{exp_id}.json"):
            if (assembled / relative).exists():
                raise ValueError(f"Conflicting artifact: {relative}")
            shutil.copyfile(files[inventory.parent / relative], assembled / relative)
        history = files.get(inventory.parent / "training_history.csv")
        if history:
            directory = assembled / "training_history"
            directory.mkdir(exist_ok=True)
            shutil.copyfile(history, directory / f"{exp_id}.csv")


def stage(original, runs, output, transformer_runs=None):
    sources = [path for path in (original, runs, transformer_runs) if path is not None]
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve()) for path in sources):
        raise ValueError("Choose a new output directory outside the input directories")
    if runs is None and transformer_runs is None:
        raise ValueError("Supply --runs, --transformer-runs, or both")

    original_files = archive_files(original)
    candidates = [key for key in original_files if key in
                (PurePosixPath("metrics.csv"), PurePosixPath("results/metrics.csv"))]
    if len(candidates) != 1:
        raise ValueError("Expected one classical metrics.csv inventory")
    inventory, = candidates
    rows, fields, ids = [], {}, set()
    append_inventory(original_files[inventory], rows, fields, ids)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="results-integration-", dir=output.parent) as temp:
        assembled = Path(temp) / "results"
        for name in ("predictions", "splits"):
            (assembled / name).mkdir(parents=True)
        for key, path in original_files.items():
            if not key.is_relative_to(inventory.parent):
                continue
            relative = key.relative_to(inventory.parent)
            if len(relative.parts) == 2 and relative.parts[0] in {"predictions", "splits"}:
                shutil.copyfile(path, assembled / relative)
        if transformer_runs is not None:
            add_neural(transformer_runs, "metrics_transformer.csv", assembled, rows, fields, ids)
        if runs is not None:
            add_neural(runs, "metrics_mlp.csv", assembled, rows, fields, ids)

        with (assembled / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        assembled.rename(output)
    print(f"Staged {len(rows)} unique experiments in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--runs", type=Path, help="MLP run directory")
    parser.add_argument("--transformer-runs", type=Path, help="Transformer run directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        stage(args.original, args.runs, args.output, args.transformer_runs)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Staging failed: {error}\n")


if __name__ == "__main__":
    main()
