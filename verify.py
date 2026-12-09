"""Verify release integrity and optionally the complete new experimental dataset."""
import argparse
import csv
import tempfile
from pathlib import Path

from run import ROOT, file_hash, read_json, load_stage, select, write_csv
from provenance import result_protocol, verify_refactor


def verify_manifest(directory):
    lines = (directory / "MANIFEST.sha256").read_text().splitlines()
    seen = set()
    for line in lines:
        digest, relative = line.split("  ", 1)
        if relative in seen:
            raise ValueError(f"Duplicate manifest entry: {relative}")
        seen.add(relative)
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or file_hash(path) != digest:
            raise ValueError(f"Invalid manifest entry: {relative}")
    print(f"Verified {len(lines)} hashes: {directory}")


def verify_results(directory):
    verify_manifest(directory)
    protocol = result_protocol(directory)
    development = load_stage(directory, "develop", protocol, {})
    selected = select(development, protocol, "develop", {})
    if selected != read_json(directory / "selected.json"):
        raise ValueError("Selection mismatch")
    adaptation = load_stage(directory, "adapt", protocol, selected)
    adapted = select(adaptation, protocol, "adapt", selected)
    if adapted != read_json(directory / "adapted.json"):
        raise ValueError("Adaptation selection mismatch")
    stages = {"develop": development, "adapt": adaptation}
    for stage in ("evaluate", "sensitivity", "amortize", "timing"):
        stages[stage] = load_stage(directory, stage, protocol, adapted)
    with tempfile.TemporaryDirectory() as temporary:
        for stage, rows in stages.items():
            rebuilt = Path(temporary) / f"{stage}.csv"
            write_csv(rebuilt, rows)
            # CSV newline conventions may differ across platforms.
            with rebuilt.open(newline="", encoding="utf-8") as a, (
                directory / f"{stage}.csv"
            ).open(newline="", encoding="utf-8") as b:
                if list(csv.reader(a)) != list(csv.reader(b)):
                    raise ValueError(f"Reconstructed CSV differs: {stage}")
            print(f"{stage}: {len(rows)} validated rows")
    print("Complete dataset and configuration selection verified.")
    if protocol["smoke"]:
        print("Engineering smoke test only; not scientific evidence.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    verify_manifest(ROOT)
    verify_refactor()
    if args.results:
        verify_results(args.results.resolve())
