#!/usr/bin/env python3
"""Recompute reported HAR validation summaries from the study's archived exports.

Usage: python har_reproduce_results.py Subject_disjoint_federated_HAR__4_.zip --out report
An extracted copy of the original archive is also accepted. Python 3.10+ only.
This script verifies saved results. It does not train models or unseal test data.
"""
import argparse
from contextlib import nullcontext
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

METRICS = ("accuracy", "macro_f1", "balanced_accuracy")
SEEDS = (11, 22, 33, 44, 55)
MATCHED = (11, 22)
ORIGINAL = "data/reports/original/val"
CONTINUED = "data/reports/selected_continuation/val"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def source_reader(source):
    """Return a context manager and the member path prefix."""
    if source.is_dir():
        candidates = list(source.rglob("data/reports/original/val/seed_metrics.csv"))
        require(len(candidates) == 1, "Expected one original data/reports tree.")
        return nullcontext(candidates[0].parents[4]), ""
    archive = ZipFile(source)
    suffix = f"{ORIGINAL}/seed_metrics.csv"
    names = [n for n in archive.namelist() if n.endswith(suffix)]
    if len(names) != 1:
        archive.close()
        raise ValueError("The ZIP must contain the original saved validation exports.")
    return archive, names[0][:-len(suffix)]


def conf_metrics(matrix):
    support = [sum(row) for row in matrix]
    predicted = list(map(sum, zip(*matrix)))
    diagonal = [row[i] for i, row in enumerate(matrix)]
    require(sum(support) > 0, "An empty matrix cannot be scored.")
    recall = [tp / n for tp, n in zip(diagonal, support) if n]
    f1 = [2 * tp / (a + b) if a + b else 0
          for tp, a, b in zip(diagonal, support, predicted)]
    return {"accuracy": sum(diagonal) / sum(support), "macro_f1": mean(f1),
            "balanced_accuracy": mean(recall)}


def audit(reader, prefix):
    def read(name):
        if isinstance(reader, Path):
            return (reader / name).read_bytes().decode("utf-8-sig")
        return reader.read(prefix + name).decode("utf-8-sig")

    def rows(name):
        return list(csv.DictReader(io.StringIO(read(name))))

    original = rows(f"{ORIGINAL}/seed_metrics.csv")
    continued = rows(f"{CONTINUED}/seed_metrics.csv")
    require(len(original) == 160 and len(continued) == 20, "Unexpected experiment totals.")
    for dataset in ("UCI_HAR", "WISDM"):
        manifest = json.loads(read(f"data/data/{dataset}/manifest.json"))
        groups = [set(manifest["subjects"][group]) for group in ("train", "val", "test")]
        require(sum(map(len, groups)) == len(set.union(*groups)), f"{dataset}: subject overlap")
        expected = {"UCI_HAR": ((18, 3, 9), (6192, 1160, 2947)),
                    "WISDM": ((22, 7, 7), (5378, 1822, 1188))}[dataset]
        counts = tuple(manifest["counts"][s] for s in ("train", "val", "test"))
        require((tuple(map(len, groups)), counts) == expected, f"{dataset}: unexpected cohort counts")

    def matrix(stage, row):
        name = f"{stage}/WISDM/InceptionTime/{row['method']}/{row['seed']}/confusion_counts.csv"
        raw = list(csv.reader(io.StringIO(read(name))))
        counts = [[int(float(item)) for item in line[1:]] for line in raw[1:]]
        require(len(counts) == 6 and all(len(line) == 6 for line in counts), name)
        require(sum(map(sum, counts)) == 1822, f"{name}: incorrect support")
        return counts

    archived = {}
    for stage, data in ((ORIGINAL, original), (CONTINUED, continued)):
        condition = 50 if stage == ORIGINAL else 100
        for row in data:
            if row["dataset"] != "WISDM" or row["architecture"] != "InceptionTime":
                continue
            counts = matrix(stage, row)
            for metric, value in conf_metrics(counts).items():
                require(math.isclose(value, float(row[metric]), abs_tol=1e-12),
                        f"{condition}/{row['method']}/{row['seed']}: {metric} mismatch")
            archived[condition, row["method"], int(row["seed"])] = counts

    summary = {}
    for condition in (50, 100):
        entries = [archived[condition, "FedAdam", seed] for seed in SEEDS]
        summary[condition] = {metric: mean(conf_metrics(c)[metric] for c in entries)
                              for metric in METRICS}
        summary[condition]["errors"] = sum(1822 - sum(c[i][i] for i in range(6)) for c in entries)
        summary[condition]["downstairs_to_walking"] = mean(c[3][0] / sum(c[3]) for c in entries)
    old, new = summary[50]["errors"], summary[100]["errors"]
    require((old, new) == (1303, 522), "Unexpected headline confusion totals.")

    matched = rows("data/literature_comparison/matched_seeds.csv")
    group = {}
    for row in matched:
        key = row["dataset"], int(row["budget"]), row["method"]
        group.setdefault(key, {})[int(row["seed"])] = row
    require(len(matched) == 42, "Unexpected number of matched runs.")
    table = []
    for (dataset, budget, method), values in sorted(group.items()):
        require(tuple(sorted(values)) == MATCHED, f"{dataset}/{budget}/{method}: seed mismatch")
        out = dict(dataset=dataset, budget=budget, method=method)
        for name in ("accuracy", "macro_f1", "bal_accuracy", "upstairs_f1",
                     "downstairs_f1", "downstairs_to_walking"):
            sample = [float(values[s][name]) for s in MATCHED if values[s][name]]
            if sample:
                require(len(sample) == 2, f"{dataset}/{budget}/{method}: incomplete {name}")
                out[f"{name}_mean_pct"] = 100 * mean(sample)
                out[f"{name}_sample_sd_pct"] = 100 * stdev(sample)
        table.append(out)
    return {"fed_adam_wisdm": summary, "relative_error_reduction_pct": 100 * (old-new)/old}, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("har_validation_audit"))
    args = parser.parse_args()
    context, prefix = source_reader(args.study_archive)
    with context as source:
        summary, table = audit(source, prefix)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "headlines.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (args.out / "matched_validation_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"Validation audit complete. Reports written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
