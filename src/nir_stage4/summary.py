"""Publish the paired validation/test analysis from completed weekly forecasts."""

import csv
import gzip
import io
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from nir_stage2.tree import atomic_write_json, read_json, sha256_file

from .held_out import (
    REGIONS,
    ROOT,
    SERIES,
    choices,
    datasets,
    manifest,
    program_dir,
    require,
)

OUTPUT = ROOT / "docs/results/data/held-out"


def write_rows(stream, rows):
    # Hash the same bytes that Git stores on every platform.
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def mean_if_complete(values):
    values = list(values)
    return mean(values) if values and None not in values else None


def collect(directory, data):
    """Check all saved weekly forecasts against the frozen regional calendars."""
    regional = datasets()
    folds = {r: ds.folds("test") for r, ds in regional.items()}
    models, weeks, references = {}, [], {}
    for item in data["queue"]:
        region, digest = item["region"], item["program_sha256"]
        path = program_dir(directory, item)
        report = read_json(path / "report.json")
        require(
            report["split"] == "test"
            and report["location"] == REGIONS[region]
            and report["program_sha256"] == digest
            and len(report["folds"]) == 35,
            f"Invalid report: {path}",
        )
        errors = []
        for f, record in zip(folds[region], report["folds"], strict=True):
            date = f.target_end_date.isoformat()
            require(
                record == read_json(path / "weeks" / f"{date}.json"),
                f"Checkpoint mismatch: {path}/{date}",
            )
            for key in ("target_end_date", "reference_date", "issue_date", "as_of"):
                require(
                    record[key] == getattr(f, key).isoformat(),
                    f"Calendar mismatch: {path}/{date}",
                )
            prediction = record["prediction"]
            if record["status"] == "PASS":
                require(
                    math.isfinite(prediction)
                    and prediction >= 0
                    and record["absolute_error"] == abs(prediction - f.truth),
                    f"Invalid prediction: {path}/{date}",
                )
                errors.append(record["absolute_error"])
            else:
                require(
                    record["status"] == "ERROR"
                    and prediction is None
                    and record["absolute_error"] is None
                    and record.get("error_type"),
                    f"Invalid failure record: {path}/{date}",
                )
            weeks.append(
                dict(
                    region=region,
                    program_sha256=digest,
                    target_end_date=date,
                    issue_date=record["issue_date"],
                    reference_date=record["reference_date"],
                    as_of=record["as_of"],
                    status=record["status"],
                    prediction=prediction,
                    absolute_error=record["absolute_error"],
                    error_type=record.get("error_type"),
                    execution_seconds=record["execution_seconds"],
                )
            )
        mae = math.fsum(errors) / 35 if len(errors) == 35 else None
        require(
            report["mae"] == mae
            and report["successful_weeks"] == len(errors)
            and report["status"] == ("PASS" if mae is not None else "ERROR"),
            f"Wrong score: {path}",
        )
        models[region, digest] = dict(
            **item,
            successful_weeks=len(errors),
            status=report["status"],
            test_mae=mae,
            execution_seconds=math.fsum(
                w["execution_seconds"] for w in report["folds"]
            ),
        )
        if item["persistence"]:
            require(mae is not None, f"Missing persistence: {region}")
            references[region] = dict(persistence=mae)
    require(len(models) == 200 and len(weeks) == 7000, "Incomplete program results")
    ref_rows = []
    for region, history in folds.items():
        ridge = read_json(directory / "ridge" / f"{region}.json")
        errors = []
        for f, pred in zip(history, ridge, strict=True):
            require(math.isfinite(pred) and pred >= 0, f"Invalid Ridge: {region}")
            errors.append(abs(pred - f.truth))
            ref_rows.append(
                dict(
                    region=region,
                    target_end_date=f.target_end_date.isoformat(),
                    issue_date=f.issue_date.isoformat(),
                    as_of=f.as_of.isoformat(),
                    truth=f.truth,
                    persistence=f.history[-1][1],
                    manual_ridge=pred,
                    lag_days=(f.target_end_date - f.history[-1][0]).days,
                )
            )
        references[region]["ridge"] = math.fsum(errors) / 35
    require(len(ref_rows) == 105, "Incomplete references")
    return models, weeks, references, ref_rows


def score_group(rows, reference, validation):
    """Keep repeated choices. A failed program has no individual test MAE."""
    successful = [(v, t) for v, t in rows if t is not None]
    persistence = reference["persistence"]
    ridge = reference["ridge"]
    test = mean(t for _, t in successful) if successful else None
    paired_validation = mean(v for v, _ in successful) if successful else None
    fallback = mean(t if t is not None else persistence for _, t in rows)
    return dict(
        choices=len(rows),
        successful=len(successful),
        success_rate=len(successful) / len(rows),
        validation_mae=mean(v for v, _ in rows),
        validation_paired_mae=paired_validation,
        test_mae=test,
        test_persistence=persistence,
        test_ridge=ridge,
        validation_improvement_pct=validation["improvement_pct"],
        validation_paired_improvement_pct=(
            100 * (1 - paired_validation / validation["baseline"])
            if successful
            else None
        ),
        test_improvement_pct=100 * (1 - test / persistence) if successful else None,
        beats_persistence=(
            mean(t < persistence for _, t in successful) if successful else None
        ),
        beats_ridge=mean(t < ridge for _, t in successful) if successful else None,
        fallback_mae=fallback,
        fallback_improvement_pct=100 * (1 - fallback / persistence),
    )


def per_tree(models, references):
    with (SERIES / "tree_summary.csv").open(newline="") as stream:
        base = {
            (r["tree_id"], r["policy"], int(r["budget"])): r
            for r in csv.DictReader(stream)
        }
    groups = defaultdict(list)
    counts = Counter()
    for r in choices():
        key = (r["region"], r["program_sha256"])
        counts[key] += 1
        groups[r["tree_id"], r["policy"], int(r["budget"])].append(
            (float(r["validation_mae"]), models[key]["test_mae"])
        )
    require(
        len(groups) == 189
        and sum(counts.values()) == 108081
        and groups.keys() == base.keys(),
        "Incomplete choices",
    )
    for key, model in models.items():
        model["choice_count"] = counts[key]
    result = []
    for key, group in groups.items():
        row = base[key]
        region = row["region"]
        metrics = score_group(
            group,
            references[region],
            {k: float(row[k]) for k in ("baseline", "improvement_pct")},
        )
        require(
            metrics["validation_mae"] == float(row["best_mae"])
            and len(group) == int(row["runs"]),
            f"Validation mismatch: {key}",
        )
        result.append(
            dict(
                region=region,
                tree_id=key[0],
                policy=key[1],
                budget=key[2],
                **metrics,
                planning_requests=float(row["planning_requests"]),
                generation_requests=float(row["generation_requests"]),
                known_tokens=float(row["total_known_input_tokens"])
                + float(row["total_known_output_tokens"]),
                token_coverage=float(row["total_input_tokens_coverage"])
                / float(row["total_requests"]),
            )
        )
    return result


def aggregate(rows, *, regional):
    groups = defaultdict(list)
    for r in rows:
        key = (
            (r["region"], r["policy"], r["budget"])
            if regional
            else (r["policy"], r["budget"])
        )
        groups[key].append(r)
    result = []
    for key, items in sorted(groups.items()):
        require(len(items) == 3, f"Missing comparison group: {key}")
        metrics = (
            "success_rate",
            "validation_improvement_pct",
            "validation_paired_improvement_pct",
            "test_improvement_pct",
            "beats_persistence",
            "beats_ridge",
            "fallback_improvement_pct",
            "planning_requests",
            "generation_requests",
            "known_tokens",
            "token_coverage",
        )
        if regional:
            metrics += (
                "validation_mae",
                "validation_paired_mae",
                "test_mae",
                "test_persistence",
                "test_ridge",
                "fallback_mae",
            )
        entry = dict(policy=key[-2], budget=key[-1], trees=3 if regional else 9)
        if regional:
            entry["region"] = key[0]
        for metric in metrics:
            entry[metric] = mean_if_complete(r[metric] for r in items)
        if regional:
            for field in ("test_mae", "test_improvement_pct"):
                values = [r[field] for r in items]
                entry[field + "_min"] = min(values) if None not in values else None
                entry[field + "_max"] = max(values) if None not in values else None
        result.append(entry)
    require(len(result) == (63 if regional else 21), "Incomplete aggregation")
    return result


def pairs(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["region"], row["tree_id"], row["budget"]][row["policy"]] = row
    result = []
    for (region, tid, budget), policies in sorted(groups.items()):
        for left, right in combinations(sorted(policies), 2):
            a, b = policies[left], policies[right]
            entry = dict(
                region=region, tree_id=tid, budget=budget, left=left, right=right
            )
            for phase in ("validation", "test", "fallback"):
                field = phase + "_mae"
                diff = (
                    a[field] - b[field]
                    if a[field] is not None and b[field] is not None
                    else None
                )
                entry[phase + "_mae_diff"] = diff
                entry[phase + "_winner"] = (
                    None
                    if diff is None
                    else "tie" if abs(diff) <= 1e-9 else left if diff < 0 else right
                )
            result.append(entry)
    require(len(result) == 567, "Incomplete pairs")
    return result


def publish(directory, output=OUTPUT):
    data = read_json(directory / "manifest.json")
    require(
        data == manifest()
        and read_json(directory / "complete.json") == dict(programs=200, weeks=7000),
        "Run incomplete or inputs changed",
    )
    models, weeks, refs, ref_rows = collect(directory, data)
    trees = per_tree(models, refs)
    regional = aggregate(trees, regional=True)
    overall = aggregate(regional, regional=False)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("programs", list(models.values())),
        ("references", ref_rows),
        ("tree_summary", trees),
        ("regional", regional),
        ("overall", overall),
        ("paired", pairs(trees)),
    ):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            write_rows(stream, rows)
    with (
        (output / "weeks.csv.gz").open("wb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        write_rows(stream, weeks)
    return data, trees, regional, overall, weeks, ref_rows


def summarize(directory):
    from .plots import export_plots

    data, trees, regional, overall, weeks, refs = publish(directory)
    export_plots(OUTPUT, regional, overall, weeks, refs)
    data["run_id"] = directory.name
    data["report_inputs"] = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (
            Path(__file__),
            Path(__file__).with_name("plots.py"),
            SERIES / "tree_summary.csv",
            SERIES / "selected_nodes.csv",
            SERIES / "structure.csv",
        )
    }
    data["outputs"] = {
        str(path.relative_to(OUTPUT)): sha256_file(path)
        for path in sorted(OUTPUT.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    atomic_write_json(OUTPUT / "manifest.json", data)
    print(
        f"Published {len(trees)} groups, {len(weeks)} weekly evaluations and {len(refs)} references at {OUTPUT}"
    )
