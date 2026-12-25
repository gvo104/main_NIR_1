"""Combine the two pilots and seven new trees into the Stage 3 report."""

import argparse
import csv
import gzip
import io
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from nir_search.config import ROOT, load_config
from nir_search.policies import DETERMINISTIC_POLICIES
from nir_search.reporting import write_csv, write_json
from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import DATA_PATH, load_verified_dataset
from nir_stage2.tree import read_json, sha256_file

from run_series import REGIONS, SEARCH, experiments

OUTPUT = ROOT / "docs/results/data/search-series"
PILOT_DATA = OUTPUT.parent / "search-pilots"
PILOTS = ("us", "california")
BUDGETS = (5, 10, 20)
LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "epsilon_greedy": "ε-greedy",
    "futs": "FUTS",
    "exts": "ExTS",
    "ab_mcts": "AB-MCTS-A",
    "bg_mcts": "BG-MCTS",
}
LOCATIONS = {"US": "us", "06": "california", "36": "new-york"}


def inputs():
    for region in PILOTS:
        config = load_config(f"config/search/adaptive-{region}.toml")
        yield f"adaptive-{region}-v2", config, False
        yield f"adaptive-{region}-orders-v2", config, True
    yield from experiments()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def input_file(name, filename):
    if name.startswith("adaptive-"):
        return gzip.open(
            PILOT_DATA / name / (filename + ".gz"), "rt", encoding="utf-8", newline=""
        )
    return (SEARCH / name / filename).open(encoding="utf-8", newline="")


def verify_run(name, config, orders, *, original=False):
    compact = name.startswith("adaptive-") and not original
    directory = (PILOT_DATA if compact else SEARCH) / name
    manifest = read_json(directory / "manifest.json")
    require(manifest["status"] == "COMPLETE", f"{name}: incomplete")
    settings = manifest["settings"] if orders else manifest
    saved = settings["config"].copy()
    saved["trees"] = [Path(p).name for p in saved["trees"]]
    require(
        saved == {**config.resolved(), "trees": [p.name for p in config.trees]},
        f"{name}: configuration mismatch",
    )
    require(
        config.budgets == BUDGETS
        and config.seeds == tuple(range(1000))
        and set(config.policies) == set(LABELS),
        f"{name}: unexpected protocol",
    )
    if orders:
        require(
            settings["random_orders"] == 200
            and settings["policy_seeds_used"] == list(range(100)),
            f"{name}: order settings",
        )
    expected = (81810 if orders else 4005) * len(config.trees)
    require(manifest["trajectory_count"] == expected, f"{name}: trajectory count")
    require(
        [t["tree_id"] for t in manifest["trees"]] == [p.name for p in config.trees],
        f"{name}: tree list",
    )
    for tree, path in zip(manifest["trees"], config.trees, strict=True):
        require(
            sha256_file(path / "manifest.json") == tree["manifest_sha256"],
            f"{path}: tree manifest mismatch",
        )
    required = (
        {"runs.csv", "order_summary.csv", "trajectories.jsonl.gz"}
        if orders
        else {"runs.csv", "trajectories.jsonl", "summary.csv"}
    )
    require(required <= manifest["outputs"].keys(), f"{name}: missing output checksums")
    files = manifest["compact_outputs"] if compact else manifest["outputs"]
    if compact:
        expected_files = {
            "runs.csv.gz",
            "order_summary.csv.gz" if orders else "trajectories.jsonl.gz",
        }
        require(files.keys() == expected_files, f"{name}: missing compact inputs")
    for filename, digest in files.items():
        with (directory / filename).open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        require(actual == digest, f"{directory/filename}: checksum mismatch")
    for filename, digest in manifest["code"]["source_files"].items():
        if filename in {
            "src/nir_search/order_sensitivity.py",
            "src/nir_stage2/plot_forecasts.py",
        }:
            # Only order reporting, resumption and forecast presentation changed.
            continue
        require(
            sha256_file(ROOT / filename) == digest,
            f"{name}: source mismatch: {filename}",
        )
    return manifest


def load_trees():
    trees = {}
    references = {}
    for _, config, orders in inputs():
        if orders:
            continue
        for path in config.trees:
            t = read_json(path / "tree.json")
            region = LOCATIONS[t["task"]["location"]]
            require(
                t["tree_id"] == path.name and path.name not in trees and t["frozen"],
                f"{path}: invalid tree",
            )
            for filename, digest in read_json(path / "manifest.json")["files"].items():
                require(
                    sha256_file(path / filename) == digest,
                    f"{path/filename}: checksum mismatch",
                )
            if region not in references:
                data = (
                    DATA_PATH
                    if region == "us"
                    else DATA_PATH.parent / t["task"]["location"] / DATA_PATH.name
                )
                folds = load_verified_dataset(data).folds("validation")
                ridge = mean(abs(forecast_manual_ridge(f) - f.truth) for f in folds)
                references[region] = (sha256_file(data), ridge)
            digest, ridge = references[region]
            require(digest == t["task"]["dataset_sha256"], f"{path}: dataset mismatch")
            nodes = {
                n["node_id"]: {
                    **n,
                    **read_json(path / "nodes" / n["node_id"] / "validation.json"),
                }
                for n in t["nodes"]
            }
            trees[path.name] = {
                "path": path,
                "region": region,
                "nodes": nodes,
                "root": t["root_id"],
                "ridge": ridge,
                "baseline": nodes[t["root_id"]]["mae"],
                "oracle": min(n["mae"] for n in nodes.values() if n["mae"] is not None),
                "provider": t["generator"]["provider"],
            }
    require(
        Counter(t["region"] for t in trees.values()) == {r: 3 for r in REGIONS},
        "Expected three trees per region",
    )
    return trees


def group_runs(name, config, trees):
    groups = defaultdict(list)
    ids = {p.name for p in config.trees}
    with input_file(name, "runs.csv") as file:
        for row in csv.DictReader(file):
            tid, policy, budget = row["tree_id"], row["policy"], int(row["budget"])
            require(
                tid in ids
                and policy in LABELS
                and budget in BUDGETS
                and int(row["actual_budget"]) == budget,
                f"{name}: unexpected run",
            )
            node = trees[tid]["nodes"][row["best_node_id"]]
            require(
                node["status"] == "PASS" and node["mae"] == float(row["best_mae"]),
                f"{name}: inconsistent choice",
            )
            groups[tid, policy, budget].append(row)
    for tid in sorted(ids):
        for policy in LABELS:
            for budget in BUDGETS:
                rows = groups[tid, policy, budget]
                seeds = (
                    [""]
                    if policy in DETERMINISTIC_POLICIES
                    else list(map(str, config.seeds))
                )
                require(
                    [r["seed"] for r in rows] == seeds,
                    f"{name}: missing or duplicate seeds for {tid} {policy} {budget}",
                )
                yield (tid, policy, budget), rows


def summary_row(tree, key, rows):
    tid, policy, budget = key
    errors = [float(r["best_mae"]) for r in rows]
    avg = mean(errors)
    result = dict(
        region=tree["region"],
        tree_id=tid,
        provider=tree["provider"],
        policy=policy,
        budget=budget,
        runs=len(rows),
        baseline=tree["baseline"],
        ridge=tree["ridge"],
        oracle=tree["oracle"],
        best_mae=avg,
        improvement_pct=100 * (1 - avg / tree["baseline"]),
        oracle_gap=avg - tree["oracle"],
        beats_baseline=mean(v < tree["baseline"] for v in errors),
        beats_ridge=mean(v < tree["ridge"] for v in errors),
        reaches_oracle=mean(v == tree["oracle"] for v in errors),
    )
    for key in (
        "error_attempts",
        "error_rate",
        "best_depth",
        "planning_requests",
        "generation_requests",
        "total_requests",
        "total_known_input_tokens",
        "total_known_output_tokens",
        "total_input_tokens_coverage",
        "total_output_tokens_coverage",
        "total_cost_rub",
    ):
        result[key] = (
            mean(float(r[key]) for r in rows) if all(r[key] for r in rows) else None
        )
    return result


def aggregate(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["region"], row["policy"], row["budget"]].append(row)
    regional = []
    for (region, policy, budget), items in sorted(by_key.items()):
        require(
            len({r["tree_id"] for r in items}) == len(items) == 3,
            "Invalid regional weights",
        )
        entry = dict(region=region, policy=policy, budget=budget, trees=3)
        for key in (
            "best_mae",
            "improvement_pct",
            "oracle_gap",
            "beats_baseline",
            "beats_ridge",
            "reaches_oracle",
            "error_rate",
            "planning_requests",
            "generation_requests",
            "total_known_input_tokens",
            "total_known_output_tokens",
            "total_input_tokens_coverage",
            "total_output_tokens_coverage",
        ):
            entry[key] = mean(r[key] for r in items)
        for key in ("best_mae", "improvement_pct"):
            entry[key + "_min"] = min(r[key] for r in items)
            entry[key + "_max"] = max(r[key] for r in items)
        regional.append(entry)
    overall = []
    for policy in LABELS:
        for budget in BUDGETS:
            items = [
                r for r in regional if r["policy"] == policy and r["budget"] == budget
            ]
            require(len(items) == 3, "Missing region")
            overall.append(
                dict(
                    policy=policy,
                    budget=budget,
                    trees=9,
                    improvement_pct=mean(r["improvement_pct"] for r in items),
                    beats_baseline=mean(r["beats_baseline"] for r in items),
                    beats_ridge=mean(r["beats_ridge"] for r in items),
                    reaches_oracle=mean(r["reaches_oracle"] for r in items),
                )
            )
    return regional, overall


def modal_node(counts):
    return min(counts, key=lambda node: (-counts[node], node))


def main_results(trees, output):
    rows, choices, selected = [], [], []
    for name, config, orders in inputs():
        if orders:
            continue
        for key, runs in group_runs(name, config, trees):
            tid, policy, budget = key
            t = trees[tid]
            rows.append(summary_row(t, key, runs))
            counts = Counter(r["best_node_id"] for r in runs)
            node = modal_node(counts)
            selected.append(
                dict(
                    region=t["region"],
                    tree_id=tid,
                    policy=policy,
                    budget=budget,
                    node_id=node,
                    selected_runs=counts[node],
                    total_runs=len(runs),
                    validation_mae=t["nodes"][node]["mae"],
                )
            )
            hashes = {
                node: sha256_file(t["path"] / "nodes" / node / "candidate.py")
                for node in counts
            }
            for run in runs:
                node = run["best_node_id"]
                choices.append(
                    dict(
                        region=t["region"],
                        tree_id=tid,
                        policy=policy,
                        seed=run["seed"],
                        budget=budget,
                        node_id=node,
                        validation_mae=run["best_mae"],
                        program_sha256=hashes[node],
                    )
                )
    # BG-MCTS contributes one slice for each of its three budget-specific runs.
    require(len(rows) == 189 and len(choices) == 108081, "Incomplete series")
    regional, overall = aggregate(rows)
    write_csv(output / "tree_summary.csv", rows)
    write_csv(output / "regional.csv", regional)
    write_csv(output / "overall.csv", overall)
    write_csv(output / "selected_nodes.csv", selected)
    with (
        (output / "choices.csv.gz").open("wb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=choices[0].keys())
        writer.writeheader()
        writer.writerows(choices)
    write_json(
        output / "choices_manifest.json",
        {
            "split": "validation",
            "rows": len(choices),
            "programs": len({(r["region"], r["program_sha256"]) for r in choices}),
            "file": "choices.csv.gz",
            "sha256": sha256_file(output / "choices.csv.gz"),
        },
    )
    return rows


def pairs(trees, rows, order_rows):
    results = []
    main = {(r["tree_id"], r["budget"], r["policy"]): r["best_mae"] for r in rows}
    for tid, t in trees.items():
        for budget in BUDGETS:
            for left, right in combinations(LABELS, 2):
                diff = main[tid, budget, left] - main[tid, budget, right]
                diffs = [
                    order_rows[tid, budget, left, i] - order_rows[tid, budget, right, i]
                    for i in range(200)
                ]
                wins = sum(d < -1e-9 for d in diffs)
                losses = sum(d > 1e-9 for d in diffs)
                results.append(
                    dict(
                        region=t["region"],
                        tree_id=tid,
                        budget=budget,
                        left=left,
                        right=right,
                        stored_mae_diff=diff,
                        shuffled_mean_diff=mean(diffs),
                        left_wins=wins,
                        ties=200 - wins - losses,
                        right_wins=losses,
                    )
                )
    return results


def order_results(trees, rows, output):
    shuffled = {}
    summaries = []
    for name, config, orders in inputs():
        if not orders:
            continue
        tid = config.trees[0].name
        expected = {
            (policy, str(seed), str(budget))
            for policy in LABELS
            for seed in ([""] if policy in DETERMINISTIC_POLICIES else range(100))
            for budget in BUDGETS
        }
        seen = defaultdict(set)
        with input_file(name, "runs.csv") as file:
            records = csv.reader(file)
            columns = next(records)
            require(
                columns[:8]
                == [
                    "tree_id",
                    "order_id",
                    "mode",
                    "order_seed",
                    "policy",
                    "seed",
                    "budget",
                    "actual_budget",
                ],
                f"{name}: invalid columns",
            )
            for record in records:
                tree_id, order, _, _, policy, seed, budget, actual = record[:8]
                key = (policy, seed, budget)
                if (
                    tree_id != tid
                    or key in seen[order]
                    or budget != actual
                    or len(record) != len(columns)
                ):
                    raise ValueError(
                        f"{name}: invalid or duplicated order slice {order} {key}"
                    )
                seen[order].add(key)
        require(
            len(seen) == 202 and all(keys == expected for keys in seen.values()),
            f"{name}: missing order slices",
        )
        groups = defaultdict(dict)
        with input_file(name, "order_summary.csv") as file:
            for r in csv.DictReader(file):
                if r["scope"] != "tree":
                    continue
                policy, budget, order = r["policy"], int(r["budget"]), r["order_id"]
                group = groups[policy, budget]
                require(
                    r["tree_id"] == tid
                    and order not in group
                    and int(r["run_count"])
                    == (1 if policy in DETERMINISTIC_POLICIES else 100),
                    f"{name}: invalid order record",
                )
                group[order] = float(r["best_mae_mean"])
        require(len(groups) == 21, f"{name}: missing policy or budget")
        for (policy, budget), values in groups.items():
            require(
                policy in LABELS and budget in BUDGETS and values.keys() == seen.keys(),
                f"{name}: missing orders",
            )
            for i in range(200):
                shuffled[tid, budget, policy, i] = values[f"shuffled-{i:04d}"]
            sample = [shuffled[tid, budget, policy, i] for i in range(200)]
            summaries.append(
                dict(
                    region=trees[tid]["region"],
                    tree_id=tid,
                    policy=policy,
                    budget=budget,
                    stored=values["stored"],
                    reverse=values["reverse"],
                    shuffled_mean=mean(sample),
                    shuffled_min=min(sample),
                    shuffled_max=max(sample),
                )
            )
    require(
        len(summaries) == len(rows) == 189 and len(shuffled) == 189 * 200,
        "Incomplete order series",
    )
    write_csv(output / "order_sensitivity.csv", summaries)
    write_csv(output / "paired.csv", pairs(trees, rows, shuffled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="Build main results while order simulations run",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    trees = load_trees()
    manifests = {}
    for name, config, orders in inputs():
        if orders and args.main_only:
            continue
        m = verify_run(name, config, orders)
        manifests[name] = {
            "trees": {t["tree_id"]: t["manifest_sha256"] for t in m["trees"]},
            "trajectories": m["trajectory_count"],
            "outputs": m["outputs"],
            "code_revision": m["code"]["git_revision"],
            "source_files": m["code"]["source_files"],
            "config": config.resolved()
            | {"trees": [str(p.relative_to(ROOT)) for p in config.trees]},
        }
    for orders in (False, True):
        if orders and args.main_only:
            continue
        found = [
            tid
            for name, _, is_order in inputs()
            if is_order == orders
            for tid in manifests[name]["trees"]
        ]
        require(
            len(found) == 9 and set(found) == set(trees), "Duplicate or missing trees"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = main_results(trees, args.output)
    if not args.main_only:
        order_results(trees, rows, args.output)
    write_json(args.output / "sources.json", manifests)
    print(f"Summarized {len(rows)} tree-policy-budget combinations")


if __name__ == "__main__":
    main()
