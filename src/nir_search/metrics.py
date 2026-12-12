"""Metrics computed outside the policy observation boundary."""

from __future__ import annotations

import statistics
from collections import defaultdict


def budget_metrics(
    trajectory: dict, budget: int, *, baseline_mae: float, oracle_mae: float
) -> dict:
    events = trajectory["events"][: budget + 1]
    actions = events[1:]
    final = events[-1]
    errors = sum(event["revealed_node"]["status"] != "PASS" for event in actions)
    improvements = [
        event["step"] for event in actions if event["best_mae"] < baseline_mae
    ]
    pressure = {}
    for kind in ("depth", "width"):
        unavailable = any(event["boundary_pressure"] is None for event in actions)
        values = [
            (event["boundary_pressure"] or {}).get(kind, 0.0) for event in actions
        ]
        pressure[f"{kind}_pressure_sum"] = None if unavailable else sum(values)
        pressure[f"{kind}_pressure_mean"] = (
            None if unavailable else (statistics.mean(values) if values else 0.0)
        )
        pressure[f"{kind}_first_step"] = next(
            (event["step"] for event, value in zip(actions, values) if value > 0), None
        )
    return {
        "budget": budget,
        "actual_budget": len(actions),
        "best_node_id": final["best_node_id"],
        "best_mae": final["best_mae"],
        "baseline_relative_improvement": (
            (baseline_mae - final["best_mae"]) / baseline_mae
            if baseline_mae > 0
            else None
        ),
        "oracle_gap": final["best_mae"] - oracle_mae,
        "beats_baseline": final["best_mae"] < baseline_mae,
        "found_optimum": final["best_mae"] == oracle_mae,
        "first_improvement_step": improvements[0] if improvements else None,
        "error_attempts": errors,
        "error_rate": errors / len(actions) if actions else 0.0,
        "max_depth_reached": max(event["revealed_node"]["depth"] for event in events),
        "best_depth": final["best_depth"],
        **pressure,
        **{
            f"{group}_{name}": value
            for group, usage in final.get("resources", {}).items()
            for name, value in usage.items()
        },
    }


SUMMARY_MEANS = (
    "best_mae",
    "oracle_gap",
    "beats_baseline",
    "found_optimum",
    "error_attempts",
    "error_rate",
    "max_depth_reached",
    "best_depth",
    "depth_pressure_mean",
    "width_pressure_mean",
) + tuple(
    f"{group}_{name}"
    for group in ("planning", "generation", "total")
    for name in (
        "requests",
        "known_input_tokens",
        "known_output_tokens",
        "known_reasoning_tokens",
        "known_request_seconds",
        "input_tokens_coverage",
        "output_tokens_coverage",
        "reasoning_tokens_coverage",
        "request_seconds_coverage",
    )
)


def mean_key(key: str) -> str:
    return key if key.endswith("_mean") else f"{key}_mean"


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate seeds within trees first, then give each tree equal weight."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["tree_id"], row["policy"], row["budget"])].append(row)
    per_tree = []
    for (tree_id, policy, budget), runs in sorted(groups.items()):
        per_tree.append(
            {
                "scope": "tree",
                "tree_id": tree_id,
                "policy": policy,
                "budget": budget,
                "tree_count": 1,
                "run_count": len(runs),
                **{
                    mean_key(key): (
                        statistics.mean(row[key] for row in runs)
                        if all(row[key] is not None for row in runs)
                        else None
                    )
                    for key in SUMMARY_MEANS
                },
                "best_mae_median": statistics.median(row["best_mae"] for row in runs),
                "best_mae_min": min(row["best_mae"] for row in runs),
                "best_mae_max": max(row["best_mae"] for row in runs),
            }
        )
    combined = defaultdict(list)
    for row in per_tree:
        combined[(row["policy"], row["budget"])].append(row)
    overall = []
    for (policy, budget), trees in sorted(combined.items()):
        overall.append(
            {
                "scope": "overall",
                "tree_id": "",
                "policy": policy,
                "budget": budget,
                "tree_count": len(trees),
                "run_count": sum(row["run_count"] for row in trees),
                **{
                    mean_key(key): (
                        statistics.mean(row[mean_key(key)] for row in trees)
                        if all(row[mean_key(key)] is not None for row in trees)
                        else None
                    )
                    for key in SUMMARY_MEANS
                },
                "best_mae_median": None,
                "best_mae_min": None,
                "best_mae_max": None,
            }
        )
    return per_tree + overall
