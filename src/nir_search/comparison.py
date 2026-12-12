"""Run independent trajectories and preserve the complete experiment provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from random import Random

from .config import ROOT, ComparisonConfig
from .metrics import budget_metrics, summarize
from .policies import DETERMINISTIC_POLICIES, make_policy
from .reporting import write_csv, write_json, write_report
from .simulator import simulate
from .tree_source import check_compatible, load_tree


def trajectory_seed(tree_id: str, policy: str, seed: int | None) -> int:
    key = json.dumps([tree_id, policy, seed], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")


def code_provenance() -> dict:
    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=ROOT, text=True, capture_output=True
        )
        return result.stdout.strip() if result.returncode == 0 else None

    source_files = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(
            path
            for package in (Path(__file__).parent, ROOT / "src/nir_stage2")
            for path in package.rglob("*.py")
        )
    }
    return {
        "git_revision": git("rev-parse", "HEAD"),
        "dirty_worktree": bool(git("status", "--porcelain")),
        "python_version": platform.python_version(),
        "source_files": source_files,
        "era_revision": git("-C", "third_party/era", "rev-parse", "HEAD"),
    }


def run_comparison(
    config: ComparisonConfig,
    *,
    experiment_id: str,
    artifact_root: Path = ROOT / "artifacts/search",
    progress=print,
) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", experiment_id):
        raise ValueError("unsafe experiment ID")
    destination = artifact_root / experiment_id
    if destination.exists():
        raise FileExistsError(f"experiment already exists: {destination}")
    trees = tuple(load_tree(path) for path in config.trees)
    check_compatible(trees)
    provenance = code_provenance()
    manifest = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "RUNNING",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config.resolved(),
        "code": provenance,
        "trees": [
            {
                "tree_id": tree.tree_id,
                "manifest_sha256": tree.manifest_sha256,
                "provenance": tree.provenance,
            }
            for tree in trees
        ],
        "protocol": {
            "seed_derivation": "sha256-json-array-tree-policy-seed-v1",
            "ties": "discovery_order; FUTS stable ordinal ranks",
            "root_visits": 0,
            "root_budget_cost": 0,
            "failed_parent_quality": "below_all_successes",
            "child_order": "stored",
            "diagnostics": "unmasked_probability_mass",
            "deterministic_policies": sorted(DETERMINISTIC_POLICIES),
            "budget_conditioned_policies": ["bg_mcts"],
        },
    }
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "manifest.json", manifest)
    rows = []
    try:
        with (destination / "trajectories.jsonl").open("w", encoding="utf-8") as file:
            for tree in trees:
                for name in config.policies:
                    seeds = (None,) if name in DETERMINISTIC_POLICIES else config.seeds
                    for seed in seeds:
                        derived = trajectory_seed(tree.tree_id, name, seed)
                        budgets = (
                            config.budgets
                            if name == "bg_mcts"
                            else (max(config.budgets),)
                        )
                        for run_budget in budgets:
                            result = simulate(
                                tree,
                                make_policy(
                                    name,
                                    epsilon=config.epsilon,
                                    c_puct=config.c_puct,
                                    adaptive=config.adaptive,
                                ),
                                budget=run_budget,
                                rng=Random(derived),
                            )
                            identity = {
                                "tree_id": tree.tree_id,
                                "policy": name,
                                "seed": seed,
                            }
                            if name == "bg_mcts":
                                identity["planned_budget"] = run_budget
                            file.write(
                                json.dumps(
                                    {**identity, "derived_seed": derived, **result},
                                    allow_nan=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            slices = (
                                (run_budget,) if name == "bg_mcts" else config.budgets
                            )
                            for budget in slices:
                                rows.append(
                                    {
                                        "tree_id": tree.tree_id,
                                        "policy": name,
                                        "seed": seed,
                                        **budget_metrics(
                                            result,
                                            budget,
                                            baseline_mae=tree.nodes[tree.root_id].mae,
                                            oracle_mae=tree.oracle_mae,
                                        ),
                                    }
                                )
                    file.flush()
                    progress(
                        f"{tree.tree_id}: {name} completed ({len(seeds)} trajectories)"
                    )
        summary = summarize(rows)
        write_csv(destination / "runs.csv", rows)
        write_csv(destination / "summary.csv", summary)
        write_report(destination / "report.md", experiment_id, summary)
        manifest["status"] = "COMPLETE"
        manifest["trajectory_count"] = sum(
            (1 if name in DETERMINISTIC_POLICIES else len(config.seeds))
            * (len(config.budgets) if name == "bg_mcts" else 1)
            for tree in trees
            for name in config.policies
        )
        manifest["outputs"] = {
            name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
            for name in ("trajectories.jsonl", "runs.csv", "summary.csv", "report.md")
        }
    except Exception as exc:
        manifest["status"] = "FAILED"
        manifest["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(destination / "manifest.json", manifest)
    return destination
