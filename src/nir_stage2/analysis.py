"""Quality and diversity diagnostics for a completed fixed tree."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from nir_stage1.prepare import ROOT

from .tree import atomic_write_json, read_json, validate_tree


def _root_child(
    node_by_id: dict[str, dict[str, Any]], node_id: str, root_id: str
) -> str:
    current = node_by_id[node_id]
    while current["parent_id"] != root_id:
        current = node_by_id[current["parent_id"]]
    return current["node_id"]


def analyze_tree(
    tree_dir: str | Path,
    *,
    repo_root: str | Path = ROOT,
    write: bool = True,
) -> dict[str, Any]:
    """Validate a tree and summarize its suitability for policy experiments."""

    directory = Path(tree_dir).resolve()
    tree = validate_tree(directory, repo_root=repo_root)
    nodes = tree["nodes"]
    root_id = tree["root_id"]
    node_by_id = {node["node_id"]: node for node in nodes}
    validations = {
        node["node_id"]: read_json(
            directory / "nodes" / node["node_id"] / "validation.json"
        )
        for node in nodes
    }
    candidates = [node for node in nodes if node["node_id"] != root_id]
    successful = [node for node in candidates if node["status"] == "PASS"]
    successful_maes = [
        float(validations[node["node_id"]]["mae"]) for node in successful
    ]
    vectors = {
        validations[node["node_id"]].get("prediction_vector_sha256")
        for node in successful
        if validations[node["node_id"]].get("prediction_vector_sha256")
    }
    unique_ratio = len(vectors) / len(successful) if successful else 0.0
    baseline_mae = float(validations[root_id]["mae"])
    best_node = min(
        successful,
        key=lambda node: float(validations[node["node_id"]]["mae"]),
        default=None,
    )

    improvements: list[float] = []
    for node in successful:
        parent_id = node["parent_id"]
        parent_validation = validations[parent_id]
        if parent_validation.get("mae") is not None:
            improvements.append(
                float(parent_validation["mae"])
                - float(validations[node["node_id"]]["mae"])
            )

    max_depth = tree["limits"]["max_depth"]
    root_children = node_by_id[root_id]["children"]
    successful_max_depth_by_subtree = {child_id: 0 for child_id in root_children}
    for node in successful:
        if node["depth"] == max_depth:
            child_id = _root_child(node_by_id, node["node_id"], root_id)
            successful_max_depth_by_subtree[child_id] += 1

    expected_candidates = tree["limits"]["maximum_nodes"] - 1
    minimum_successful = math.ceil(expected_candidates * 0.70)
    criteria = {
        "all_nodes_classified": len(nodes) == tree["limits"]["maximum_nodes"],
        "successful_candidates_at_least_70_percent": len(successful)
        >= minimum_successful,
        "unique_vectors_at_least_75_percent_of_successful": unique_ratio >= 0.75,
        "successful_max_depth_node_in_each_root_subtree": bool(root_children)
        and all(successful_max_depth_by_subtree.values()),
    }
    diagnostic_applicable = tree["limits"]["branch_factor"] == 2 and max_depth == 5
    diagnostic_status = (
        "PASS"
        if diagnostic_applicable and all(criteria.values())
        else "FAIL" if diagnostic_applicable else "NOT_APPLICABLE"
    )
    report = {
        "tree_id": tree["tree_id"],
        "schema_version": tree["schema_version"],
        "limits": tree["limits"],
        "nodes": len(nodes),
        "candidates": len(candidates),
        "successful_candidates": len(successful),
        "generation_errors": sum(
            node["status"] == "GENERATION_ERROR" for node in candidates
        ),
        "execution_errors": sum(
            node["status"] == "EXECUTION_ERROR" for node in candidates
        ),
        "unique_prediction_vectors": len(vectors),
        "unique_vector_ratio": unique_ratio,
        "baseline_mae": baseline_mae,
        "best_node_id": best_node["node_id"] if best_node else None,
        "best_node_depth": best_node["depth"] if best_node else None,
        "best_mae": (
            float(validations[best_node["node_id"]]["mae"]) if best_node else None
        ),
        "median_successful_mae": (
            statistics.median(successful_maes) if successful_maes else None
        ),
        "candidates_beating_baseline": sum(
            mae < baseline_mae for mae in successful_maes
        ),
        "comparable_parent_child_edges": len(improvements),
        "improving_parent_child_edges": sum(value > 0 for value in improvements),
        "median_parent_child_improvement": (
            statistics.median(improvements) if improvements else None
        ),
        "successful_max_depth_by_root_subtree": successful_max_depth_by_subtree,
        "diagnostic": {
            "applicable": diagnostic_applicable,
            "status": diagnostic_status,
            "minimum_successful_candidates": minimum_successful,
            "criteria": criteria,
        },
    }
    if "resources" in tree:
        report["resources"] = tree["resources"]
    if write:
        if tree.get("frozen"):
            raise ValueError("analysis cannot be added to an already frozen tree")
        atomic_write_json(directory / "analysis.json", report)
    return report
