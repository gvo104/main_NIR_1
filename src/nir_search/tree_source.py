"""Trusted frozen-tree adapter. Hidden nodes never enter policy state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from nir_stage2.tree import read_json, sha256_file, validate_tree

from .models import ObservedNode
from nir_stage2.resources import RequestUsage


@dataclass(frozen=True)
class StoredNode:
    node_id: str
    parent_id: str | None
    depth: int
    status: str
    mae: float | None
    score: float | None
    children: tuple[str, ...]


@dataclass(frozen=True)
class TreeSource:
    tree_id: str
    root_id: str
    branch_factor: int
    max_depth: int
    nodes: Mapping[str, StoredNode]
    manifest_sha256: str
    provenance: dict
    planning_usage: Mapping[str, tuple[RequestUsage, ...]] = field(default_factory=dict)
    generation_usage: Mapping[str, tuple[RequestUsage, ...]] = field(
        default_factory=dict
    )
    root_branch_factor: int | None = None

    def observation(self, node_id: str, discovery_index: int) -> ObservedNode:
        node = self.nodes[node_id]
        return ObservedNode(
            node.node_id,
            node.parent_id,
            node.depth,
            node.status,
            node.mae,
            node.score,
            discovery_index,
        )

    def reveal(
        self, parent_id: str, child_index: int, discovery_index: int
    ) -> ObservedNode:
        child_id = self.nodes[parent_id].children[child_index]
        return self.observation(child_id, discovery_index)

    @property
    def oracle_mae(self) -> float:
        return min(node.mae for node in self.nodes.values() if node.mae is not None)


def load_tree(path: str | Path) -> TreeSource:
    directory = Path(path).resolve()
    tree = validate_tree(directory)
    if tree.get("frozen") is not True:
        raise ValueError("search requires a frozen tree")
    nodes = {}
    for spec in tree["nodes"]:
        result = read_json(directory / "nodes" / spec["node_id"] / "validation.json")
        mae, score = result.get("mae"), result.get("score")
        if spec["status"] == "PASS":
            if (
                isinstance(mae, bool)
                or not isinstance(mae, (int, float))
                or not math.isfinite(mae)
                or mae < 0
                or isinstance(score, bool)
                or score != -mae
            ):
                raise ValueError(f"invalid successful result: {spec['node_id']}")
        nodes[spec["node_id"]] = StoredNode(
            spec["node_id"],
            spec["parent_id"],
            spec["depth"],
            spec["status"],
            mae,
            score,
            tuple(spec["children"]),
        )
    if nodes[tree["root_id"]].mae is None:
        raise ValueError("root must have a successful baseline result")
    # Keep only protocol-relevant generator fields, not cost or runtime bookkeeping.
    provenance = {
        "task": tree["task"],
        "generator": {
            key: tree["generator"].get(key)
            for key in (
                "provider",
                "model",
                "max_tokens",
                "temperature",
                "reasoning_effort",
                "reasoning_api",
                "prompt_profile",
            )
        },
        "prompt": tree.get("prompt"),
        "limits": tree["limits"],
    }
    generation_usage = {
        nid: (
            RequestUsage.from_record(
                read_json(directory / "nodes" / nid / "generation.json")
            ),
        )
        for nid in nodes
        if nid != tree["root_id"]
    }
    planning_usage = {}
    if tree["schema_version"] == 4:
        from nir_stage2.planning import packet_usage

        provenance["planning"] = tree["planning"]
        planning_usage = {
            nid: packet_usage(directory, nid)
            for nid, node in nodes.items()
            if node.children
        }
    return TreeSource(
        tree["tree_id"],
        tree["root_id"],
        tree["limits"]["branch_factor"],
        tree["limits"]["max_depth"],
        MappingProxyType(nodes),
        sha256_file(directory / "manifest.json"),
        provenance,
        MappingProxyType(planning_usage),
        MappingProxyType(generation_usage),
        root_branch_factor=tree["limits"].get("root_branch_factor"),
    )


def check_compatible(trees: tuple[TreeSource, ...]) -> None:
    if not trees:
        raise ValueError("at least one tree is required")
    if len({tree.tree_id for tree in trees}) != len(trees):
        raise ValueError("duplicate tree IDs")
    if any(tree.provenance != trees[0].provenance for tree in trees[1:]):
        raise ValueError("incompatible tree task, generator, prompt or limits")
