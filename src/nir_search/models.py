"""Immutable observations shared with search policies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObservedNode:
    node_id: str
    parent_id: str | None
    depth: int
    status: str
    mae: float | None
    score: float | None
    discovery_index: int
    visits: int = 0
    revealed_children: int = 0


@dataclass(frozen=True)
class SearchState:
    nodes: tuple[ObservedNode, ...]
    branch_factor: int
    max_depth: int
    root_branch_factor: int | None = None
    budget: int | None = None

    def child_limit(self, node: ObservedNode) -> int:
        if node.depth == 0 and self.root_branch_factor is not None:
            return self.root_branch_factor
        return self.branch_factor

    @property
    def eligible(self) -> tuple[ObservedNode, ...]:
        return tuple(
            node
            for node in self.nodes
            if node.depth < self.max_depth
            and node.revealed_children < self.child_limit(node)
        )
