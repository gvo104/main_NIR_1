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

    @property
    def eligible(self) -> tuple[ObservedNode, ...]:
        return tuple(
            node
            for node in self.nodes
            if node.depth < self.max_depth
            and node.revealed_children < self.branch_factor
        )
