"""Read-only permutations of a frozen tree's child reveal order."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from random import Random
from types import MappingProxyType

from .tree_source import TreeSource


def reorder_children(
    source: TreeSource, *, mode: str, seed: int | None = None
) -> TreeSource:
    if mode not in {"stored", "reverse", "shuffled"}:
        raise ValueError("unknown child order mode")
    if mode == "shuffled" and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("shuffled order needs a nonnegative integer seed")
    if mode != "shuffled" and seed is not None:
        raise ValueError("seed is only used for shuffled order")
    nodes = {}
    for node_id, node in source.nodes.items():
        children = list(node.children)
        if mode == "reverse":
            children.reverse()
        elif mode == "shuffled":
            # A local per-parent seed makes the permutation independent of policy,
            # node quality and dictionary iteration order.
            key = json.dumps(
                ["child-order-v1", source.tree_id, node_id, seed],
                separators=(",", ":"),
            )
            derived = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
            Random(derived).shuffle(children)
        nodes[node_id] = replace(node, children=tuple(children))
    return replace(source, nodes=MappingProxyType(nodes))
