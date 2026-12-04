from __future__ import annotations

from types import MappingProxyType

import pytest

from nir_search.tree_source import StoredNode, TreeSource


@pytest.fixture
def small_tree():
    # Best descendant lies behind an execution error; all seven nodes are retained.
    specs = [
        ("n000", None, 0, "PASS", 10.0, ("n001", "n002")),
        ("n001", "n000", 1, "EXECUTION_ERROR", None, ("n003", "n004")),
        ("n002", "n000", 1, "PASS", 20.0, ("n005", "n006")),
        ("n003", "n001", 2, "PASS", 1.0, ()),
        ("n004", "n001", 2, "GENERATION_ERROR", None, ()),
        ("n005", "n002", 2, "PASS", 10.0, ()),
        ("n006", "n002", 2, "PASS", 10.0, ()),
    ]
    nodes = {
        nid: StoredNode(
            nid, parent, depth, status, mae, -mae if mae is not None else None, children
        )
        for nid, parent, depth, status, mae, children in specs
    }
    return TreeSource(
        "fixture", "n000", 2, 2, MappingProxyType(nodes), "fixture-checksum", {}
    )
