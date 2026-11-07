"""Persistent tree schema, validation, and freezing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

SCHEMA_VERSION = 1
REQUIRED_NODE_FILES = (
    "prompt.md",
    "response.md",
    "candidate.py",
    "generation.json",
    "validation.json",
)


class TreeValidationError(ValueError):
    """A working or frozen tree violates the stage 2 schema."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TreeValidationError(f"invalid JSON file: {path}") from exc


def _reject_test_metrics(payload: Any, path: Path) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if str(key).lower().startswith("test_"):
                raise TreeValidationError(f"test metric leaked into {path.name}")
            _reject_test_metrics(value, path)
    elif isinstance(payload, list):
        for value in payload:
            _reject_test_metrics(value, path)


def expected_schedule(branch_factor: int, max_depth: int) -> list[dict[str, Any]]:
    schedule: list[dict[str, Any]] = [
        {
            "node_id": "n000",
            "parent_id": None,
            "depth": 0,
            "child_index": None,
        }
    ]
    frontier = ["n000"]
    next_number = 1
    for depth in range(1, max_depth + 1):
        following = []
        for parent_id in frontier:
            for child_index in range(branch_factor):
                node_id = f"n{next_number:03d}"
                schedule.append(
                    {
                        "node_id": node_id,
                        "parent_id": parent_id,
                        "depth": depth,
                        "child_index": child_index,
                    }
                )
                following.append(node_id)
                next_number += 1
        frontier = following
    return schedule


def compact_validation(report: dict[str, Any]) -> dict[str, Any]:
    messages: list[str] = []
    error_types: list[str] = []
    for fold in report.get("folds", []):
        error_type = fold.get("error_type")
        message = fold.get("message")
        if error_type and error_type not in error_types:
            error_types.append(str(error_type))
        if message:
            compact = str(message).strip()[:2000]
            if compact and compact not in messages:
                messages.append(compact)
        if len(messages) >= 3 and len(error_types) >= 3:
            break
    if report.get("status") == "PASS":
        category = None
    elif any(
        name in {"TimeoutError", "ContainerExecutionError"} for name in error_types
    ):
        category = "execution"
    else:
        category = "prediction_or_execution"
    return {
        "split": "validation",
        "status": report.get("status"),
        "mae": report.get("mae"),
        "score": -float(report["mae"]) if report.get("mae") is not None else None,
        "total_weeks": report.get("total_weeks"),
        "successful_weeks": report.get("successful_weeks"),
        "error_weeks": report.get("error_weeks"),
        "execution_seconds": sum(
            float(fold.get("execution_seconds") or 0.0)
            for fold in report.get("folds", [])
        ),
        "error_category": category,
        "error_types": error_types[:3],
        "error_messages": messages[:3],
    }


def _sensitive_values(root: Path) -> list[str]:
    values: list[str] = []
    for env_path in (root / ".env", root.parent / ".env"):
        if not env_path.is_file():
            continue
        parsed = dotenv_values(env_path)
        for key in ("lite_llm_token", "server_address"):
            value = parsed.get(key)
            if value and value not in values:
                values.append(value)
    return values


def _scan_secrets(tree_dir: Path, values: list[str]) -> None:
    for path in tree_dir.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        for value in values:
            if value.encode() in data:
                raise TreeValidationError(
                    f"sensitive configuration leaked into {path.relative_to(tree_dir)}"
                )


def validate_tree(tree_dir: str | Path, *, repo_root: str | Path | None = None) -> dict:
    directory = Path(tree_dir).resolve()
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    tree_path = directory / "tree.json"
    if not tree_path.is_file():
        raise TreeValidationError("tree.json is missing")
    tree = read_json(tree_path)
    if tree.get("schema_version") != SCHEMA_VERSION:
        raise TreeValidationError("unsupported tree schema version")
    if tree.get("task", {}).get("split") != "validation":
        raise TreeValidationError("tree task must use validation only")
    if tree.get("pilot_status") not in {"PASS", "BLOCKED"}:
        raise TreeValidationError("pilot is not complete")
    _reject_test_metrics(tree, tree_path)
    branch_factor = tree.get("limits", {}).get("branch_factor")
    max_depth = tree.get("limits", {}).get("max_depth")
    if not isinstance(branch_factor, int) or not isinstance(max_depth, int):
        raise TreeValidationError("tree limits are missing")
    expected = expected_schedule(branch_factor, max_depth)
    nodes = tree.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(expected):
        raise TreeValidationError(f"expected {len(expected)} classified nodes")
    node_by_id = {node.get("node_id"): node for node in nodes}
    if len(node_by_id) != len(nodes):
        raise TreeValidationError("node IDs must be unique")
    for specification, node in zip(expected, nodes, strict=True):
        for key in ("node_id", "parent_id", "depth", "child_index"):
            if node.get(key) != specification[key]:
                raise TreeValidationError(
                    f"node order or relationship mismatch at {specification['node_id']}"
                )
        node_id = specification["node_id"]
        node_dir = directory / "nodes" / node_id
        for name in REQUIRED_NODE_FILES:
            if not (node_dir / name).is_file():
                raise TreeValidationError(f"{node_id}/{name} is missing")
        generation = read_json(node_dir / "generation.json")
        validation = read_json(node_dir / "validation.json")
        _reject_test_metrics(generation, node_dir / "generation.json")
        _reject_test_metrics(validation, node_dir / "validation.json")
        status = node.get("status")
        if status not in {"PASS", "GENERATION_ERROR", "EXECUTION_ERROR"}:
            raise TreeValidationError(f"invalid status for {node_id}")
        if validation.get("split") != "validation":
            raise TreeValidationError(f"non-validation result in {node_id}")
        if status == "PASS":
            mae = validation.get("mae")
            score = validation.get("score")
            if not isinstance(mae, (int, float)) or score != -float(mae):
                raise TreeValidationError(f"invalid MAE/score for {node_id}")
            if node_id == "n000" and not math.isclose(
                float(mae), 6332.714285714285, rel_tol=0, abs_tol=1e-12
            ):
                raise TreeValidationError("root baseline MAE changed")
        elif validation.get("mae") is not None or validation.get("score") is not None:
            raise TreeValidationError(f"failed node {node_id} has a numeric score")
        if status == "GENERATION_ERROR" and generation.get("status") != status:
            raise TreeValidationError(f"generation status mismatch for {node_id}")
        if status != "GENERATION_ERROR" and generation.get("status") != "PASS":
            raise TreeValidationError(f"generation status mismatch for {node_id}")
        if status == "EXECUTION_ERROR" and validation.get("status") != "ERROR":
            raise TreeValidationError(f"execution status mismatch for {node_id}")
        if status == "GENERATION_ERROR" and validation.get("status") != "NOT_RUN":
            raise TreeValidationError(
                f"generation result was unexpectedly executed for {node_id}"
            )
        for field, filename in (
            ("prompt_sha256", "prompt.md"),
            ("response_sha256", "response.md"),
            ("code_sha256", "candidate.py"),
        ):
            if generation.get(field) != sha256_file(node_dir / filename):
                raise TreeValidationError(f"{filename} checksum mismatch for {node_id}")
        code_hash = sha256_file(node_dir / "candidate.py")
        if generation.get("code_sha256") != code_hash:
            raise TreeValidationError(f"candidate checksum mismatch for {node_id}")
        expected_children = [
            item["node_id"] for item in expected if item["parent_id"] == node_id
        ]
        if node.get("children") != expected_children:
            raise TreeValidationError(f"child order mismatch for {node_id}")
        if specification["parent_id"] not in {None, *node_by_id}:
            raise TreeValidationError(f"missing parent for {node_id}")
    summary = tree.get("summary", {})
    if summary.get("nodes") != len(nodes):
        raise TreeValidationError("tree summary node count mismatch")
    _scan_secrets(directory, _sensitive_values(root))
    manifest_path = directory / "manifest.json"
    if tree.get("frozen"):
        if not manifest_path.is_file():
            raise TreeValidationError("frozen tree has no manifest")
        manifest = read_json(manifest_path)
        actual_files = {
            str(path.relative_to(directory))
            for path in directory.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        if set(manifest.get("files", {})) != actual_files:
            raise TreeValidationError("frozen manifest file list mismatch")
        for relative, checksum in manifest.get("files", {}).items():
            path = directory / relative
            if not path.is_file() or sha256_file(path) != checksum:
                raise TreeValidationError(f"frozen checksum mismatch: {relative}")
    return tree


def freeze_tree(
    source: str | Path,
    *,
    destination_root: str | Path,
    repo_root: str | Path | None = None,
) -> Path:
    source_dir = Path(source).resolve()
    tree = validate_tree(source_dir, repo_root=repo_root)
    destination = Path(destination_root).resolve() / tree["tree_id"]
    if destination.exists():
        raise FileExistsError(f"frozen tree already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source_dir,
        destination,
        ignore=shutil.ignore_patterns(
            "raw", "raw_generation.json", "transport_error.json"
        ),
    )
    frozen_tree = read_json(destination / "tree.json")
    frozen_tree["frozen"] = True
    frozen_tree["frozen_at"] = utc_now()
    atomic_write_json(destination / "tree.json", frozen_tree)
    files = {
        str(path.relative_to(destination)): sha256_file(path)
        for path in sorted(destination.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    atomic_write_json(
        destination / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "tree_id": tree["tree_id"],
            "created_at": utc_now(),
            "files": files,
        },
    )
    validate_tree(destination, repo_root=repo_root)
    return destination
