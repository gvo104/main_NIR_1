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

from nir_stage1.prepare import REGION_SHA256

from .config import PROMPT_REVISIONS

SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = {1, 2, 3, 4}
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


def expected_schedule(
    branch_factor: int, max_depth: int, *, root_branch_factor: int | None = None
) -> list[dict[str, Any]]:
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
        width = (root_branch_factor or branch_factor) if depth == 1 else branch_factor
        following = []
        for parent_id in frontier:
            for child_index in range(width):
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
    predictions = [fold.get("prediction") for fold in report.get("folds", [])]
    prediction_vector_sha256 = None
    if predictions and all(value is not None for value in predictions):
        encoded = json.dumps(
            predictions, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        prediction_vector_sha256 = sha256_bytes(encoded)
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
        "prediction_vector_sha256": prediction_vector_sha256,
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
        for key in (
            "lite_llm_token",
            "server_address",
            "router_ai_token",
            "router_ai_adress",
            "router_ai_address",
        ):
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
    schema_version = tree.get("schema_version")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise TreeValidationError("unsupported tree schema version")
    if tree.get("task", {}).get("split") != "validation":
        raise TreeValidationError("tree task must use validation only")
    if tree.get("pilot_status") not in {"PASS", "BLOCKED"}:
        raise TreeValidationError("pilot is not complete")
    _reject_test_metrics(tree, tree_path)
    if schema_version >= 2:
        prompt = tree.get("prompt", {})
        expected_profile = "era-v3-planned" if schema_version == 4 else "era-v2"
        if "revision" in prompt and (
            schema_version != 4 or prompt["revision"] not in PROMPT_REVISIONS
        ):
            raise TreeValidationError("invalid prompt revision")
        if prompt.get("profile") != expected_profile:
            raise TreeValidationError("schema prompt profile mismatch")
        for relative_key, checksum_key in (
            ("template_path", "template_sha256"),
            ("data_overview_path", "data_overview_sha256"),
        ):
            relative = prompt.get(relative_key)
            checksum = prompt.get(checksum_key)
            if not isinstance(relative, str) or not isinstance(checksum, str):
                raise TreeValidationError("schema v2+ prompt metadata is incomplete")
            path = directory / relative
            if not path.is_file() or sha256_file(path) != checksum:
                raise TreeValidationError(
                    f"schema v2+ prompt checksum mismatch: {relative}"
                )
    generator = tree.get("generator", {})
    if schema_version >= 3:
        if generator.get("provider") not in {"litellm", "routerai"}:
            raise TreeValidationError("schema v3 generator provider is invalid")
        if generator.get("reasoning_api") not in {"flat", "object", "none"}:
            raise TreeValidationError("schema v3 reasoning API is invalid")
        if not isinstance(generator.get("reasoning_effort"), str):
            raise TreeValidationError("schema v3 reasoning effort is missing")
    limits = tree.get("limits", {})
    location = tree.get("task", {}).get("location", "US")
    if location not in REGION_SHA256:
        raise TreeValidationError("unsupported tree location")
    if location != "US":
        from nir_stage1.prepare import DATA_PATH, load_verified_dataset

        data_path = DATA_PATH.parent / location / DATA_PATH.name
        dataset = load_verified_dataset(data_path)
        if dataset.location != location or sha256_file(data_path) != tree["task"].get(
            "dataset_sha256"
        ):
            raise TreeValidationError("tree data provenance mismatch")
        folds = dataset.folds("validation")
        expected_baseline = math.fsum(
            abs(fold.history[-1][1] - fold.truth) for fold in folds
        ) / len(folds)
    else:
        expected_baseline = 6332.714285714285
    branch_factor = limits.get("branch_factor")
    max_depth = limits.get("max_depth")
    root_width = limits.get("root_branch_factor", branch_factor)
    if any(
        type(value) is not int or value <= 0
        for value in (branch_factor, max_depth, root_width)
    ):
        raise TreeValidationError("invalid tree limits")
    expected = expected_schedule(
        branch_factor, max_depth, root_branch_factor=root_width
    )
    if "root_branch_factor" in limits and limits.get("maximum_nodes") != len(expected):
        raise TreeValidationError("tree limits do not match schedule size")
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
        if schema_version >= 2:
            expected_sample = None if node_id == "n000" else node_id
            if node.get("sample_id") != expected_sample:
                raise TreeValidationError(f"invalid sample_id for {node_id}")
            if generation.get("prompt_profile") != expected_profile:
                raise TreeValidationError(f"invalid prompt profile for {node_id}")
            if generation.get("sample_id") != expected_sample:
                raise TreeValidationError(
                    f"generation sample_id mismatch for {node_id}"
                )
            if generation.get("data_overview_sha256") != tree["prompt"].get(
                "data_overview_sha256"
            ):
                raise TreeValidationError(f"data overview mismatch for {node_id}")
        if schema_version >= 3:
            if generation.get("provider") != generator["provider"]:
                raise TreeValidationError(f"provider mismatch for {node_id}")
            if generation.get("reasoning_api") != generator["reasoning_api"]:
                raise TreeValidationError(f"reasoning API mismatch for {node_id}")
            reasoning_tokens = generation.get("reasoning_tokens")
            if reasoning_tokens is not None and (
                isinstance(reasoning_tokens, bool)
                or not isinstance(reasoning_tokens, int)
                or reasoning_tokens < 0
            ):
                raise TreeValidationError(
                    f"invalid reasoning token count for {node_id}"
                )
            if node_id != tree.get("root_id"):
                if generation.get("model") != generator.get("model"):
                    raise TreeValidationError(f"model mismatch for {node_id}")
                parameters = generation.get("parameters", {})
                if parameters.get("reasoning_effort") != generator.get(
                    "reasoning_effort"
                ):
                    raise TreeValidationError(
                        f"reasoning effort mismatch for {node_id}"
                    )
        if status == "PASS":
            mae = validation.get("mae")
            score = validation.get("score")
            if not isinstance(mae, (int, float)) or score != -float(mae):
                raise TreeValidationError(f"invalid MAE/score for {node_id}")
            if schema_version >= 2 and not isinstance(
                validation.get("prediction_vector_sha256"), str
            ):
                raise TreeValidationError(
                    f"successful schema v2+ node has no prediction vector for {node_id}"
                )
            if node_id == "n000" and not math.isclose(
                float(mae), expected_baseline, rel_tol=0, abs_tol=1e-12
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
    if schema_version >= 2:
        validation_by_id = {
            node["node_id"]: read_json(
                directory / "nodes" / node["node_id"] / "validation.json"
            )
            for node in nodes
        }
        candidate_validations = [
            validation_by_id[node["node_id"]]
            for node in nodes
            if node["node_id"] != tree.get("root_id")
        ]
        candidate_vectors = {
            validation["prediction_vector_sha256"]
            for validation in candidate_validations
            if validation.get("prediction_vector_sha256")
        }
        first_level_vectors = {
            validation_by_id[node["node_id"]].get("prediction_vector_sha256")
            for node in nodes
            if node.get("depth") == 1
        }
        first_level_vectors.discard(None)
        candidate_maes = [
            float(validation["mae"])
            for validation in candidate_validations
            if validation.get("mae") is not None
        ]
        baseline_mae = float(validation_by_id[tree["root_id"]]["mae"])
        best_candidate_mae = min(candidate_maes, default=None)
        beats_baseline = (
            best_candidate_mae is not None and best_candidate_mae < baseline_mae
        )
        ready = (
            len(first_level_vectors) == root_width
            and len(candidate_vectors) >= root_width
            and beats_baseline
        )
        readiness = tree.get("readiness", {})
        expected_readiness = {
            "status": "READY" if ready else "NEEDS_REVISION",
            "unique_first_level_prediction_vectors": len(first_level_vectors),
            "unique_candidate_prediction_vectors": len(candidate_vectors),
            "best_candidate_mae": best_candidate_mae,
            "baseline_mae": baseline_mae,
            "beats_baseline": beats_baseline,
        }
        if readiness != expected_readiness:
            raise TreeValidationError("tree readiness summary is inconsistent")
    if schema_version == 4:
        from .planning import validate_planning_tree

        try:
            validate_planning_tree(directory, tree)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise TreeValidationError(f"invalid planning artifacts: {exc}") from exc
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
            "schema_version": tree["schema_version"],
            "tree_id": tree["tree_id"],
            "created_at": utc_now(),
            "files": files,
        },
    )
    validate_tree(destination, repo_root=repo_root)
    return destination
