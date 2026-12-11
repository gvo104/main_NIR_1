"""Resumable breadth-first construction of fixed candidate trees."""

from __future__ import annotations

import fcntl
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from itertools import batched, groupby
from pathlib import Path
from typing import Any, Callable

from nir_stage0.llm_client import ReasoningBudgetExhaustedError, create_openai_client
from nir_stage1.evaluate import evaluate_validation
from nir_stage1.prepare import DATA_PATH, ROOT, load_verified_dataset

from .config import (
    CONTROL_CASE_REVISIONS,
    ROOT_ANALYSIS_REVISION,
    Stage2Config,
    validate_tree_id,
)
from .generator import (
    APIRequestError,
    GenerationFormatError,
    RawGeneration,
    TransportExhaustedError,
    parse_raw_generation,
    request_generation,
)
from .parallel import process_level
from .prompts import (
    LAG_AWARE_REVISIONS,
    build_data_overview,
    build_prompt,
    RESPONSE_CONTRACTS,
    prompt_template,
    response_contract_for_template,
)
from . import planning
from .tree import (
    SCHEMA_VERSION,
    atomic_write_json,
    compact_validation,
    expected_schedule,
    read_json,
    sha256_file,
    utc_now,
)

BASELINE_PATH = ROOT / "scripts/stage1/baseline.py"
BASELINE_MAE = 6332.714285714285


def _data_path(config):
    return (
        DATA_PATH
        if config.location == "US"
        else DATA_PATH.parent / config.location / DATA_PATH.name
    )


def _baseline_mae(config):
    if config.location == "US":
        return BASELINE_MAE
    folds = load_verified_dataset(_data_path(config)).folds("validation")
    return math.fsum(abs(fold.history[-1][1] - fold.truth) for fold in folds) / len(
        folds
    )


class BuildInfrastructureError(RuntimeError):
    """Tree construction stopped before a candidate response was received."""


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _node_children(schedule: list[dict[str, Any]], node_id: str) -> list[str]:
    return [item["node_id"] for item in schedule if item["parent_id"] == node_id]


def _node_entry(
    specification: dict[str, Any],
    *,
    operator: str,
    status: str,
    schedule: list[dict[str, Any]],
    sample_id: str | None,
) -> dict[str, Any]:
    node_id = specification["node_id"]
    return {
        **specification,
        "operator": operator,
        "sample_id": sample_id,
        "status": status,
        "children": _node_children(schedule, node_id),
        "artifacts": {
            "prompt": f"nodes/{node_id}/prompt.md",
            "response": f"nodes/{node_id}/response.md",
            "code": f"nodes/{node_id}/candidate.py",
            "generation": f"nodes/{node_id}/generation.json",
            "validation": f"nodes/{node_id}/validation.json",
        },
    }


def _save_tree(directory: Path, tree: dict[str, Any]) -> None:
    atomic_write_json(directory / "tree.json", tree)


def _upsert_node(tree: dict[str, Any], entry: dict[str, Any]) -> None:
    nodes = tree["nodes"]
    for index, node in enumerate(nodes):
        if node["node_id"] == entry["node_id"]:
            nodes[index] = entry
            return
    nodes.append(entry)


def _initial_tree(
    config: Stage2Config,
    tree_id: str,
    schedule: list[dict],
    prompt_metadata: dict[str, Any],
) -> dict:
    result = {
        "schema_version": 4 if config.planner is not None else SCHEMA_VERSION,
        "tree_id": tree_id,
        "created_at": utc_now(),
        "frozen": False,
        "frozen_at": None,
        "pilot_status": "RUNNING",
        "task": {
            "target": "wk inc flu hosp",
            "location": config.location,
            "horizon": 1,
            "split": "validation",
            "metric": "mae",
            "dataset_sha256": sha256_file(_data_path(config)),
            "baseline_sha256": sha256_file(BASELINE_PATH),
        },
        "generator": {
            "provider": config.llm.provider,
            "model": config.llm.llm_model,
            "max_tokens": config.llm.aide_max_tokens,
            "temperature": config.llm.temperature,
            "reasoning_effort": config.llm.reasoning_effort,
            "reasoning_api": config.llm.reasoning_api,
            "request_timeout": config.llm.request_timeout,
            "transport_attempts": config.tree.transport_attempts,
            "prompt_profile": config.prompt.profile,
            "cost_usd": None,
        },
        "limits": {
            "branch_factor": config.tree.branch_factor,
            "max_depth": config.tree.max_depth,
            "maximum_nodes": len(schedule),
        },
        "prompt": prompt_metadata,
        "root_id": "n000",
        "node_order": [item["node_id"] for item in schedule],
        "nodes": [],
    }
    if config.tree.root_branch_factor is not None:
        result["limits"]["root_branch_factor"] = config.tree.root_branch_factor
    if config.planner is not None:
        result["planning"] = planning.planner_protocol(config)
    return result


def _load_or_initialize(
    directory: Path,
    config: Stage2Config,
    tree_id: str,
    schedule: list[dict],
    prompt_metadata: dict[str, Any],
) -> dict:
    tree_path = directory / "tree.json"
    if not tree_path.exists():
        tree = _initial_tree(config, tree_id, schedule, prompt_metadata)
        _save_tree(directory, tree)
        return tree
    tree = read_json(tree_path)
    if tree.get("frozen"):
        raise BuildInfrastructureError("a frozen tree cannot be resumed")
    expected = _initial_tree(config, tree_id, schedule, prompt_metadata)
    if config.planner is not None and "revision" not in tree.get("prompt", {}):
        if config.prompt.revision != "current":
            raise BuildInfrastructureError(
                "existing checkpoint has a different prompt revision"
            )
        expected["prompt"] = {
            k: v for k, v in expected["prompt"].items() if k != "revision"
        }
    if config.planner is not None:
        # A known older prompt remains pinned for the entire existing run.
        # The file is checked before loading; its hash must still match metadata.
        expected["planning"]["template_sha256"] = sha256_file(
            directory / "planner_template.md"
        )
    for key in (
        "schema_version",
        "tree_id",
        "task",
        "generator",
        "limits",
        "prompt",
        "node_order",
        "planning",
    ):
        if tree.get(key) != expected.get(key):
            raise BuildInfrastructureError(
                f"existing checkpoint is incompatible with current {key}"
            )
    return tree


def _not_run_validation(category: str, message: str) -> dict[str, Any]:
    return {
        "split": "validation",
        "status": "NOT_RUN",
        "mae": None,
        "score": None,
        "total_weeks": 35,
        "successful_weeks": 0,
        "error_weeks": 35,
        "execution_seconds": 0.0,
        "error_category": category,
        "error_types": [],
        "error_messages": [message[:2000]],
    }


def _evaluate(
    program: Path,
    *,
    config: Stage2Config,
    raw_root: Path,
    evaluator: Callable[..., tuple[dict, Path]],
) -> dict[str, Any]:
    report, report_path = evaluator(
        program,
        load_verified_dataset(_data_path(config)),
        image=config.llm.executor_image,
        artifact_root=raw_root,
    )
    compact = compact_validation(report)
    if compact["status"] != "PASS" and Path(report_path).exists():
        messages = list(compact["error_messages"])
        for output_path in sorted(
            Path(report_path).parent.glob("folds/*/stdout_stderr.txt")
        ):
            output = output_path.read_text(encoding="utf-8", errors="replace").strip()
            if output and output not in messages:
                messages.append(output[:2000])
            if len(messages) == 3:
                break
        compact["error_messages"] = messages[:3]
    if not compact["error_messages"]:
        compact["error_messages"] = list(compact["error_types"][:3])
    return compact


def _create_root(
    run_dir: Path,
    tree: dict[str, Any],
    schedule: list[dict[str, Any]],
    config: Stage2Config,
    prompt_metadata: dict[str, Any],
    evaluator: Callable[..., tuple[dict, Path]],
) -> None:
    node_dir = run_dir / "nodes/n000"
    validation_path = node_dir / "validation.json"
    candidate_path = node_dir / "candidate.py"
    node_dir.mkdir(parents=True, exist_ok=True)
    baseline_code = BASELINE_PATH.read_text(encoding="utf-8")
    if (
        candidate_path.exists()
        and candidate_path.read_text(encoding="utf-8") != baseline_code
    ):
        raise BuildInfrastructureError("checkpoint baseline code was modified")
    _write_text(candidate_path, baseline_code)
    _write_text(node_dir / "prompt.md", "Root node: Stage 1 persistence baseline.\n")
    _write_text(node_dir / "response.md", "Root node was not generated by an LLM.\n")
    atomic_write_json(
        node_dir / "generation.json",
        {
            "status": "PASS",
            "operator": "root",
            "provider": config.llm.provider,
            "reasoning_api": config.llm.reasoning_api,
            "model": None,
            "parameters": None,
            "request_seconds": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": None,
            "prompt_profile": config.prompt.profile,
            "sample_id": None,
            "data_overview_sha256": prompt_metadata["data_overview_sha256"],
            "prompt_sha256": sha256_file(node_dir / "prompt.md"),
            "response_sha256": sha256_file(node_dir / "response.md"),
            "code_sha256": sha256_file(candidate_path),
        },
    )
    if validation_path.exists():
        validation = read_json(validation_path)
    else:
        validation = _evaluate(
            candidate_path,
            config=config,
            raw_root=run_dir / "raw/n000",
            evaluator=evaluator,
        )
        atomic_write_json(validation_path, validation)
    baseline_mae = _baseline_mae(config)
    if validation.get("status") != "PASS" or not math.isclose(
        float(validation.get("mae", math.inf)), baseline_mae, rel_tol=0, abs_tol=1e-12
    ):
        raise BuildInfrastructureError(
            f"baseline validation changed: expected MAE {baseline_mae}, got {validation.get('mae')}"
        )
    _upsert_node(
        tree,
        _node_entry(
            schedule[0],
            operator="root",
            status="PASS",
            schedule=schedule,
            sample_id=None,
        ),
    )
    _save_tree(run_dir, tree)


def _raw_from_checkpoint(path: Path) -> RawGeneration:
    payload = read_json(path)
    payload.setdefault("reasoning_tokens", None)
    return RawGeneration(**payload)


def _generate_node(
    run_dir: Path,
    parent: dict[str, Any],
    specification: dict[str, Any],
    config: Stage2Config,
    data_overview: dict[str, Any],
    prompt_metadata: dict[str, Any],
    client: Any,
    direction: dict[str, Any] | None,
    response_contract: str,
    operator: str,
    root_analysis: str | None,
) -> dict[str, Any]:
    node_id = specification["node_id"]
    parent_id = parent["node_id"]
    parent_dir = run_dir / "nodes" / parent_id
    parent_validation = (
        {} if operator == "draft" else read_json(parent_dir / "validation.json")
    )
    node_dir = run_dir / "nodes" / node_id
    node_dir.mkdir(parents=True, exist_ok=True)
    parent_code = (
        (parent_dir / "candidate.py").read_text(encoding="utf-8")
        if operator != "draft" and parent["status"] != "GENERATION_ERROR"
        else ""
    )
    sample_id = node_id
    prompt = build_prompt(
        profile=config.prompt.profile,
        operator=operator,
        parent_code=parent_code,
        sample_id=sample_id,
        data_overview=data_overview,
        parent_response=(
            ""
            if operator == "draft"
            else (parent_dir / "response.md").read_text(encoding="utf-8")
        ),
        parent_validation=parent_validation,
        error_messages=parent_validation.get("error_messages", []),
        direction=direction,
        response_contract=response_contract,
        root_analysis=root_analysis,
    )
    prompt_path = node_dir / "prompt.md"
    if prompt_path.exists() and prompt_path.read_text(encoding="utf-8") != prompt:
        raise BuildInfrastructureError(f"checkpoint prompt changed for {node_id}")
    _write_text(prompt_path, prompt)

    generation_path = node_dir / "generation.json"
    candidate_path = node_dir / "candidate.py"
    raw_path = node_dir / "raw_generation.json"
    response_path = node_dir / "response.md"
    if generation_path.exists():
        generation = read_json(generation_path)
    else:
        if raw_path.exists():
            raw = _raw_from_checkpoint(raw_path)
            if not response_path.exists():
                _write_text(response_path, raw.response or "")
        else:
            try:
                raw = request_generation(
                    client,
                    config.llm,
                    prompt,
                    attempts=config.tree.transport_attempts,
                )
            except (TransportExhaustedError, APIRequestError) as exc:
                category = (
                    "transport" if isinstance(exc, TransportExhaustedError) else "api"
                )
                atomic_write_json(
                    node_dir / "transport_error.json",
                    {
                        "error_category": category,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    },
                )
                raise BuildInfrastructureError(str(exc)) from exc
            atomic_write_json(raw_path, asdict(raw))
            _write_text(response_path, raw.response or "")
        try:
            plan, code = parse_raw_generation(raw)
        except (GenerationFormatError, ReasoningBudgetExhaustedError) as exc:
            _write_text(candidate_path, "# No valid candidate program was extracted.\n")
            category = (
                "reasoning_budget_exhausted"
                if isinstance(exc, ReasoningBudgetExhaustedError)
                else "response_format"
            )
            generation = {
                "status": "GENERATION_ERROR",
                "operator": operator,
                "provider": config.llm.provider,
                "reasoning_api": config.llm.reasoning_api,
                "model": config.llm.llm_model,
                "response_model": raw.response_model,
                "parameters": {
                    "max_tokens": config.llm.aide_max_tokens,
                    "temperature": config.llm.temperature,
                    "reasoning_effort": config.llm.reasoning_effort,
                },
                "request_seconds": raw.request_seconds,
                "input_tokens": raw.input_tokens,
                "output_tokens": raw.output_tokens,
                "reasoning_tokens": raw.reasoning_tokens,
                "finish_reason": raw.finish_reason,
                "cost_rub": raw.cost_rub,
                "cost_usd": None,
                "prompt_profile": config.prompt.profile,
                "sample_id": sample_id,
                "data_overview_sha256": prompt_metadata["data_overview_sha256"],
                "error_category": category,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "prompt_sha256": sha256_file(prompt_path),
                "response_sha256": sha256_file(response_path),
                "code_sha256": sha256_file(candidate_path),
            }
        else:
            _write_text(candidate_path, code)
            generation = {
                "status": "PASS",
                "operator": operator,
                "provider": config.llm.provider,
                "reasoning_api": config.llm.reasoning_api,
                "model": config.llm.llm_model,
                "response_model": raw.response_model,
                "parameters": {
                    "max_tokens": config.llm.aide_max_tokens,
                    "temperature": config.llm.temperature,
                    "reasoning_effort": config.llm.reasoning_effort,
                },
                "request_seconds": raw.request_seconds,
                "input_tokens": raw.input_tokens,
                "output_tokens": raw.output_tokens,
                "reasoning_tokens": raw.reasoning_tokens,
                "finish_reason": raw.finish_reason,
                "cost_rub": raw.cost_rub,
                "cost_usd": None,
                "prompt_profile": config.prompt.profile,
                "sample_id": sample_id,
                "data_overview_sha256": prompt_metadata["data_overview_sha256"],
                "plan": plan,
                "prompt_sha256": sha256_file(prompt_path),
                "response_sha256": sha256_file(response_path),
                "code_sha256": sha256_file(candidate_path),
            }
        if direction is not None:
            generation.update(
                planning.direction_reference(run_dir, parent_id, direction)
            )
        atomic_write_json(generation_path, generation)

    if direction is not None and any(
        generation.get(k) != v
        for k, v in planning.direction_reference(run_dir, parent_id, direction).items()
    ):
        raise BuildInfrastructureError(f"checkpoint direction changed for {node_id}")

    return generation


def _evaluate_node(
    run_dir: Path,
    specification: dict[str, Any],
    generation: dict[str, Any],
    schedule: list[dict[str, Any]],
    config: Stage2Config,
    evaluator: Callable[..., tuple[dict, Path]],
) -> dict[str, Any]:
    node_id = specification["node_id"]
    node_dir = run_dir / "nodes" / node_id
    validation_path = node_dir / "validation.json"
    if validation_path.exists():
        validation = read_json(validation_path)
    elif generation["status"] != "PASS":
        validation = _not_run_validation(
            generation["error_category"], generation["error_message"]
        )
        atomic_write_json(validation_path, validation)
    else:
        validation = _evaluate(
            node_dir / "candidate.py",
            config=config,
            raw_root=run_dir / "raw" / node_id,
            evaluator=evaluator,
        )
        atomic_write_json(validation_path, validation)

    if generation["status"] != "PASS":
        status = "GENERATION_ERROR"
    elif validation.get("status") == "PASS":
        status = "PASS"
    else:
        status = "EXECUTION_ERROR"
    return _node_entry(
        specification,
        operator=generation["operator"],
        status=status,
        schedule=schedule,
        sample_id=generation["sample_id"],
    )


@contextmanager
def _lock_run(run_dir: Path):
    # The lock lives beside the run, outside the tree and freeze manifest.
    lock_path = run_dir.with_name(f".{run_dir.name}.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BuildInfrastructureError(
                f"another process is building tree {run_dir.name}"
            ) from exc
        yield


def build_tree(
    config: Stage2Config,
    *,
    tree_id: str,
    artifact_root: str | Path = ROOT / "artifacts/stage2/runs",
    client: Any | None = None,
    evaluator: Callable[..., tuple[dict, Path]] = evaluate_validation,
    progress: Callable[[str], None] = print,
    retry_planner: str | None = None,
) -> tuple[dict[str, Any], Path]:
    validate_tree_id(tree_id)
    run_dir = (Path(artifact_root) / tree_id).resolve()
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with _lock_run(run_dir):
        return _build_tree(
            config, tree_id, run_dir, client, evaluator, progress, retry_planner
        )


def _build_tree(
    config: Stage2Config,
    tree_id: str,
    run_dir: Path,
    client: Any | None,
    evaluator: Callable[..., tuple[dict, Path]],
    progress: Callable[[str], None],
    retry_planner: str | None,
) -> tuple[dict[str, Any], Path]:
    if (config.prompt.profile == planning.PROFILE) != (config.planner is not None):
        raise BuildInfrastructureError(
            "planner settings require era-v3-planned and vice versa"
        )
    if retry_planner is not None and config.planner is None:
        raise BuildInfrastructureError("--retry-planner requires a planned tree")
    frozen_dir = ROOT / "data/stage2/trees" / tree_id
    if frozen_dir.exists():
        raise BuildInfrastructureError("a frozen tree cannot be resumed")
    if not _data_path(config).is_file() or not BASELINE_PATH.is_file():
        raise BuildInfrastructureError("stage 1 data or baseline is missing")
    schedule = expected_schedule(
        config.tree.branch_factor,
        config.tree.max_depth,
        root_branch_factor=config.tree.root_branch_factor,
    )
    if (run_dir / "tree.json").exists() and read_json(run_dir / "tree.json").get(
        "frozen"
    ):
        raise BuildInfrastructureError("a frozen tree cannot be resumed")
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_verified_dataset(_data_path(config))
    if dataset.location != config.location:
        raise BuildInfrastructureError("dataset location does not match configuration")
    starts_with_analysis = config.prompt.revision == ROOT_ANALYSIS_REVISION
    data_overview = build_data_overview(
        dataset,
        include_lag_counts=config.prompt.revision in LAG_AWARE_REVISIONS,
        include_control_cases=config.prompt.revision in CONTROL_CASE_REVISIONS,
        include_root_analysis=starts_with_analysis,
    )
    data_overview_path = run_dir / "data_overview.json"
    if data_overview_path.exists():
        if read_json(data_overview_path) != data_overview:
            raise BuildInfrastructureError("checkpoint data overview changed")
    else:
        atomic_write_json(data_overview_path, data_overview)
    template_path = run_dir / "prompt_template.md"
    template = prompt_template(
        profile=config.prompt.profile,
        data_overview=data_overview,
        response_contract=RESPONSE_CONTRACTS[config.prompt.revision],
        revision=config.prompt.revision,
    )
    if template_path.exists():
        template = template_path.read_text(encoding="utf-8")
    else:
        _write_text(template_path, template)
    try:
        response_contract = response_contract_for_template(
            template,
            profile=config.prompt.profile,
            data_overview=data_overview,
            revision=config.prompt.revision,
        )
    except ValueError as exc:
        raise BuildInfrastructureError(str(exc)) from exc
    prompt_metadata = {
        "profile": config.prompt.profile,
        "template_path": "prompt_template.md",
        "template_sha256": sha256_file(template_path),
        "data_overview_path": "data_overview.json",
        "data_overview_sha256": sha256_file(data_overview_path),
    }
    if config.planner is not None:
        planner_template = run_dir / "planner_template.md"
        prompt_metadata["revision"] = config.prompt.revision
        if planner_template.exists():
            try:
                planning.check_planner_instruction(
                    planner_template.read_text(encoding="utf-8"), config.prompt.revision
                )
            except ValueError as exc:
                raise BuildInfrastructureError(str(exc)) from exc
        else:
            planning.write_text(
                planner_template, planning.planner_instruction(config.prompt.revision)
            )
        if starts_with_analysis:
            root_template = run_dir / planning.ROOT_PLANNER_TEMPLATE
            if not root_template.exists():
                planning.write_text(root_template, planning.ROOT_PLANNER_INSTRUCTION)
            elif (
                root_template.read_text(encoding="utf-8")
                != planning.ROOT_PLANNER_INSTRUCTION
            ):
                raise BuildInfrastructureError(
                    "checkpoint root planner template changed"
                )
    tree = _load_or_initialize(
        run_dir,
        config,
        tree_id,
        schedule,
        prompt_metadata,
    )
    if config.planner is not None:
        try:
            planning.validate_saved_nodes(run_dir, tree)
        except (ValueError, KeyError, OSError, planning.PlanningError) as exc:
            raise BuildInfrastructureError(
                f"invalid planned checkpoint: {exc}"
            ) from exc
    if retry_planner is not None:
        if not any(n["node_id"] == retry_planner for n in tree["nodes"]):
            raise BuildInfrastructureError("retry parent is not an existing node")
        children = [s["node_id"] for s in schedule if s["parent_id"] == retry_planner]
        plan_path = run_dir / "nodes" / retry_planner / "planning/plan.json"
        if (
            not children
            or not plan_path.exists()
            or read_json(plan_path).get("status") != "ERROR"
        ):
            raise BuildInfrastructureError(
                "retry requires an erroneous planning packet"
            )
        if any(n["node_id"] in children for n in tree["nodes"]) or any(
            (run_dir / "nodes" / child / name).exists()
            for child in children
            for name in (
                "generation.json",
                "raw_generation.json",
                "candidate.py",
                "response.md",
            )
        ):
            raise BuildInfrastructureError("cannot replan after creating a child")
    if not any(node["node_id"] == "n000" for node in tree["nodes"]):
        progress("[n000] evaluating Stage 1 baseline")
        _create_root(
            run_dir,
            tree,
            schedule,
            config,
            prompt_metadata,
            evaluator,
        )
    else:
        progress("[n000] checkpoint reused")

    resolved_client = client or create_openai_client(
        config.llm,
        timeout=config.llm.request_timeout,
    )
    resolved_planner_client = (
        (
            client
            or create_openai_client(config.llm, timeout=config.planner.request_timeout)
        )
        if config.planner
        else None
    )
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    order = {node_id: index for index, node_id in enumerate(tree["node_order"])}

    def plan(parent_id):
        progress(f"[{parent_id}] preparing child directions")
        try:
            return planning.ensure_plan(
                run_dir,
                tree,
                config,
                parent_id,
                resolved_planner_client,
                retry=parent_id == retry_planner,
                progress=progress,
            )
        except (planning.PlanningError, ValueError, KeyError, OSError) as exc:
            raise BuildInfrastructureError(str(exc)) from exc

    def generate(specification, parent, packet):
        root_analysis = packet.get("data_analysis") if packet is not None else None
        operator = (
            "draft"
            if root_analysis is not None
            else "improve" if parent["status"] == "PASS" else "debug"
        )
        progress(
            f"[{specification['node_id']}] generating {operator} child of {parent['node_id']}"
        )
        direction = (
            None
            if packet is None
            else packet["directions"][specification["child_index"]]
        )
        return _generate_node(
            run_dir,
            parent,
            specification,
            config,
            data_overview,
            prompt_metadata,
            resolved_client,
            direction,
            response_contract,
            operator,
            root_analysis,
        )

    def evaluate(specification, generation):
        return _evaluate_node(
            run_dir, specification, generation, schedule, config, evaluator
        )

    def record(node):
        nodes[node["node_id"]] = node
        tree["nodes"] = sorted(
            nodes.values(), key=lambda entry: order[entry["node_id"]]
        )
        _save_tree(run_dir, tree)
        progress(f"[{node['node_id']}] {node['status']}")

    pending = []
    for specification in schedule[1:]:
        node_id = specification["node_id"]
        if node_id in nodes:
            progress(f"[{node_id}] checkpoint reused")
        else:
            pending.append(specification)

    if config.llm_workers == config.docker_workers == 1:
        packets = {}
        for specification in pending:
            parent_id = specification["parent_id"]
            if config.planner is not None and parent_id not in packets:
                packets[parent_id] = plan(parent_id)
            generation = generate(
                specification, nodes[parent_id], packets.get(parent_id)
            )
            record(evaluate(specification, generation))
    else:
        progress(
            f"Parallel generation: {config.llm_workers} LLM workers, "
            f"{config.docker_workers} Docker workers"
        )
        with (
            ThreadPoolExecutor(max_workers=config.llm_workers) as llm_pool,
            ThreadPoolExecutor(max_workers=config.docker_workers) as docker_pool,
        ):
            for _, group in groupby(pending, key=lambda spec: spec["depth"]):
                level = list(group)
                parents = {
                    spec["parent_id"]: nodes[spec["parent_id"]] for spec in level
                }
                packets = {}
                if config.planner is not None:
                    # If explicitly requested, recover this packet before other
                    # parents at the same level can block progress again.
                    if retry_planner in parents:
                        packets[retry_planner] = plan(retry_planner)
                    for batch in batched(
                        (
                            parent_id
                            for parent_id in parents
                            if parent_id not in packets
                        ),
                        config.llm_workers,
                    ):
                        futures = {
                            llm_pool.submit(plan, parent_id): parent_id
                            for parent_id in batch
                        }
                        for future in as_completed(futures):
                            packets[futures[future]] = future.result()

                def generate_child(specification):
                    parent_id = specification["parent_id"]
                    return generate(
                        specification, parents[parent_id], packets.get(parent_id)
                    )

                process_level(
                    level,
                    llm_pool=llm_pool,
                    docker_pool=docker_pool,
                    llm_workers=config.llm_workers,
                    docker_workers=config.docker_workers,
                    generate=generate_child,
                    evaluate=evaluate,
                    record=record,
                )

    successful_candidates = sum(
        node["status"] == "PASS" and node["node_id"] != "n000" for node in tree["nodes"]
    )
    tree["pilot_status"] = "PASS" if successful_candidates else "BLOCKED"
    tree["completed_at"] = utc_now()
    if config.planner is not None:
        tree["resources"] = planning.tree_resources(run_dir, tree)
    tree["summary"] = {
        "nodes": len(tree["nodes"]),
        "successful_candidates": successful_candidates,
        "generation_errors": sum(
            node["status"] == "GENERATION_ERROR" for node in tree["nodes"]
        ),
        "execution_errors": sum(
            node["status"] == "EXECUTION_ERROR" for node in tree["nodes"]
        ),
    }
    candidate_validations = [
        read_json(run_dir / "nodes" / node["node_id"] / "validation.json")
        for node in tree["nodes"]
        if node["node_id"] != "n000"
    ]
    vector_hashes = {
        validation["prediction_vector_sha256"]
        for validation in candidate_validations
        if validation.get("prediction_vector_sha256")
    }
    first_level_ids = [
        specification["node_id"]
        for specification in schedule
        if specification["depth"] == 1
    ]
    first_level_vector_hashes = {
        read_json(run_dir / "nodes" / node_id / "validation.json").get(
            "prediction_vector_sha256"
        )
        for node_id in first_level_ids
    }
    first_level_vector_hashes.discard(None)
    candidate_maes = [
        float(validation["mae"])
        for validation in candidate_validations
        if validation.get("mae") is not None
    ]
    best_candidate_mae = min(candidate_maes, default=None)
    baseline_mae = read_json(run_dir / "nodes/n000/validation.json")["mae"]
    ready = (
        len(first_level_vector_hashes) == config.tree.root_width
        and len(vector_hashes) >= config.tree.root_width
        and best_candidate_mae is not None
        and best_candidate_mae < baseline_mae
    )
    tree["readiness"] = {
        "status": "READY" if ready else "NEEDS_REVISION",
        "unique_first_level_prediction_vectors": len(first_level_vector_hashes),
        "unique_candidate_prediction_vectors": len(vector_hashes),
        "best_candidate_mae": best_candidate_mae,
        "baseline_mae": baseline_mae,
        "beats_baseline": (
            best_candidate_mae is not None and best_candidate_mae < baseline_mae
        ),
    }
    _save_tree(run_dir, tree)
    return tree, run_dir


def build_pilot(
    config: Stage2Config,
    *,
    tree_id: str,
    artifact_root: str | Path = ROOT / "artifacts/stage2/runs",
    client: Any | None = None,
    evaluator: Callable[..., tuple[dict, Path]] = evaluate_validation,
    progress: Callable[[str], None] = print,
) -> tuple[dict[str, Any], Path]:
    """Backward-compatible wrapper for existing pilot callers."""

    return build_tree(
        config,
        tree_id=tree_id,
        artifact_root=artifact_root,
        client=client,
        evaluator=evaluator,
        progress=progress,
    )
