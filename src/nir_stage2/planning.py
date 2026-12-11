"""One durable direction packet per parent, created before any sibling result."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import (
    CONTROL_CASE_REVISIONS,
    ROOT_ANALYSIS_REVISION,
    ExpertPlannerSettings,
    PlannerSettings,
)
from .planner_expert import (
    PacketFormatError,
    diagnostic_prompt,
    repair_diagnostic,
    repair_prompt,
    stagnation_context,
)
from .planner_prompts import (
    PLANNER_INSTRUCTIONS,
    ROOT_PLANNER_INSTRUCTION,
    SUPPORTED_PLANNER_INSTRUCTIONS,
    build_planner_prompt,
    build_root_planner_prompt,
)
from .prompts import CONTROL_CASES
from .resources import RequestUsage, resource_groups
from .tree import (
    atomic_write_json,
    read_json,
    sha256_bytes,
    sha256_file,
    _reject_test_metrics,
)

PROFILE = "era-v3-planned"
ROOT_PLANNER_TEMPLATE = "root_planner_template.md"
FIELDS = {"title", "hypothesis", "rationale", "implementation_instructions"}


class PlanningError(RuntimeError):
    """Planning stopped before a code candidate was requested."""


def canonical_hash(value) -> str:
    return sha256_bytes(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _validate_control_check(check, cases, field):
    if not isinstance(check, dict) or set(check) != {
        "case_id",
        "observation_dates",
        "expected",
    }:
        raise PacketFormatError(
            "invalid direction check fields",
            field=field,
            expected_fields=["case_id", "observation_dates", "expected"],
        )
    case_id = check["case_id"]
    if not isinstance(case_id, str) or case_id not in cases:
        raise PacketFormatError(
            "unknown forecast check case",
            field=f"{field}.case_id",
            allowed_cases=sorted(cases),
        )
    dates = check["observation_dates"]
    case = cases[case_id]
    available = {row["date"] for row in case["recent_rows"] + case["calendar_rows"]}
    date_field = f"{field}.observation_dates"
    if (
        not isinstance(dates, list)
        or not 1 <= len(dates) <= 3
        or any(not isinstance(d, str) for d in dates)
    ):
        raise PacketFormatError(
            "check requires one to three observation dates",
            field=date_field,
            case_id=case_id,
            allowed_dates=sorted(available),
        )
    if len(set(dates)) != len(dates) or not set(dates) <= available:
        raise PacketFormatError(
            "check must reference distinct observation dates shown in the released case",
            field=date_field,
            case_id=case_id,
            allowed_dates=sorted(available),
        )
    expected = check["expected"]
    if not isinstance(expected, str) or not expected.strip() or len(expected) > 400:
        raise PacketFormatError(
            "invalid check expectation", field=f"{field}.expected", max_characters=400
        )


def parse_directions(
    content: str | None, *, count: int, parent_id: str, cases: dict | None = None
) -> list[dict]:
    return _parse_plan_response(content, count=count, parent_id=parent_id, cases=cases)[
        "directions"
    ]


def _parse_plan_response(content, *, count, parent_id, cases, root_analysis=False):
    if not content or not content.strip():
        raise ValueError(
            "reasoning_budget_exhausted: planner returned no final content"
        )
    # Accept only one complete outer JSON fence; never extract an arbitrary
    # JSON fragment from prose or from several competing blocks.
    fenced = re.fullmatch(
        r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*",
        content,
        re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        content = fenced[1]

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PacketFormatError("duplicate JSON key", field=key)
            result[key] = value
        return result

    payload = json.loads(content, object_pairs_hook=unique_object)
    expected_fields = (
        {"data_analysis", "directions"} if root_analysis else {"directions"}
    )
    if not isinstance(payload, dict) or set(payload) != expected_fields:
        if root_analysis:
            message = "initial planner must return data_analysis and directions"
        else:
            message = "planner must return a directions object"
        raise PacketFormatError(
            message, field="$", expected_fields=sorted(expected_fields)
        )
    parsed = {}
    if root_analysis:
        summary = payload["data_analysis"]
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 1000:
            raise PacketFormatError(
                "invalid initial data analysis",
                field="data_analysis",
                max_characters=1000,
                actual_characters=len(summary) if isinstance(summary, str) else None,
                instruction="Write a nonempty analysis of roughly 600 to 800 characters.",
            )
        parsed["data_analysis"] = summary.strip()
    items = payload["directions"]
    if not isinstance(items, list) or len(items) != count:
        raise PacketFormatError(
            f"planner must return exactly {count} directions",
            field="directions",
            expected_count=count,
        )
    directions, seen = [], set()
    fields = FIELDS | {"check"} if cases is not None else FIELDS
    for index, item in enumerate(items):
        field = f"directions[{index}]"
        if not isinstance(item, dict) or set(item) != fields:
            raise PacketFormatError(
                "invalid direction fields", field=field, expected_fields=sorted(fields)
            )
        for key in sorted(FIELDS):
            value = item[key]
            max_characters = 120 if key == "title" else 3000
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > max_characters
            ):
                raise PacketFormatError(
                    f"invalid direction {key}",
                    field=f"{field}.{key}",
                    max_characters=max_characters,
                )
        normalized = tuple(
            " ".join(item[k].casefold().split())
            for k in ("hypothesis", "implementation_instructions")
        )
        if normalized in seen:
            raise PacketFormatError("duplicate planner directions", field=field)
        seen.add(normalized)
        direction = {
            "direction_id": f"{parent_id}-d{index:03d}",
            **{key: item[key].strip() for key in sorted(FIELDS)},
        }
        if cases is not None:
            _validate_control_check(item["check"], cases, f"{field}.check")
            direction["check"] = item["check"]
        directions.append(direction)
    parsed["directions"] = directions
    return parsed


def _parse_plan_fields(content, *, count, parent_id, cases, root_analysis):
    kwargs = {"count": count, "parent_id": parent_id, "cases": cases}
    if root_analysis:
        return _parse_plan_response(content, root_analysis=True, **kwargs)
    return {"directions": parse_directions(content, **kwargs)}


def planner_instruction(revision: str) -> str:
    return PLANNER_INSTRUCTIONS[revision]


def check_planner_instruction(instruction: str, revision: str) -> None:
    supported = (
        {planner_instruction(revision)}
        if revision != "current"
        else SUPPORTED_PLANNER_INSTRUCTIONS
    )
    if instruction not in supported:
        raise ValueError("planner template does not match prompt revision")


def planner_protocol(config) -> dict:
    if config.planner is None:
        raise PlanningError("planned profile requires planner settings")
    protocol = {
        "profile": PROFILE,
        "settings": asdict(config.planner),
        "provider": config.llm.provider,
        "model": config.llm.llm_model,
        "reasoning_api": config.llm.reasoning_api,
        "transport_attempts": config.tree.transport_attempts,
        "template_path": "planner_template.md",
        "template_sha256": sha256_bytes(
            planner_instruction(config.prompt.revision).encode()
        ),
    }
    if config.prompt.revision == ROOT_ANALYSIS_REVISION:
        protocol["root_template_sha256"] = sha256_bytes(
            ROOT_PLANNER_INSTRUCTION.encode()
        )
    if config.planner_expert is not None:
        protocol["expert"] = config.planner_expert.protocol_fields()
    return protocol


def _uses_root_analysis(tree, parent_id):
    return (
        tree.get("prompt", {}).get("revision") == ROOT_ANALYSIS_REVISION
        and parent_id == tree["root_id"]
    )


def history_for_parent(directory: Path, tree: dict, parent_id: str) -> list[dict]:
    settings = PlannerSettings(**tree["planning"]["settings"])
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    history = []
    current = parent_id
    while current is not None and len(history) < settings.history_max_nodes:
        node = nodes[current]
        node_dir = directory / "nodes" / current
        generation = read_json(node_dir / "generation.json")
        validation = read_json(node_dir / "validation.json")
        assigned = generation.get("direction", {})
        parts = [
            x
            for x in (
                assigned.get("hypothesis"),
                generation.get("plan"),
                "Stage 1 persistence baseline" if node["parent_id"] is None else None,
            )
            if x
        ]
        share = max(
            1,
            (settings.history_entry_max_chars - 3 * max(0, len(parts) - 1))
            // max(1, len(parts)),
        )
        summary = " | ".join(x[:share] for x in parts)
        history.append(
            {
                "node_id": current,
                "status": node["status"],
                "mae": validation.get("mae"),
                "summary": summary[: settings.history_entry_max_chars],
            }
        )
        current = node["parent_id"]
    return list(reversed(history))


def _direction_count(tree, parent_id):
    limits = tree["limits"]
    if parent_id == tree["root_id"] and "root_branch_factor" in limits:
        return limits["root_branch_factor"]
    return limits["branch_factor"]


def planner_prompt(directory: Path, tree: dict, parent_id: str) -> str:
    overview = read_json(directory / "data_overview.json")
    count = _direction_count(tree, parent_id)
    if _uses_root_analysis(tree, parent_id):
        return build_root_planner_prompt(
            overview=overview,
            count=count,
            instruction=(directory / ROOT_PLANNER_TEMPLATE).read_text(encoding="utf-8"),
        )
    node_dir = directory / "nodes" / parent_id
    node = next(n for n in tree["nodes"] if n["node_id"] == parent_id)
    return build_planner_prompt(
        overview=overview,
        parent_code=(
            (node_dir / "candidate.py").read_text(encoding="utf-8")
            if node["status"] != "GENERATION_ERROR"
            else ""
        ),
        parent_response=(node_dir / "response.md").read_text(encoding="utf-8"),
        validation=read_json(node_dir / "validation.json"),
        history=history_for_parent(directory, tree, parent_id),
        count=count,
        instruction=(directory / "planner_template.md").read_text(encoding="utf-8"),
    )


def _check_cases(directory, tree):
    if tree.get("prompt", {}).get("revision") in CONTROL_CASE_REVISIONS:
        return read_json(directory / "data_overview.json")[CONTROL_CASES]
    return None


def ensure_plan(
    directory: Path,
    tree: dict,
    config,
    parent_id: str,
    client,
    *,
    retry=False,
    progress=print,
) -> dict:
    plan_dir = directory / "nodes" / parent_id / "planning"
    plan_path = plan_dir / "plan.json"
    prompt = planner_prompt(directory, tree, parent_id)
    check_cases = _check_cases(directory, tree)
    root_analysis = _uses_root_analysis(tree, parent_id)
    context_hash = sha256_bytes(prompt.encode())
    protocol_hash = canonical_hash(tree["planning"])
    packet = (
        read_json(plan_path)
        if plan_path.exists()
        else {
            "parent_id": parent_id,
            "context_sha256": context_hash,
            "protocol_sha256": protocol_hash,
            "status": "RUNNING",
            "directions": [],
            "attempts": [],
        }
    )
    if (
        packet.get("context_sha256") != context_hash
        or packet.get("protocol_sha256") != protocol_hash
    ):
        raise PlanningError(f"planner checkpoint changed for {parent_id}")
    if packet["status"] == "PASS":
        validate_packet(directory, tree, parent_id)
        return packet
    if config.planner_expert is not None:
        return _ensure_expert_plan(
            directory,
            tree,
            parent_id,
            plan_path,
            packet,
            prompt,
            config,
            client,
            check_cases,
            root_analysis,
            retry,
            progress,
        )
    retry_reason = None
    if packet["status"] == "ERROR" and not retry:
        if reparse_saved_plan(
            plan_path,
            packet,
            count=_direction_count(tree, parent_id),
            cases=check_cases,
            root_analysis=root_analysis,
        ):
            validate_packet(directory, tree, parent_id)
            return packet
        if len(packet["attempts"]) == 1:
            _, result = _read_saved_attempt(plan_path, packet)
            retry_reason = _automatic_retry_reason(result)
        if retry_reason is None:
            raise PlanningError(
                f"planner failed for {parent_id}; use --retry-planner {parent_id}"
            )

    while True:
        if packet["status"] in {"ERROR", "TRANSPORT_ERROR"} or not packet["attempts"]:
            entry = {
                "directory": f"attempts/{len(packet['attempts']) + 1:04d}",
                "response_format": {"type": "json_object"},
            }
            if retry_reason is not None:
                entry["response_format"] = packet["attempts"][-1].get("response_format")
                entry["retry_reason"] = retry_reason
            packet["attempts"].append(entry)
        if retry_reason is not None:
            progress(f"[{parent_id}] planner {retry_reason}, retrying once")

        result = _run_planner_attempt(
            plan_path,
            packet,
            prompt,
            config,
            client,
            check_cases,
            count=_direction_count(tree, parent_id),
            root_analysis=root_analysis,
        )
        if packet["status"] == "PASS":
            return packet
        retry_reason = (
            _automatic_retry_reason(result) if len(packet["attempts"]) == 1 else None
        )
        if retry_reason is None:
            raise PlanningError(
                f"invalid planner response for {parent_id} "
                f"({result['error_category']}: {result['message']}); "
                f"use --retry-planner {parent_id}"
            )


def _automatic_retry_reason(result: dict) -> str | None:
    if result.get("status") != "ERROR":
        return None
    if result.get("finish_reason") == "length":
        return "output_truncated"
    if (
        result.get("finish_reason") in (None, "stop")
        and result.get("error_category") == "response_format"
    ):
        return "response_format"
    return None


def _expert_route(stagnation, history, *, retry_invalid_packet=False, manual=False):
    """Choose one logical attempt from the saved model outcomes."""
    if not history:
        if stagnation:
            return "expert", "stagnation", stagnation
        return "primary", "initial", None

    entry, result = history[-1]
    if result["status"] == "PASS":
        return None
    if manual:
        if (
            result["status"] == "ERROR"
            or entry["role"] == "expert"
            or result.get("error_category") == "api"
        ):
            return "primary", "manual", None
        return None
    if result["status"] == "TRANSPORT_ERROR":
        if entry["role"] == "primary" and result["error_category"] == "transport":
            return "primary", "transport_retry", None
        return None
    if entry["role"] == "expert":
        if retry_invalid_packet and entry["trigger"] != "expert_retry":
            diagnostic = result.get("repair_diagnostic")
            if diagnostic is not None:
                return "expert", "expert_retry", diagnostic
        if any(saved["trigger"] == "stagnation" for saved, _ in history):
            return "primary", "after_expert", None
        return None
    if any(saved["trigger"] == "manual" for saved, _ in history):
        return None

    reason = _automatic_retry_reason(result)
    if reason and all(saved["trigger"] != "primary_retry" for saved, _ in history):
        return "primary", "primary_retry", {"reason": reason}
    if reason is None and (
        result.get("error_category") == "reasoning_budget_exhausted"
        and result.get("finish_reason") in (None, "stop")
    ):
        reason = "reasoning_budget_exhausted"
    if reason and all(saved["role"] != "expert" for saved, _ in history):
        return (
            "expert",
            "planning_failure",
            {
                "reason": reason,
                "message": result["message"],
            },
        )
    return None


def _expert_entry(protocol, stagnation, history, *, manual=False):
    expert = ExpertPlannerSettings(**protocol["expert"])
    route = _expert_route(
        stagnation,
        history,
        retry_invalid_packet=expert.retry_invalid_packet,
        manual=manual,
    )
    if route is None:
        return None
    role, trigger, diagnostic = route
    settings = protocol["settings"]
    model = protocol["model"]
    if role == "expert":
        settings = {
            "max_tokens": expert.token_limit(
                diagnostic if trigger == "expert_retry" else None
            ),
            "temperature": expert.temperature if expert.send_temperature else None,
            "reasoning_effort": expert.reasoning_effort,
        }
        model = (
            expert.routed_model if protocol["provider"] == "routerai" else expert.model
        )
    entry = {
        "directory": f"attempts/{len(history) + 1:04d}",
        "role": role,
        "trigger": trigger,
        "response_format": {"type": "json_object"},
        "request": {
            "model": model,
            "provider": protocol["provider"],
            "max_tokens": settings["max_tokens"],
            "temperature": settings["temperature"],
            "reasoning_effort": settings["reasoning_effort"],
            "reasoning_api": protocol["reasoning_api"],
            "request_timeout": protocol["settings"]["request_timeout"],
        },
    }
    if diagnostic is not None:
        entry["diagnostic"] = diagnostic
    return entry


def _check_expert_entry(entry, expected, prompt, plan_path, history):
    saved = {k: v for k, v in entry.items() if not k.endswith("_sha256")}
    if saved != expected:
        raise ValueError("invalid expert-planner attempt provenance")
    if entry["trigger"] == "expert_retry":
        previous = plan_path.parent / history[-1][0]["directory"] / "response.md"
        return repair_prompt(
            prompt, entry["diagnostic"], previous.read_text(encoding="utf-8")
        )
    if entry["role"] == "expert":
        return diagnostic_prompt(prompt, entry["diagnostic"])
    return prompt


def _check_expert_result(entry, result):
    if result.get("request") != entry["request"]:
        raise ValueError("expert-planner request metadata mismatch")
    cost = result.get("cost_rub")
    if cost is not None and (
        type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0
    ):
        raise ValueError("invalid expert-planner request cost")


def _ensure_expert_plan(
    directory,
    tree,
    parent_id,
    plan_path,
    packet,
    prompt,
    config,
    client,
    check_cases,
    root_analysis,
    retry,
    progress,
):
    protocol = tree["planning"]
    stagnation = stagnation_context(directory, tree, parent_id)
    attempts = packet["attempts"]
    pending = attempts[-1] if attempts and packet["status"] == "RUNNING" else None
    history = []
    for index, entry in enumerate(attempts[:-1] if pending else attempts, 1):
        attempt, result = _read_attempt(plan_path, entry, index)
        expected = _expert_entry(
            protocol, stagnation, history, manual=entry.get("trigger") == "manual"
        )
        if (attempt / "prompt.md").read_text(encoding="utf-8") != _check_expert_entry(
            entry, expected, prompt, plan_path, history
        ):
            raise PlanningError("expert-planner checkpoint prompt changed")
        _check_expert_result(entry, result)
        history.append((entry, result))

    while True:
        manual = pending.get("trigger") == "manual" if pending else retry
        expected = _expert_entry(protocol, stagnation, history, manual=manual)
        if expected is None:
            _, last_result = history[-1]
            raise PlanningError(
                f"planner failed for {parent_id} ({last_result['error_category']}); "
                f"use --retry-planner {parent_id}"
            )
        entry = pending if pending else expected
        actual_prompt = _check_expert_entry(entry, expected, prompt, plan_path, history)
        if pending is None:
            attempts.append(entry)
        detail = entry.get("diagnostic", {}).get("reason", entry["trigger"])
        progress(f"[{parent_id}] {entry['role']} planner: {detail}")
        result = _run_planner_attempt(
            plan_path,
            packet,
            actual_prompt,
            config,
            client,
            check_cases,
            count=_direction_count(tree, parent_id),
            root_analysis=root_analysis,
        )
        if packet["status"] == "PASS":
            validate_packet(directory, tree, parent_id)
            return packet
        history.append((entry, result))
        pending = None
        retry = False


def _run_planner_attempt(
    plan_path: Path,
    packet: dict,
    prompt: str,
    config,
    client,
    check_cases=None,
    *,
    count,
    root_analysis=False,
) -> dict:
    from .generator import (
        APIRequestError,
        RawGeneration,
        TransportExhaustedError,
        request_generation,
    )

    parent_id = packet["parent_id"]
    packet["status"] = "RUNNING"
    atomic_write_json(plan_path, packet)
    entry = packet["attempts"][-1]
    attempt_dir = plan_path.parent / entry["directory"]
    write_text(attempt_dir / "prompt.md", prompt)
    raw_path = attempt_dir / "raw_generation.json"
    llm = replace(
        config.llm,
        aide_max_tokens=config.planner.max_tokens,
        temperature=config.planner.temperature,
        reasoning_effort=config.planner.reasoning_effort,
        request_timeout=config.planner.request_timeout,
    )
    request = entry.get("request")
    request_options = {}
    if request is not None:
        temperature = request["temperature"]
        if temperature is None:
            request_options["send_temperature"] = False
        llm = replace(
            llm,
            llm_model=request["model"],
            aide_max_tokens=request["max_tokens"],
            temperature=llm.temperature if temperature is None else temperature,
            reasoning_effort=request["reasoning_effort"],
        )
    if raw_path.exists():
        raw = RawGeneration(**read_json(raw_path))
    else:
        started = time.monotonic()
        try:
            raw = request_generation(
                client,
                llm,
                prompt,
                attempts=config.tree.transport_attempts,
                response_format=entry.get("response_format"),
                **request_options,
            )
        except (TransportExhaustedError, APIRequestError) as exc:
            # HTTP attempts without a model response have no reliable token usage.
            write_text(attempt_dir / "response.md", "")
            failure = {
                "status": "TRANSPORT_ERROR",
                "error_type": type(exc).__name__,
                "error_category": (
                    "transport" if isinstance(exc, TransportExhaustedError) else "api"
                ),
                "request_seconds": time.monotonic() - started,
                "input_tokens": None,
                "output_tokens": None,
                "reasoning_tokens": None,
                "cost_rub": None,
                "response_format": entry.get("response_format"),
            }
            if request is not None:
                failure["request"] = request
            atomic_write_json(attempt_dir / "result.json", failure)
            packet["status"] = (
                "TRANSPORT_ERROR"
                if isinstance(exc, TransportExhaustedError)
                and entry.get("role") != "expert"
                else "ERROR"
            )
            _save_attempt(plan_path, packet, attempt_dir)
            raise PlanningError(
                f"planner API failure for {parent_id}: {type(exc).__name__}"
            ) from exc
        atomic_write_json(raw_path, asdict(raw))
    write_text(attempt_dir / "response.md", raw.response or "")
    result = {
        key: getattr(raw, key)
        for key in (
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "request_seconds",
            "finish_reason",
            "response_model",
            "cost_rub",
        )
    }
    result["response_format"] = entry.get("response_format")
    if request is not None:
        result["request"] = request
    try:
        if raw.finish_reason not in (None, "stop"):
            raise ValueError("planner response did not finish normally")
        fields = _parse_plan_fields(
            raw.response,
            count=count,
            parent_id=parent_id,
            cases=check_cases,
            root_analysis=root_analysis,
        )
    except ValueError as exc:
        if not raw.response or not raw.response.strip():
            category = "reasoning_budget_exhausted"
        elif raw.finish_reason == "length":
            category = "output_truncated"
        elif raw.finish_reason not in (None, "stop"):
            category = "incomplete_response"
        else:
            category = "response_format"
        result.update(
            status="ERROR",
            error_type=(
                "ValueError"
                if isinstance(exc, PacketFormatError)
                else type(exc).__name__
            ),
            error_category=category,
            message=str(exc),
        )
        if entry.get("role") == "expert" and config.planner_expert.retry_invalid_packet:
            diagnostic = repair_diagnostic(raw.response, raw.finish_reason, exc)
            if diagnostic is not None:
                result["repair_diagnostic"] = diagnostic
        packet.update(status="ERROR", directions=[])
    else:
        result["status"] = "PASS"
        packet.update(status="PASS", **fields)
    atomic_write_json(attempt_dir / "result.json", result)
    _save_attempt(plan_path, packet, attempt_dir)
    return result


def _save_attempt(plan_path, packet, attempt_dir):
    packet["attempts"][-1].update(
        {
            f"{name}_sha256": sha256_file(attempt_dir / filename)
            for name, filename in (
                ("prompt", "prompt.md"),
                ("response", "response.md"),
                ("result", "result.json"),
            )
        }
    )
    atomic_write_json(plan_path, packet)


def _read_saved_attempt(plan_path: Path, packet: dict) -> tuple[Path, dict]:
    entry = packet["attempts"][-1]
    return _read_attempt(plan_path, entry, len(packet["attempts"]))


def _read_attempt(plan_path, entry, index):
    if entry.get("directory") != f"attempts/{index:04d}":
        raise PlanningError("invalid saved planner attempt path")
    attempt = plan_path.parent / entry["directory"]
    for name, filename in (
        ("prompt", "prompt.md"),
        ("response", "response.md"),
        ("result", "result.json"),
    ):
        if sha256_file(attempt / filename) != entry.get(f"{name}_sha256"):
            raise PlanningError(f"saved planning {name} checksum mismatch")
    return attempt, read_json(attempt / "result.json")


def reparse_saved_plan(
    plan_path: Path,
    packet: dict,
    *,
    count: int,
    cases: dict | None = None,
    root_analysis: bool = False,
) -> bool:
    """Recover a format-only failure locally, retaining the original validation.

    No response is replaced, no model request is made and no new paid attempt
    is added. Unrecoverable answers are handled by the normal retry policy.
    """
    if not packet.get("attempts"):
        return False
    attempt, result = _read_saved_attempt(plan_path, packet)
    if result.get("error_category") != "response_format" or result.get(
        "finish_reason"
    ) not in (None, "stop"):
        return False
    try:
        fields = _parse_plan_fields(
            (attempt / "response.md").read_text(encoding="utf-8"),
            count=count,
            parent_id=packet["parent_id"],
            cases=cases,
            root_analysis=root_analysis,
        )
    except ValueError:
        return False
    previous = {
        key: result[key]
        for key in ("status", "error_type", "error_category", "message")
        if key in result
    }
    result.setdefault("validation_history", []).append(previous)
    result.update(status="PASS", local_reparse=True)
    for key in ("error_type", "error_category", "message"):
        result.pop(key, None)
    atomic_write_json(attempt / "result.json", result)
    packet.update(status="PASS", **fields)
    _save_attempt(plan_path, packet, attempt)
    return True


def packet_usage(directory, parent_id):
    plan_dir = directory / "nodes" / parent_id / "planning"
    packet = read_json(plan_dir / "plan.json")
    return tuple(
        RequestUsage.from_record(read_json(plan_dir / a["directory"] / "result.json"))
        for a in packet["attempts"]
    )


def validate_packet(directory: Path, tree: dict, parent_id: str) -> dict:
    plan_dir = directory / "nodes" / parent_id / "planning"
    packet = read_json(plan_dir / "plan.json")
    _reject_test_metrics(packet, plan_dir / "plan.json")
    expected_prompt = planner_prompt(directory, tree, parent_id)
    if (
        packet.get("parent_id") != parent_id
        or packet.get("status") != "PASS"
        or packet.get("context_sha256") != sha256_bytes(expected_prompt.encode())
        or packet.get("protocol_sha256") != canonical_hash(tree["planning"])
    ):
        raise ValueError(f"invalid planning context for {parent_id}")
    attempts = packet.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("missing planning attempts")
    protocol = tree["planning"]
    expert = "expert" in protocol
    stagnation = stagnation_context(directory, tree, parent_id) if expert else None
    history = []
    final = None
    for index, entry in enumerate(attempts, 1):
        attempt_prompt = expected_prompt
        if expert:
            expected = _expert_entry(
                protocol, stagnation, history, manual=entry.get("trigger") == "manual"
            )
            attempt_prompt = _check_expert_entry(
                entry, expected, expected_prompt, plan_dir / "plan.json", history
            )
        if "retry_reason" in entry and (
            index != 2
            or entry["retry_reason"] not in {"output_truncated", "response_format"}
            or entry["retry_reason"] != _automatic_retry_reason(final)
            or entry.get("response_format") != attempts[0].get("response_format")
        ):
            raise ValueError("invalid automatic planner retry provenance")
        if entry.get("directory") != f"attempts/{index:04d}":
            raise ValueError("invalid planning attempt path")
        attempt = plan_dir / entry["directory"]
        for name, filename in (
            ("prompt", "prompt.md"),
            ("response", "response.md"),
            ("result", "result.json"),
        ):
            if sha256_file(attempt / filename) != entry.get(f"{name}_sha256"):
                raise ValueError(f"planning {name} checksum mismatch")
        if (attempt / "prompt.md").read_text(encoding="utf-8") != attempt_prompt:
            raise ValueError("planning prompt changed between attempts")
        final = read_json(attempt / "result.json")
        if expert:
            _check_expert_result(entry, final)
            history.append((entry, final))
        response_format = entry.get("response_format")
        if response_format not in (None, {"type": "json_object"}):
            raise ValueError("unsupported saved planner response format")
        if final.get("response_format") != response_format:
            raise ValueError("planner request format metadata mismatch")
        _reject_test_metrics(final, attempt / "result.json")
        RequestUsage.from_record(final)
        if index < len(attempts) and final.get("status") not in {
            "ERROR",
            "TRANSPORT_ERROR",
        }:
            raise ValueError("a successful packet was replanned")
    if final.get("status") != "PASS":
        raise ValueError("last planning attempt is not successful")
    if final.get("finish_reason") not in (None, "stop"):
        raise ValueError("last planning response is incomplete")
    fields = _parse_plan_fields(
        (attempt / "response.md").read_text(encoding="utf-8"),
        count=_direction_count(tree, parent_id),
        parent_id=parent_id,
        cases=_check_cases(directory, tree),
        root_analysis=_uses_root_analysis(tree, parent_id),
    )
    if fields["directions"] != packet.get("directions"):
        raise ValueError("directions do not match saved planner response")
    if fields.get("data_analysis") != packet.get("data_analysis"):
        raise ValueError("data analysis does not match saved planner response")
    return packet


def tree_resources(directory: Path, tree: dict) -> dict:
    planning, generation = [], []
    for node in tree["nodes"]:
        if node["children"]:
            planning.extend(packet_usage(directory, node["node_id"]))
        if node["parent_id"] is not None:
            generation.append(
                RequestUsage.from_record(
                    read_json(directory / "nodes" / node["node_id"] / "generation.json")
                )
            )
    return resource_groups(planning, generation)


def validate_planning_tree(directory: Path, tree: dict):
    metadata = tree.get("planning", {})
    if (
        metadata.get("profile") != PROFILE
        or tree["generator"].get("prompt_profile") != PROFILE
    ):
        raise ValueError("missing planned generation metadata")
    PlannerSettings(**metadata["settings"])
    if (
        metadata.get("provider") != tree["generator"]["provider"]
        or metadata.get("model") != tree["generator"]["model"]
        or metadata.get("reasoning_api") != tree["generator"]["reasoning_api"]
        or metadata.get("transport_attempts") != tree["generator"]["transport_attempts"]
    ):
        raise ValueError("planner generator provenance mismatch")
    if metadata.get("template_path") != "planner_template.md" or sha256_file(
        directory / "planner_template.md"
    ) != metadata.get("template_sha256"):
        raise ValueError("planner template checksum mismatch")
    revision = tree["prompt"].get("revision", "current")
    if "expert" in metadata:
        if revision != ROOT_ANALYSIS_REVISION or metadata["provider"] not in (
            "routerai",
            "litellm",
        ):
            raise ValueError("unexpected expert-planner settings")
        expert = ExpertPlannerSettings(**metadata["expert"])
        if (metadata["provider"] == "routerai") != (expert.endpoint is not None):
            raise ValueError("expert endpoint does not match provider")
    check_planner_instruction(
        (directory / "planner_template.md").read_text(encoding="utf-8"), revision
    )
    if revision == ROOT_ANALYSIS_REVISION and (
        metadata.get("root_template_sha256")
        != sha256_file(directory / ROOT_PLANNER_TEMPLATE)
        or metadata["root_template_sha256"]
        != sha256_bytes(ROOT_PLANNER_INSTRUCTION.encode())
    ):
        raise ValueError("root planner template checksum mismatch")
    packets = {}
    for node in tree["nodes"]:
        if node["children"]:
            packets[node["node_id"]] = validate_packet(directory, tree, node["node_id"])
    for node in tree["nodes"]:
        if node["parent_id"] is None:
            continue
        parent_id = node["parent_id"]
        direction = packets[parent_id]["directions"][node["child_index"]]
        generation = read_json(
            directory / "nodes" / node["node_id"] / "generation.json"
        )
        expected = direction_reference(directory, parent_id, direction)
        if any(generation.get(k) != v for k, v in expected.items()):
            raise ValueError(f"child direction mismatch for {node['node_id']}")
        parent = next(n for n in tree["nodes"] if n["node_id"] == parent_id)
        from .prompts import build_prompt, response_contract_for_template

        parent_dir = directory / "nodes" / parent_id
        validation = read_json(parent_dir / "validation.json")
        root_analysis = packets[parent_id].get("data_analysis")
        operator = (
            "draft"
            if root_analysis is not None
            else ("improve" if parent["status"] == "PASS" else "debug")
        )
        if revision == ROOT_ANALYSIS_REVISION and (
            generation.get("operator") != operator or node.get("operator") != operator
        ):
            raise ValueError(f"invalid candidate operator for {node['node_id']}")
        prompt = build_prompt(
            profile=PROFILE,
            operator=operator,
            parent_code=(
                (parent_dir / "candidate.py").read_text(encoding="utf-8")
                if parent["status"] != "GENERATION_ERROR"
                else ""
            ),
            parent_response=(parent_dir / "response.md").read_text(encoding="utf-8"),
            sample_id=node["node_id"],
            data_overview=read_json(directory / "data_overview.json"),
            parent_validation=validation,
            error_messages=validation.get("error_messages", []),
            direction=direction,
            root_analysis=root_analysis,
            response_contract=response_contract_for_template(
                (directory / "prompt_template.md").read_text(encoding="utf-8"),
                profile=PROFILE,
                revision=revision,
                data_overview=read_json(directory / "data_overview.json"),
            ),
        )
        if (directory / "nodes" / node["node_id"] / "prompt.md").read_text(
            encoding="utf-8"
        ) != prompt:
            raise ValueError("candidate prompt does not match assigned direction")
    saved_resources = tree.get("resources")
    resources = tree_resources(directory, tree)
    if (
        isinstance(saved_resources, dict)
        and isinstance(saved_resources.get("total"), dict)
        and "cost_rub" not in saved_resources["total"]
    ):
        # Older frozen trees summarized tokens and time without ruble totals.
        for group in resources.values():
            for key in ("known_cost_rub", "cost_rub_coverage", "cost_rub"):
                group.pop(key)
    if saved_resources != resources:
        raise ValueError("tree resource totals mismatch")


def direction_reference(directory, parent_id, direction):
    return {
        "direction": direction,
        "direction_sha256": canonical_hash(direction),
        "planning_parent_id": parent_id,
        "planning_sha256": sha256_file(
            directory / "nodes" / parent_id / "planning/plan.json"
        ),
    }


def validate_saved_nodes(directory: Path, tree: dict):
    """Check completed checkpoint content before any new model request."""
    for node in tree["nodes"]:
        node_dir = directory / "nodes" / node["node_id"]
        generation = read_json(node_dir / "generation.json")
        for field, filename in (
            ("prompt_sha256", "prompt.md"),
            ("response_sha256", "response.md"),
            ("code_sha256", "candidate.py"),
        ):
            if generation.get(field) != sha256_file(node_dir / filename):
                raise PlanningError(
                    f"checkpoint checksum mismatch for {node['node_id']}"
                )
        if node["parent_id"] is not None:
            parent_id = node["parent_id"]
            packet = validate_packet(directory, tree, parent_id)
            direction = packet["directions"][node["child_index"]]
            if any(
                generation.get(k) != v
                for k, v in direction_reference(directory, parent_id, direction).items()
            ):
                raise PlanningError(
                    f"checkpoint direction mismatch for {node['node_id']}"
                )
