"""Paired replay of the four fixed contexts for the expert planner pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from nir_stage0.llm_client import ReasoningBudgetExhaustedError, create_openai_client
from nir_stage1.evaluate import evaluate_validation
from nir_stage1.prepare import ROOT, load_verified_dataset

from . import planning
from .config import ExpertPlannerSettings, ROOT_ANALYSIS_REVISION, load_stage2_config
from .generator import (
    APIRequestError,
    GenerationFormatError,
    RawGeneration,
    TransportExhaustedError,
    parse_raw_generation,
    request_generation,
)
from .pipeline import _lock_run
from .planner_expert import diagnostic_prompt, stagnation_context
from .planner_prompts import (
    ROOT_PLANNER_INSTRUCTION,
    build_planner_prompt,
    build_root_planner_prompt,
)
from .prompts import (
    CONTROL_CASES,
    RESPONSE_CONTRACTS,
    build_data_overview,
    build_prompt,
)
from .tree import (
    _scan_secrets,
    atomic_write_json,
    compact_validation,
    read_json,
    sha256_bytes,
    sha256_file,
    validate_tree,
)

RUNS = ROOT / "artifacts/stage2/runs"
HISTORICAL = ROOT / "data/stage2/trees/routerai-qwen38-planned-002"
CASES = {
    "root-format": (RUNS / "routerai-qwen38-root-analysis-001", "n000", True),
    "truncated": (HISTORICAL, "n022", True),
    "repeated-vector": (RUNS / "routerai-qwen38-root-analysis-mini-001", "n004", False),
    "mae-stagnation": (HISTORICAL, "n021", False),
}
EXPERT = ExpertPlannerSettings("deepseek/deepseek-v4.1-flash-1017", "pareto-inference")
CONTROL = ExpertPlannerSettings("qwen/qwen3.8-27b", "streamlake")
ARMS = {"qwen": CONTROL, "deepseek": EXPERT}


def _read_context(directory, tree, node_id):
    root = node_id == tree["root_id"]
    node_dir = directory / "nodes" / node_id
    status = next(n["status"] for n in tree["nodes"] if n["node_id"] == node_id)
    return {
        "root": root,
        "code": (
            (node_dir / "candidate.py").read_text(encoding="utf-8")
            if status != "GENERATION_ERROR"
            else ""
        ),
        "response": (node_dir / "response.md").read_text(encoding="utf-8"),
        "validation": read_json(node_dir / "validation.json"),
        "history": planning.history_for_parent(directory, tree, node_id),
    }


def _case_prompt(overview, directory, tree, node_id, technical, context):
    if context["root"]:
        prompt = build_root_planner_prompt(
            overview=overview, count=2, instruction=ROOT_PLANNER_INSTRUCTION
        )
    else:
        prompt = build_planner_prompt(
            overview=overview,
            parent_code=context["code"],
            parent_response=context["response"],
            validation=context["validation"],
            history=context["history"],
            count=2,
            instruction=planning.planner_instruction(ROOT_ANALYSIS_REVISION),
        )
    if technical:
        attempt = directory / "nodes" / node_id / "planning/attempts/0001/result.json"
        result = read_json(attempt)
        diagnostic = {
            "reason": planning._automatic_retry_reason(result),
            "message": result["message"],
        }
    else:
        diagnostic = stagnation_context(directory, tree, node_id)
    if not diagnostic or not diagnostic["reason"]:
        raise ValueError(f"saved context has no diagnostic: {directory.name}/{node_id}")
    return diagnostic_prompt(prompt, diagnostic)


def _request(
    directory, client, llm, prompt, *, response_format=None, send_temperature=True
):
    directory.mkdir(parents=True, exist_ok=True)
    saved_prompt = directory / "prompt.md"
    saved_reply = directory / "raw_generation.json"
    error_path = directory / "request_error.json"
    if saved_prompt.exists() and saved_prompt.read_text(encoding="utf-8") != prompt:
        raise ValueError(f"pilot prompt changed: {directory}")
    if saved_reply.exists():
        raw = RawGeneration(**read_json(saved_reply))
        if not (directory / "response.md").exists():
            planning.write_text(directory / "response.md", raw.response or "")
        return raw
    if error_path.exists():
        raise APIRequestError(read_json(error_path)["message"])
    planning.write_text(saved_prompt, prompt)
    try:
        # A failed live request occupies its slot in the bounded pilot.
        raw = request_generation(
            client,
            llm,
            prompt,
            attempts=1,
            response_format=response_format,
            send_temperature=send_temperature,
        )
    except (APIRequestError, TransportExhaustedError) as exc:
        atomic_write_json(error_path, {"message": str(exc)})
        raise
    atomic_write_json(saved_reply, asdict(raw))
    planning.write_text(directory / "response.md", raw.response or "")
    return raw


def _plan_case(output, client, config, case, arm, prompt, overview, context):
    directory = output / case / arm / "planning"
    route = ARMS[arm]
    llm = replace(
        config.llm,
        llm_model=route.routed_model,
        aide_max_tokens=route.max_tokens,
        temperature=route.temperature,
        reasoning_effort=route.reasoning_effort,
    )
    try:
        raw = _request(
            directory, client, llm, prompt, response_format={"type": "json_object"}
        )
    except (APIRequestError, TransportExhaustedError) as exc:
        result = {"status": "REQUEST_ERROR", "error": str(exc)}
    else:
        result = asdict(raw)
        result.pop("response")
        result.pop("reasoning_content")
        try:
            if raw.finish_reason not in (None, "stop"):
                raise ValueError(f"planner finish_reason={raw.finish_reason}")
            fields = planning._parse_plan_fields(
                raw.response,
                count=2,
                parent_id=CASES[case][1],
                cases=overview[CONTROL_CASES],
                root_analysis=context["root"],
            )
        except ValueError as exc:
            result.update(status="INVALID_PACKET", error=str(exc))
        else:
            result.update(status="PASS", **fields)
    atomic_write_json(directory / "result.json", result)
    print(f"{case}/{arm}: {result['status']}", flush=True)
    return case, arm, result


def _evaluate_direction(
    output,
    client,
    config,
    dataset,
    case,
    arm,
    overview,
    context,
    direction,
    data_analysis,
):
    directory = output / case / arm / "generation" / direction["direction_id"]
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    validation = context["validation"]
    operator = (
        "draft"
        if context["root"]
        else ("improve" if validation["status"] == "PASS" else "debug")
    )
    prompt = build_prompt(
        profile=config.prompt.profile,
        operator=operator,
        parent_code="" if context["root"] else context["code"],
        parent_response="" if context["root"] else context["response"],
        sample_id=direction["direction_id"],
        data_overview=overview,
        parent_validation=validation,
        error_messages=validation.get("error_messages", []),
        direction=direction,
        response_contract=RESPONSE_CONTRACTS[ROOT_ANALYSIS_REVISION],
        root_analysis=data_analysis,
    )
    llm = replace(config.llm, llm_model=CONTROL.routed_model)
    try:
        raw = _request(directory, client, llm, prompt)
        _, code = parse_raw_generation(raw)
    except (
        APIRequestError,
        TransportExhaustedError,
        GenerationFormatError,
        ReasoningBudgetExhaustedError,
    ) as exc:
        result = {"status": "GENERATION_ERROR", "error": str(exc)}
    else:
        program = directory / "candidate.py"
        planning.write_text(program, code)
        report, report_path = evaluate_validation(
            program,
            dataset,
            image=llm.executor_image,
            artifact_root=directory / "execution",
        )
        selected = overview[CONTROL_CASES][direction["check"]["case_id"]]
        check = next(
            row
            for row in report["folds"]
            if row["target_end_date"] == selected["target_end_date"]
        )
        result = {
            **compact_validation(report),
            "report": str(report_path.relative_to(output)),
            "expected": direction["check"]["expected"],
            "control_prediction": check["prediction"],
            "generation_cost_rub": raw.cost_rub,
        }
    atomic_write_json(result_path, result)
    print(f"{case}/{arm}/{direction['direction_id']}: {result['status']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "evaluate"))
    parser.add_argument("--env-file", default="../.env")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/stage2/prompt-root-analysis.toml"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", choices=CASES, nargs=2)
    args = parser.parse_args()
    if args.phase == "evaluate" and (not args.cases or len(set(args.cases)) != 2):
        parser.error("evaluate requires two distinct cases from the plan phase")
    config = load_stage2_config(
        env_file=args.env_file, settings_file=args.config, repo_root=ROOT
    )
    if (
        config.prompt.revision != ROOT_ANALYSIS_REVISION
        or config.llm.provider != "routerai"
    ):
        parser.error("the pilot requires root-analysis on RouterAI")
    dataset = load_verified_dataset()
    overview = build_data_overview(
        dataset,
        include_lag_counts=True,
        include_control_cases=True,
        include_root_analysis=True,
    )
    trees = {
        source: validate_tree(source)
        for source in dict.fromkeys(v[0] for v in CASES.values())
    }
    contexts = {
        key: _read_context(source, trees[source], node)
        for key, (source, node, _) in CASES.items()
    }
    prompts = {
        key: _case_prompt(
            overview, source, trees[source], node, technical, contexts[key]
        )
        for key, (source, node, technical) in CASES.items()
    }
    manifest = {
        "cases": {
            key: {
                "tree_id": source.name,
                "tree_sha256": sha256_file(source / "tree.json"),
                "parent_id": node,
                "prompt_sha256": sha256_bytes(prompts[key].encode()),
            }
            for key, (source, node, _) in CASES.items()
        },
        "arms": {key: value.protocol_fields() for key, value in ARMS.items()},
        "generator": {
            "model": CONTROL.routed_model,
            "max_tokens": config.llm.aide_max_tokens,
            "temperature": config.llm.temperature,
            "reasoning_effort": config.llm.reasoning_effort,
            "reasoning_api": config.llm.reasoning_api,
            "executor_image": config.llm.executor_image,
            "contract_sha256": sha256_bytes(
                RESPONSE_CONTRACTS[ROOT_ANALYSIS_REVISION].encode()
            ),
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with _lock_run(output):
        run_pilot(
            parser, args, output, config, dataset, overview, contexts, prompts, manifest
        )


def run_pilot(
    parser, args, output, config, dataset, overview, contexts, prompts, manifest
):
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        parser.error("saved pilot manifest differs")
    if args.phase == "evaluate" and not manifest_path.exists():
        parser.error("run the plan phase first")
    atomic_write_json(manifest_path, manifest)
    client = create_openai_client(config.llm, timeout=config.planner.request_timeout)
    if args.phase == "plan":
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(
                    _plan_case,
                    output,
                    client,
                    config,
                    case,
                    arm,
                    prompts[case],
                    overview,
                    contexts[case],
                )
                for case in CASES
                for arm in ARMS
            ]
            summary = {case: {} for case in CASES}
            for future in futures:
                case, arm, result = future.result()
                summary[case][arm] = result
        atomic_write_json(output / "planning.json", summary)
    else:
        selection = output / "selection.json"
        if selection.exists() and read_json(selection) != args.cases:
            parser.error("evaluation cases were already fixed")
        plans = read_json(output / "planning.json")
        atomic_write_json(selection, args.cases)
        with ThreadPoolExecutor(max_workers=3) as pool:
            evaluations = {}
            for case in args.cases:
                evaluations[case] = {}
                for arm in ARMS:
                    plan = plans[case][arm]
                    evaluations[case][arm] = [
                        pool.submit(
                            _evaluate_direction,
                            output,
                            client,
                            config,
                            dataset,
                            case,
                            arm,
                            overview,
                            contexts[case],
                            direction,
                            plan.get("data_analysis"),
                        )
                        for direction in plan.get("directions", [])
                    ]
            results = {
                case: {
                    arm: [future.result() for future in jobs]
                    for arm, jobs in arms.items()
                }
                for case, arms in evaluations.items()
            }
        atomic_write_json(output / "evaluation.json", results)
    _scan_secrets(output, [config.llm.api_token, config.llm.base_url])


if __name__ == "__main__":
    main()
