"""Replay paired prompt cases and report a pair of Stage 2 mini-trees."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

from nir_stage0.llm_client import ReasoningBudgetExhaustedError, create_openai_client
from nir_stage1.evaluate import evaluate_validation
from nir_stage1.prepare import DATA_PATH, ROOT, load_verified_dataset

from . import planning
from .config import load_stage2_config
from .generator import (
    APIRequestError,
    GenerationFormatError,
    TransportExhaustedError,
    parse_raw_generation,
    RawGeneration,
    request_generation,
)
from .pipeline import _evaluate
from .prompt_checks import CHECK_CASES, TREND_CASE, check_candidate
from .prompts import (
    LAG_AWARE_REVISIONS,
    RESPONSE_CONTRACTS,
    TARGET_LAG_COUNTS,
    build_data_overview,
    build_prompt,
)
from .resources import RequestUsage, resource_groups
from .tree import (
    _scan_secrets,
    atomic_write_json,
    read_json,
    sha256_bytes,
    sha256_file,
    validate_tree,
)

SOURCE = ROOT / "data/stage2/trees/routerai-qwen38-planned-002"
OUTPUT = ROOT / "artifacts/stage2/prompt-comparison"
RUNS = ROOT / "artifacts/stage2/runs"
REVISIONS = ("current", "revised")
FOLLOWUP_REVISIONS = ("revised", "revised-v2")
FLEXIBLE_REVISIONS = ("revised", "flexible")
FLEXIBLE_V2_REVISIONS = ("flexible", "flexible-v2")
FLEXIBLE_V3_REVISIONS = ("flexible-v2", "flexible-v3")
PLANNER_ONLY_PAIRS = (FLEXIBLE_V2_REVISIONS, FLEXIBLE_V3_REVISIONS)
FOLLOWUP_OUTPUT = OUTPUT.with_name("prompt-comparison-v2")
REPORT_OUTPUTS = {
    REVISIONS: OUTPUT,
    FOLLOWUP_REVISIONS: FOLLOWUP_OUTPUT,
    FLEXIBLE_REVISIONS: OUTPUT.with_name("prompt-comparison-flexible"),
    FLEXIBLE_V2_REVISIONS: OUTPUT.with_name("prompt-comparison-flexible-v2"),
    FLEXIBLE_V3_REVISIONS: OUTPUT.with_name("prompt-comparison-flexible-v3"),
}
PLANNER_CASES = ("n022", "n025", "n023")
FLEXIBLE_MINI_CASES = ("n000", "n001", "n002")
FLEXIBLE_REPAIR_CASE = "n023"
GENERATOR_CASES = ("n017", "n036", "n048")


def _copy_planner_context(source, directory, tree, parent_id):
    # Keep replay outputs separate from the frozen context.
    for node in planning.history_for_parent(source, tree, parent_id):
        node_id = node["node_id"]
        relative = Path("nodes") / node_id
        (directory / relative).mkdir(parents=True, exist_ok=True)
        for name in (
            "generation.json",
            "validation.json",
            "response.md",
            "candidate.py",
        ):
            shutil.copyfile(source / relative / name, directory / relative / name)


def _save_replay_manifest(output, manifest):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("fixed comparison checkpoint has different inputs or settings")
    atomic_write_json(path, manifest)


def _replay_planner_case(source, directory, tree, parent_id, config, client):
    print(f"[{config.prompt.revision}] planner {parent_id}", flush=True)
    _copy_planner_context(source, directory, tree, parent_id)
    failure = None
    path = directory / "nodes" / parent_id / "planning"
    try:
        planning.ensure_plan(directory, tree, config, parent_id, client)
    except planning.PlanningError as exc:
        if not (path / "plan.json").is_file():
            raise
        packet = read_json(path / "plan.json")
        if (
            packet["status"] not in {"ERROR", "TRANSPORT_ERROR"}
            or packet["context_sha256"]
            != sha256_bytes(
                planning.planner_prompt(directory, tree, parent_id).encode()
            )
            or packet["protocol_sha256"] != planning.canonical_hash(tree["planning"])
        ):
            raise
        failure = str(exc)
    packet = read_json(path / "plan.json")
    attempts = [
        read_json(path / entry["directory"] / "result.json")
        for entry in packet["attempts"]
    ]
    atomic_write_json(
        path / "comparison.json",
        {
            "status": packet["status"],
            "attempts": attempts,
            "error": failure,
            "directions": packet["directions"],
        },
    )
    return bool(attempts and attempts[-1]["status"] == "TRANSPORT_ERROR")


def _replay_flexible_planners(config, source, output, client, runs, revisions):
    mini = mini_directory(runs, "flexible")
    mini_tree = validate_tree(mini, repo_root=ROOT)
    repair_tree = validate_tree(source, repo_root=ROOT)
    mini_statuses = {node["node_id"]: node["status"] for node in mini_tree["nodes"]}
    repair_statuses = {node["node_id"]: node["status"] for node in repair_tree["nodes"]}
    if (
        mini_tree["tree_id"] != mini.name
        or mini_tree["prompt"].get("revision") != "flexible"
        or mini_tree["limits"]
        != {"branch_factor": 2, "max_depth": 2, "maximum_nodes": 7}
        or any(mini_statuses.get(node) != "PASS" for node in FLEXIBLE_MINI_CASES)
        or repair_tree["tree_id"] != source.name
        or not repair_tree["frozen"]
        or repair_tree["limits"]["branch_factor"] != 2
        or repair_statuses.get(FLEXIBLE_REPAIR_CASE) != "EXECUTION_ERROR"
        or mini_tree["task"] != repair_tree["task"]
    ):
        raise ValueError(
            "planner comparison requires the flexible mini-tree and the frozen repair case"
        )
    if mini_tree["task"]["dataset_sha256"] != sha256_file(DATA_PATH):
        raise ValueError("planner comparison source dataset changed")

    overview = build_data_overview(
        load_verified_dataset(DATA_PATH), include_lag_counts=True
    )
    control_overview = {
        key: value for key, value in overview.items() if key != TARGET_LAG_COUNTS
    }
    if any(
        read_json(path / "data_overview.json") != control_overview
        for path in (mini, source)
    ):
        raise ValueError("planner comparison released inputs differ from saved sources")
    cases = {node: (mini, mini_tree) for node in FLEXIBLE_MINI_CASES}
    cases[FLEXIBLE_REPAIR_CASE] = (source, repair_tree)
    configs = {
        revision: replace(config, prompt=replace(config.prompt, revision=revision))
        for revision in revisions
    }
    protocols = {
        revision: planning.planner_protocol(cfg) for revision, cfg in configs.items()
    }
    manifest = {
        "mode": "planner",
        "revisions": protocols,
        "lag_counts": overview[TARGET_LAG_COUNTS],
        "cases": {node: tree["tree_id"] for node, (_, tree) in cases.items()},
        "source_sha256": {
            mini_tree["tree_id"]: sha256_file(mini / "tree.json"),
            repair_tree["tree_id"]: sha256_file(source / "manifest.json"),
        },
    }
    control_root = None
    if revisions == FLEXIBLE_V3_REVISIONS:
        control, _ = revisions
        prior = REPORT_OUTPUTS[FLEXIBLE_V2_REVISIONS] / "fixed"
        prior_manifest = read_json(prior / "manifest.json")
        if prior_manifest.get("revisions", {}).get(control) != protocols[
            control
        ] or any(
            prior_manifest.get(key) != manifest[key]
            for key in ("mode", "lag_counts", "cases", "source_sha256")
        ):
            raise ValueError(
                "saved flexible-v2 control has different inputs or settings"
            )
        control_root = prior / control
        control_hashes = {}
        for parent_id, (_, tree) in cases.items():
            directory = control_root / parent_id
            planning.validate_packet(
                directory, {**tree, "planning": protocols[control]}, parent_id
            )
            control_hashes[parent_id] = sha256_file(
                directory / "nodes" / parent_id / "planning/plan.json"
            )
        manifest["control_plan_sha256"] = control_hashes
    _save_replay_manifest(output, manifest)
    plan_client = client or create_openai_client(
        config.llm, timeout=config.planner.request_timeout
    )

    def run_case(revision, parent_id):
        case_source, tree = cases[parent_id]
        directory = output / revision / parent_id
        directory.mkdir(parents=True, exist_ok=True)
        planning.write_text(
            directory / "planner_template.md", planning.planner_instruction(revision)
        )
        atomic_write_json(
            directory / "data_overview.json",
            overview if revision in LAG_AWARE_REVISIONS else control_overview,
        )
        case_tree = {**tree, "planning": protocols[revision]}
        if control_root is not None and revision == revisions[0]:
            relative = Path("nodes") / parent_id / "planning"
            shutil.copytree(
                control_root / parent_id / relative,
                directory / relative,
                dirs_exist_ok=True,
            )
        return _replay_planner_case(
            case_source, directory, case_tree, parent_id, configs[revision], plan_client
        )

    if control_root is not None:
        for parent_id in cases:
            run_case(revisions[0], parent_id)
        with ThreadPoolExecutor(max_workers=config.llm_workers) as pool:
            failures = list(pool.map(lambda node: run_case(revisions[1], node), cases))
    else:
        failures = [
            run_case(revision, node) for revision in revisions for node in cases
        ]
    _scan_secrets(output, [config.llm.api_token, config.llm.base_url])
    return not any(failures)


def _replay_generator(
    source, directory, node, config, client, contract, evaluator, probe=None
):
    directory.mkdir(parents=True, exist_ok=True)
    original = source / "nodes" / node["node_id"]
    parent = source / "nodes" / node["parent_id"]
    result = read_json(parent / "validation.json")
    generation = read_json(original / "generation.json")
    prompt = build_prompt(
        profile=config.prompt.profile,
        operator=node["operator"],
        parent_code=(parent / "candidate.py").read_text(encoding="utf-8"),
        parent_response=(parent / "response.md").read_text(encoding="utf-8"),
        sample_id=generation["sample_id"],
        data_overview=read_json(source / "data_overview.json"),
        parent_validation=result,
        error_messages=result.get("error_messages", []),
        direction=generation["direction"],
        response_contract=contract,
    )
    prompt_path = directory / "prompt.md"
    if prompt_path.exists() and prompt_path.read_text(encoding="utf-8") != prompt:
        raise ValueError(f"saved generator prompt changed for {node['node_id']}")
    planning.write_text(prompt_path, prompt)
    raw_path = directory / "raw_generation.json"
    if raw_path.exists():
        raw = RawGeneration(**read_json(raw_path))
    else:
        raw = request_generation(
            client, config.llm, prompt, attempts=config.tree.transport_attempts
        )
        atomic_write_json(raw_path, asdict(raw))
    planning.write_text(directory / "response.md", raw.response or "")
    baseline = read_json(source / "nodes/n000/validation.json")
    summary = {
        "prompt_sha256": sha256_bytes(prompt.encode()),
        "direction_sha256": generation["direction_sha256"],
        "finish_reason": raw.finish_reason,
        "response_model": raw.response_model,
        **asdict(RequestUsage.from_record(asdict(raw))),
    }
    try:
        _, code = parse_raw_generation(raw)
    except (GenerationFormatError, ReasoningBudgetExhaustedError) as exc:
        return {**summary, "status": "GENERATION_ERROR", "error": str(exc)}
    candidate = directory / "candidate.py"
    planning.write_text(candidate, code)
    validation_path = directory / "validation.json"
    if validation_path.exists():
        validation = read_json(validation_path)
    else:
        validation = _evaluate(
            candidate,
            config=config,
            raw_root=directory / "execution",
            evaluator=evaluator,
        )
        atomic_write_json(validation_path, validation)
    if probe is not None and node["node_id"] in CHECK_CASES:
        check_path = directory / "synthetic_check.json"
        if not check_path.exists():
            atomic_write_json(
                check_path,
                probe(node["node_id"], code, image=config.llm.executor_image),
            )
        summary["synthetic_check"] = read_json(check_path)
    return {
        **summary,
        "status": "PASS" if validation["status"] == "PASS" else "EXECUTION_ERROR",
        "validation": validation,
        "matches_baseline": validation["status"] == "PASS"
        and validation["prediction_vector_sha256"]
        == baseline["prediction_vector_sha256"],
    }


def replay(
    config,
    *,
    source=SOURCE,
    output=OUTPUT / "fixed",
    client=None,
    evaluator=evaluate_validation,
    revisions=REVISIONS,
    runs=RUNS,
    probe=check_candidate,
):
    if (
        config.prompt.profile != planning.PROFILE
        or config.planner is None
        or config.tree.branch_factor != 2
    ):
        raise ValueError("fixed comparison requires a planned profile with branching 2")
    if revisions in PLANNER_ONLY_PAIRS:
        return _replay_flexible_planners(
            config, source, output, client, runs, revisions
        )

    followup = _followup(revisions)
    tree = validate_tree(source, repo_root=ROOT)
    if not tree["frozen"]:
        raise ValueError("fixed comparison requires a frozen source tree")
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    if client is None:
        subprocess.run(
            ["docker", "image", "inspect", config.llm.executor_image],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    generation_settings = asdict(config.llm)
    for secret in ("api_token", "base_url"):
        generation_settings.pop(secret)
    generator_cases = {node: (source, nodes[node]) for node in GENERATOR_CASES}
    if followup:
        trend_source = mini_directory(runs, "revised")
        trend_tree = validate_tree(trend_source, repo_root=ROOT)
        if (
            trend_tree["tree_id"] != trend_source.name
            or trend_tree["prompt"].get("revision") != "revised"
            or trend_tree["limits"]["maximum_nodes"] != 7
            or trend_tree["task"] != tree["task"]
        ):
            raise ValueError(
                "the completed revised mini-tree is required for the trend replay"
            )
        trend_node = next(
            node for node in trend_tree["nodes"] if node["node_id"] == TREND_CASE
        )
        generator_cases[TREND_CASE] = (trend_source, trend_node)
    manifest = {
        "source_sha256": sha256_file(source / "manifest.json"),
        "generation": generation_settings,
        "planner_cases": list(PLANNER_CASES),
        "generator_cases": list(generator_cases),
        "tree_settings": asdict(config.tree),
        "revisions": {
            revision: {
                "planner": planning.planner_protocol(
                    replace(config, prompt=replace(config.prompt, revision=revision))
                ),
                "generator_sha256": sha256_bytes(RESPONSE_CONTRACTS[revision].encode()),
            }
            for revision in revisions
        },
    }
    if followup:
        manifest["trend_source_sha256"] = sha256_file(trend_source / "tree.json")
    _save_replay_manifest(output, manifest)
    code_client = client or create_openai_client(config.llm)
    plan_client = client or create_openai_client(
        config.llm, timeout=config.planner.request_timeout
    )
    infrastructure_failed = False
    for revision in revisions:
        cfg = replace(config, prompt=replace(config.prompt, revision=revision))
        directory = output / revision
        directory.mkdir(exist_ok=True)
        planning.write_text(
            directory / "planner_template.md", planning.planner_instruction(revision)
        )
        shutil.copyfile(source / "data_overview.json", directory / "data_overview.json")
        case_tree = {**tree, "planning": manifest["revisions"][revision]["planner"]}
        for parent_id in PLANNER_CASES:
            infrastructure_failed |= _replay_planner_case(
                source, directory, case_tree, parent_id, cfg, plan_client
            )
        for node_id, (case_source, node) in generator_cases.items():
            print(f"[{revision}] generator {node_id}", flush=True)
            path = directory / "generator" / node_id
            try:
                result = _replay_generator(
                    case_source,
                    path,
                    node,
                    cfg,
                    code_client,
                    RESPONSE_CONTRACTS[revision],
                    evaluator,
                    probe=probe if followup else None,
                )
            except (APIRequestError, TransportExhaustedError) as exc:
                result = {"status": "INFRASTRUCTURE_ERROR", "error": str(exc)}
                infrastructure_failed = True
            atomic_write_json(path / "comparison.json", result)
    _scan_secrets(output, [config.llm.api_token, config.llm.base_url])
    return not infrastructure_failed


def _mini_summary(directory, revision, *, planner_only=False):
    if not (directory / "tree.json").exists():
        return {"status": "NOT_RUN", "expected_nodes": 7, "nodes": 0}
    tree = read_json(directory / "tree.json")
    if tree["prompt"].get("revision", "current") != revision or tree["limits"] != {
        "branch_factor": 2,
        "max_depth": 2,
        "maximum_nodes": 7,
    }:
        raise ValueError(f"{directory.name} is not the expected mini-tree")
    if tree["pilot_status"] != "RUNNING":
        validate_tree(directory, repo_root=ROOT)
    candidates, plans, generation_usage, planning_usage = [], [], [], []
    for node in tree["nodes"]:
        node_id = node["node_id"]
        folder = directory / "nodes" / node_id
        path = folder / "planning/plan.json"
        if path.exists():
            packet = read_json(path)
            attempts = [
                read_json(path.parent / entry["directory"] / "result.json")
                for entry in packet["attempts"]
                if (path.parent / entry["directory"] / "result.json").exists()
            ]
            plans.append(
                {
                    "id": node_id,
                    "status": packet["status"],
                    "attempts": len(attempts),
                    "first_pass": bool(attempts and attempts[0]["status"] == "PASS"),
                }
            )
            planning_usage.extend(map(RequestUsage.from_record, attempts))
        if node["parent_id"] is not None:
            validation = read_json(folder / "validation.json")
            generation_usage.append(
                RequestUsage.from_record(read_json(folder / "generation.json"))
            )
            candidates.append(
                {
                    "id": node_id,
                    "status": node["status"],
                    **{
                        key: validation[key]
                        for key in (
                            "mae",
                            "prediction_vector_sha256",
                            "execution_seconds",
                        )
                    },
                }
            )
    # A pending candidate may already have incurred a generation request.
    complete_ids = {candidate["id"] for candidate in candidates}
    for path in (directory / "nodes").glob("*/raw_generation.json"):
        if path.parent.name not in complete_ids:
            generation_usage.append(RequestUsage.from_record(read_json(path)))
    maes = [entry["mae"] for entry in candidates if entry["status"] == "PASS"]
    condition = {
        "task": tree["task"],
        "generator": tree["generator"],
        "planner": tree["planning"]["settings"],
        "data_overview_sha256": tree["prompt"]["data_overview_sha256"],
    }
    if planner_only:
        overview = read_json(directory / tree["prompt"]["data_overview_path"])
        overview.pop(TARGET_LAG_COUNTS, None)
        condition["data_overview_sha256"] = planning.canonical_hash(overview)
        condition["generator_template_sha256"] = tree["prompt"]["template_sha256"]
    return {
        "status": tree["pilot_status"],
        "expected_nodes": 7,
        "nodes": len(tree["nodes"]),
        "condition": condition,
        "first_pass_plans": sum(plan["first_pass"] for plan in plans),
        "completed_plans": sum(plan["status"] == "PASS" for plan in plans),
        "plans": plans,
        "candidates": candidates,
        "successful": len(maes),
        "unique_vectors": len(
            {
                entry["prediction_vector_sha256"]
                for entry in candidates
                if entry["prediction_vector_sha256"] is not None
            }
        ),
        "best_mae": min(maes, default=None),
        "median_mae": median(maes) if maes else None,
        "execution_seconds": sum(entry["execution_seconds"] for entry in candidates),
        "resources": resource_groups(planning_usage, generation_usage),
    }


def _followup(revisions):
    if revisions not in (REVISIONS, FOLLOWUP_REVISIONS):
        raise ValueError("choose current revised or revised revised-v2")
    return revisions == FOLLOWUP_REVISIONS


def mini_directory(runs, revision, revisions=REVISIONS):
    suffix = "002" if revisions == FOLLOWUP_REVISIONS else "001"
    return runs / f"routerai-qwen38-prompt-{revision}-mini-{suffix}"


def _fixed_rows(output, revisions):
    rows = []
    planner_only = revisions in PLANNER_ONLY_PAIRS
    if planner_only:
        groups = (("planner", (*FLEXIBLE_MINI_CASES, FLEXIBLE_REPAIR_CASE)),)
    else:
        generator_cases = GENERATOR_CASES + (
            (TREND_CASE,) if _followup(revisions) else ()
        )
        groups = (("planner", PLANNER_CASES), ("generator", generator_cases))
    for kind, cases in groups:
        for node in cases:
            for revision in revisions:
                case = output / "fixed" / revision
                if planner_only:
                    case /= node
                relative = (
                    f"nodes/{node}/planning"
                    if kind == "planner"
                    else f"generator/{node}"
                )
                path = case / relative / "comparison.json"
                rows.append(
                    {
                        "kind": kind,
                        "node": node,
                        "revision": revision,
                        "directory": str(path.parent.relative_to(output)),
                        **(read_json(path) if path.exists() else {"status": "NOT_RUN"}),
                    }
                )
    return rows


def _review_rows(output, runs, fixed, minis, revisions):
    rows = []
    for row in fixed:
        if row["status"] in {"PASS", "EXECUTION_ERROR"}:
            rows.append(
                ("fixed", row["revision"], row["kind"], row["node"], row["directory"])
            )
    for revision, summary in minis.items():
        directory = mini_directory(runs, revision, revisions)
        for group, kind in (("plans", "planner"), ("candidates", "generator")):
            for row in summary.get(group, []):
                if row["status"] in {"PASS", "EXECUTION_ERROR"}:
                    path = directory / "nodes" / row["id"]
                    rows.append(
                        (
                            "mini",
                            revision,
                            kind,
                            row["id"],
                            str(path / "planning" if kind == "planner" else path),
                        )
                    )
    path = output / "review.csv"
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                verdict = row["verdict"]
                if verdict not in {"", "pass", "fail"}:
                    raise ValueError("review verdict must be pass, fail or empty")
                key = tuple(row[name] for name in ("scope", "revision", "kind", "node"))
                previous[key] = (verdict, row["notes"])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ("scope", "revision", "kind", "node", "directory", "verdict", "notes")
        )
        for *key, directory in rows:
            writer.writerow([*key, directory, *previous.get(tuple(key), ("", ""))])
    return {tuple(key): previous.get(tuple(key), ("", ""))[0] for *key, _ in rows}


def _fmt(value):
    if value is None:
        return "—"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _usage_value(resources, name):
    if not resources or not resources["requests"]:
        return "—"
    coverage = resources[f"{name}_coverage"]
    total = resources["requests"]
    known = _fmt(resources[f"known_{name}"]) if coverage else "—"
    return known if coverage == total else f"{known} ({coverage}/{total})"


def _table_row(values):
    return "| " + " | ".join(values) + " |"


def write_report(output=None, runs=RUNS, revisions=REVISIONS):
    if revisions not in REPORT_OUTPUTS:
        raise ValueError("unsupported report revision pair")
    output = output or REPORT_OUTPUTS[revisions]
    flexible = revisions == FLEXIBLE_REVISIONS
    planner_only = revisions in PLANNER_ONLY_PAIRS
    followup = revisions == FOLLOWUP_REVISIONS
    manifest_path = output / "fixed/manifest.json"
    if manifest_path.exists() and set(read_json(manifest_path)["revisions"]) != set(
        revisions
    ):
        raise ValueError("saved comparison has a different revision pair")
    output.mkdir(parents=True, exist_ok=True)
    fixed = [] if flexible else _fixed_rows(output, revisions)
    minis = {
        revision: _mini_summary(
            mini_directory(runs, revision, revisions),
            revision,
            planner_only=planner_only,
        )
        for revision in revisions
    }
    first, second = minis.values()
    if (
        "condition" in first
        and "condition" in second
        and first["condition"] != second["condition"]
    ):
        raise ValueError("mini-tree conditions differ beyond prompt revision")
    reviews = _review_rows(output, runs, fixed, minis, revisions)
    header = _table_row(["Метрика", *revisions])
    lines = ["# Сравнение промптов"]
    fixed_resources = []
    if flexible:
        lines += [
            "",
            "Контроль — сохранённое дерево revised-mini-001. "
            "Для этого сравнения генерируется одно новое дерево.",
        ]
    else:
        if planner_only:
            conditions = (
                "Для обеих редакций используется одна сводка лагов. Ответы flexible-v2 взяты из предыдущего прогона."
                if revisions == FLEXIBLE_V3_REVISIONS
                else "Редакция flexible-v2 также получает сводку лагов. Контроль для мини-дерева — сохранённое дерево flexible-mini-001."
            )
            lines += [
                "",
                "Фиксированные случаи сравнивают два промпта планировщика на одних и тех же родителях. "
                + conditions,
            ]
        lines += ["", "## Фиксированные примеры"]
        for kind, title in (("planner", "Планировщик"), ("generator", "Генератор")):
            if planner_only and kind == "generator":
                continue
            headers = ["Узел", "Редакция", "Статус", "Завершение"]
            if planner_only:
                headers.append("Попытки")
            if kind == "generator":
                headers.extend(("MAE", "Как baseline"))
            headers.append("Оценка")
            lines.extend(
                (
                    "",
                    f"### {title}",
                    "",
                    _table_row(headers),
                    _table_row(["---"] * len(headers)),
                )
            )
            for row in fixed:
                if row["kind"] != kind:
                    continue
                attempts = row.get("attempts", [row] if "finish_reason" in row else [])
                usage = resource_groups(
                    [], list(map(RequestUsage.from_record, attempts))
                )["generation"]
                finish = ", ".join(
                    str(entry.get("finish_reason") or "—") for entry in attempts
                )
                revision, node = row["revision"], row["node"]
                cells = [node, revision, row["status"], finish or "—"]
                if planner_only:
                    cells.append(str(len(attempts)))
                if kind == "generator":
                    baseline = {True: "Да", False: "Нет"}.get(
                        row.get("matches_baseline"), "—"
                    )
                    cells.extend((_fmt(row.get("validation", {}).get("mae")), baseline))
                cells.append(reviews.get(("fixed", revision, kind, node)) or "—")
                lines.append(_table_row(cells))
                fixed_resources.append((node, revision, usage))
    if planner_only:
        treatment_revision = revisions[1]
        treatment = [row for row in fixed if row["revision"] == treatment_revision]
        if any(row["status"] not in {"PASS", "NOT_RUN"} for row in treatment):
            readiness = "Требуется доработка или завершение повторного запуска"
        elif any(row["status"] == "NOT_RUN" for row in treatment):
            readiness = "Ожидает прогона фиксированных случаев"
        else:
            verdicts = [
                reviews[("fixed", treatment_revision, "planner", row["node"])]
                for row in treatment
            ]
            if "fail" in verdicts:
                readiness = "Ручная проверка не пройдена"
            elif all(verdict == "pass" for verdict in verdicts):
                readiness = "Готово к ручному запуску"
            else:
                readiness = "Ожидает ручной проверки"
        lines += [
            "",
            f"**Готовность к мини-дереву.** {readiness}.",
            "Для `n000` проверьте различие поведения двух направлений на допустимых входах. "
            "Для `n023` проверьте устранение причины ошибки с сохранением задуманного метода.",
        ]
    if followup:
        lines += [
            "",
            "### Синтетические проверки в Docker",
            "",
            "| Узел | Редакция | Статус | Прогноз | Ожидается | Допуск |",
            "|---|---|---|---:|---:|---:|",
        ]
        for row in fixed:
            if row["kind"] == "generator" and row["node"] in CHECK_CASES:
                check = row.get("synthetic_check", {})
                lines.append(
                    _table_row(
                        [
                            row["node"],
                            row["revision"],
                            check.get("status", "—"),
                            *(
                                _fmt(check.get(key))
                                for key in ("prediction", "expected", "tolerance")
                            ),
                        ]
                    )
                )
    lines += [
        "",
        "## Мини-деревья",
        "",
        header,
        "|---|---|---|",
    ]
    for label, key in (
        ("Статус", "status"),
        ("Классифицировано узлов из 7", "nodes"),
        ("Планы с первой попытки из 3", "first_pass_plans"),
        ("Завершённые планы из 3", "completed_plans"),
        ("Кандидаты с 35/35 из 6", "successful"),
        ("Уникальные векторы", "unique_vectors"),
        ("Лучший validation MAE кандидата", "best_mae"),
        ("Медианный validation MAE кандидатов", "median_mae"),
        ("Время исполнения кандидатов, с", "execution_seconds"),
    ):
        lines.append(
            f"| {label} | "
            + " | ".join(_fmt(minis[r].get(key)) for r in revisions)
            + " |"
        )
    for kind, label in (
        ("planner", "Различие и выполнимость направлений"),
        ("generator", "Соответствие кода направлению"),
    ):
        values = []
        for revision in revisions:
            marks = [
                v
                for (scope, rev, role, _), v in reviews.items()
                if (scope, rev, role) == ("mini", revision, kind)
            ]
            values.append(
                f"{marks.count('pass')}/{sum(bool(v) for v in marks)} "
                f"(ожидают проверки: {marks.count('')})"
                if marks
                else "—"
            )
        lines.append(f"| {label}, прошло / проверено | " + " | ".join(values) + " |")
    for revision in revisions:
        pending = [
            plan["id"]
            for plan in minis[revision].get("plans", [])
            if plan["status"] != "PASS"
        ]
        if pending:
            lines += [
                "",
                f"Планирование {revision} остановилось на " + ", ".join(pending) + ".",
            ]
    resource_fields = (
        ("Вход", "input_tokens"),
        ("Выход", "output_tokens"),
        ("Reasoning", "reasoning_tokens"),
        ("Время, с", "request_seconds"),
    )
    lines += [
        "",
        "## Ресурсы",
        "",
        "Вход, выход и reasoning указаны в токенах. Reasoning входит в выходные "
        "токены. При неполных данных в скобках указано покрытие запросов.",
    ]
    if fixed:
        lines += [
            "",
            "### Фиксированные примеры",
            "",
            _table_row(["Узел", "Редакция", *(label for label, _ in resource_fields)]),
            _table_row(["---", "---", "---:", "---:", "---:", "---:"]),
        ]
        for node, revision, usage in fixed_resources:
            lines.append(
                _table_row(
                    [
                        node,
                        revision,
                        *(_usage_value(usage, name) for _, name in resource_fields),
                    ]
                )
            )
    for group, title in (("planning", "Планирование"), ("generation", "Генерация")):
        lines += [
            "",
            f"### Мини-деревья · {title}",
            "",
            header,
            "|---|---:|---:|",
        ]
        if flexible or planner_only:
            lines.append(
                _table_row(
                    [
                        "Учтённые запросы",
                        *(
                            _fmt(
                                minis[r]
                                .get("resources", {})
                                .get(group, {})
                                .get("requests")
                            )
                            for r in revisions
                        ),
                    ]
                )
            )
        for label, name in resource_fields:
            lines.append(
                _table_row(
                    [
                        label,
                        *(
                            _usage_value(minis[r].get("resources", {}).get(group), name)
                            for r in revisions
                        ),
                    ]
                )
            )
    lines += [
        "",
        "Для ручной оценки заполните verdict и notes в review.csv и повторите report. "
        "Пакет проходит, если направления выполнимы и различаются поведением "
        "(для debug допустимы эквивалентные ремонты). Код проходит, если реализует "
        "назначенный механизм на обычном и граничном входе и соблюдает контракт.",
        "",
        "Одна пара мини-деревьев даёт предварительный результат.",
        "",
    ]
    if flexible or planner_only:
        lines += [
            "В notes для пакета укажите механизм каждого направления и его связь "
            "с родителем (развитие, смена подхода или ремонт). Для кандидата "
            "укажите механизм, реализованный в коде, и вход, на котором он "
            "действительно участвует в прогнозе.",
            "",
        ]
    path = output / "report.md"
    planning.write_text(path, "\n".join(lines))
    atomic_write_json(output / "summary.json", {"fixed": fixed, "mini": minis})
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("replay", help="send live requests for both revisions")
    live.add_argument("--env-file", default="../.env")
    live.add_argument("--config", type=Path, default=Path("config/stage2-planned.toml"))
    report = commands.add_parser("report", help="summarize saved results offline")
    for command in (live, report):
        command.add_argument("--output", type=Path)
        command.add_argument("--runs", type=Path, default=RUNS)
        command.add_argument(
            "--revisions", nargs=2, metavar=("BEFORE", "AFTER"), default=REVISIONS
        )
    args = parser.parse_args()
    revisions = tuple(args.revisions)
    if revisions not in REPORT_OUTPUTS:
        parser.error(
            "choose one of: " + ", ".join(" ".join(pair) for pair in REPORT_OUTPUTS)
        )
    if args.command == "replay" and revisions == FLEXIBLE_REVISIONS:
        parser.error("revised flexible is available only in the report command")
    output = args.output or REPORT_OUTPUTS[revisions]
    if args.command == "replay":
        config = load_stage2_config(
            env_file=args.env_file, settings_file=args.config, repo_root=ROOT
        )
        try:
            success = replay(
                config, output=output / "fixed", runs=args.runs, revisions=revisions
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            if (
                isinstance(exc, subprocess.CalledProcessError)
                or exc.filename == "docker"
            ):
                parser.exit(
                    1,
                    "Docker executor image is unavailable. Check the image before replay.\n",
                )
            raise
        print(write_report(output=output, runs=args.runs, revisions=revisions))
        if not success:
            parser.exit(
                1,
                "At least one request failed due to infrastructure. See the report.\n",
            )
    else:
        print(write_report(output=output, runs=args.runs, revisions=revisions))


if __name__ == "__main__":
    main()
