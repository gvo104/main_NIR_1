from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import openai
import httpx
import pytest

from nir_stage0.config import ConfigError, LLMConfig
from nir_stage2.config import (
    CONTROL_CASE_REVISION,
    ROOT_ANALYSIS_REVISION,
    ExpertPlannerSettings,
    PlannerSettings,
    PromptSettings,
    Stage2Config,
    TreeSettings,
    load_stage2_config,
)
from nir_stage2.pipeline import BASELINE_MAE, BuildInfrastructureError, build_tree
from nir_stage2.prompts import CONTROL_CASES
from nir_stage2 import planning
from nir_stage2.planning import PlanningError, parse_directions
from nir_stage2.planner_expert import stagnation_context
from nir_stage2.resources import RequestUsage, resource_groups
from nir_stage2.tree import (
    TreeValidationError,
    atomic_write_json,
    compact_validation,
    freeze_tree,
    read_json,
    validate_tree,
)
from nir_search.child_order import reorder_children
from nir_search.comparison import run_comparison
from nir_search.config import ComparisonConfig
from nir_search.metrics import budget_metrics
from nir_search.policies import make_policy
from nir_search.simulator import simulate
from nir_search.tree_source import check_compatible, load_tree

ROOT = Path(__file__).resolve().parents[2]


def config(tmp_path, depth=1):
    return Stage2Config(
        llm=LLMConfig(
            api_token="fixture-private-key",
            base_url="https://fixture.invalid/api/v1",
            llm_model="qwen/qwen3.8-27b",
            max_tokens=4096,
            provider="routerai",
            reasoning_api="object",
            temperature=0.7,
            executor_image="fixture-image",
        ),
        prompt=PromptSettings("era-v3-planned"),
        tree=TreeSettings(2, depth, "validation", "mae", 3),
        settings_path=tmp_path / "settings.toml",
        planner=PlannerSettings(),
    )


def packet(count=2):
    return json.dumps(
        {
            "directions": [
                {
                    "title": f"Direction {i}",
                    "hypothesis": f"Hypothesis {i}",
                    "rationale": f"Reason {i}",
                    "implementation_instructions": f"Implementation {i}",
                }
                for i in range(count)
            ]
        }
    )


class Client:
    def __init__(self):
        self.calls = []
        self.planner_response = "valid"
        self.invalid_candidate = False
        self.usage = True
        self.finish_reason = "stop"
        self.chat = SimpleNamespace(completions=self)

    @property
    def plans(self):
        return [
            r
            for r in self.calls
            if r["messages"][0]["content"].startswith("# Planning contract")
        ]

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        if prompt.startswith("# Planning contract"):
            content = (
                packet(int(re.search(r"K = (\d+)", prompt)[1]))
                if self.planner_response == "valid"
                else self.planner_response
            )
        elif self.invalid_candidate:
            content = "invalid candidate response"
        else:
            content = '```python\n"""Actual implementation summary."""\nprint("candidate")\n```'
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content, reasoning_content="reason"
                    ),
                    finish_reason=self.finish_reason,
                )
            ],
            usage=(
                SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=20,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=15),
                )
                if self.usage
                else None
            ),
            model="served-fixture",
        )


class Evaluator:
    def __init__(self, fail_nodes=()):
        self.calls = []
        self.fail_nodes = fail_nodes

    def __call__(self, program, dataset, *, image, artifact_root):
        nid = program.parent.name
        self.calls.append(nid)
        if nid != "n000":
            tree_dir = program.parents[2]
            tree = read_json(tree_dir / "tree.json")
            parent_id = next(
                node["node_id"] for node in tree["nodes"] if nid in node["children"]
            )
            assert (
                read_json(tree_dir / "nodes" / parent_id / "planning/plan.json")[
                    "status"
                ]
                == "PASS"
            )
        failed = nid in self.fail_nodes
        return {
            "status": "ERROR" if failed else "PASS",
            "mae": (
                None
                if failed
                else BASELINE_MAE if nid == "n000" else 1000 + int(nid[1:])
            ),
            "total_weeks": 35,
            "successful_weeks": 0 if failed else 35,
            "error_weeks": 35 if failed else 0,
            "folds": [
                {
                    "prediction": None if failed else float(int(nid[1:])),
                    "execution_seconds": 0.01,
                    "error_type": "ContainerExecutionError" if failed else None,
                    "message": "repair this bug" if failed else None,
                }
                for _ in range(35)
            ],
        }, Path(artifact_root) / "report.json"


def build(tmp_path, *, cfg=None, client=None, evaluator=None, retry=None):
    return build_tree(
        cfg or config(tmp_path),
        tree_id="mock-planned",
        artifact_root=tmp_path / "runs",
        client=client or Client(),
        evaluator=evaluator or Evaluator(),
        progress=lambda s: None,
        retry_planner=retry,
    )


def test_planned_config_loads_without_changing_existing_profiles(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "router_ai_token=fixture\nrouter_ai_adress=https://fixture.invalid/api/v1\n"
    )
    cfg = load_stage2_config(
        env_file=env,
        settings_file=ROOT / "config/stage2-planned.toml",
        repo_root=tmp_path,
    )
    assert cfg.planner.max_tokens == 8192
    assert cfg.llm.aide_max_tokens == 32768
    assert cfg.tree.maximum_nodes == 63
    assert cfg.prompt.profile == "era-v3-planned"
    for changed in (
        {"max_tokens": True},
        {"temperature": float("nan")},
        {"request_timeout": 0},
        {"history_max_nodes": -1},
        {"reasoning_effort": "invalid"},
    ):
        with pytest.raises(ConfigError):
            PlannerSettings(**changed)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "```json\n{}\n```",
        "{}",
        '{"directions":null}',
        packet(1),
        json.dumps({"directions": [{"title": "x"}, {"title": "y"}]}),
        '{"directions":[],"directions":[]}',
    ],
)
def test_invalid_packets(content):
    with pytest.raises(ValueError):
        parse_directions(content, count=2, parent_id="n000")


def test_exact_duplicates_and_stable_ids():
    raw = json.loads(packet())
    raw["directions"][1].update(
        hypothesis="  HYPOTHESIS   0 ", implementation_instructions="implementation 0"
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_directions(json.dumps(raw), count=2, parent_id="n000")
    directions = parse_directions(packet(), count=2, parent_id="n000")
    assert [r["direction_id"] for r in directions] == ["n000-d000", "n000-d001"]


@pytest.mark.parametrize(
    "wrapper",
    [
        "```json\n{}\n```",
        "\n\n```JSON\n{}\n```\n",
        "```\n{}\n```",
    ],
)
def test_single_outer_json_fence_is_accepted(wrapper):
    assert parse_directions(
        wrapper.format(packet()), count=2, parent_id="n001"
    ) == parse_directions(packet(), count=2, parent_id="n001")


@pytest.mark.parametrize(
    "content",
    [
        "Explanation\n```json\n{}\n```",
        "```json\n{}\n```\ntrailing prose",
        "```json\n{}\n```\n```json\n{}\n```",
        "```json\n{}\ntrailing prose",
        '```json\n{{"directions": [',
        "\n\n```json\n{}",
    ],
)
def test_prose_and_multiple_fences_are_not_accepted(content):
    with pytest.raises(ValueError):
        parse_directions(content.format(packet(), packet()), count=2, parent_id="n000")


def test_existing_fenced_failure_is_reparsed_without_another_planner_call(
    tmp_path, monkeypatch
):
    client, evaluator = Client(), Evaluator()
    client.planner_response = "\n\n```json\n" + packet() + "\n```\n"
    parser = planning.parse_directions

    def strict_parser(content, **kwargs):
        json.loads(content)  # Simulate the original parser rejecting the fence.
        return parser(content, **kwargs)

    with monkeypatch.context() as legacy:
        legacy.setattr(planning, "parse_directions", strict_parser)
        legacy.setattr(planning, "_automatic_retry_reason", lambda result: None)
        with pytest.raises(BuildInfrastructureError, match="invalid planner"):
            build(tmp_path, client=client, evaluator=evaluator)
    root = tmp_path / "runs/mock-planned/nodes/n000/planning"
    response_before = (root / "attempts/0001/response.md").read_bytes()
    tree, directory = build(tmp_path, client=client, evaluator=evaluator)
    assert len(client.plans) == 1
    assert (root / "attempts/0001/response.md").read_bytes() == response_before
    assert len(read_json(root / "plan.json")["attempts"]) == 1
    result = read_json(root / "attempts/0001/result.json")
    assert result["status"] == "PASS" and result["local_reparse"] is True
    assert result["validation_history"][0]["error_type"] == "JSONDecodeError"
    assert tree["resources"]["planning"]["requests"] == 1
    assert validate_tree(directory, repo_root=tmp_path)
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    assert load_tree(frozen)


@pytest.mark.parametrize(
    "field", ["hypothesis", "rationale", "implementation_instructions"]
)
def test_planner_text_fields_allow_3000_characters_without_truncation(field):
    raw = json.loads(packet())
    raw["directions"][0][field] = "x" * 3000
    result = parse_directions(json.dumps(raw), count=2, parent_id="n000")
    assert result[0][field] == "x" * 3000
    raw["directions"][0][field] += "x"
    with pytest.raises(ValueError, match=f"invalid direction {field}"):
        parse_directions(json.dumps(raw), count=2, parent_id="n000")


def test_planner_title_still_limited_to_120_characters():
    raw = json.loads(packet())
    raw["directions"][0]["title"] = "x" * 121
    with pytest.raises(ValueError, match="invalid direction title"):
        parse_directions(json.dumps(raw), count=2, parent_id="n000")


def test_legacy_prompt_checkpoint_recovers_long_complete_response_without_api_retry(
    tmp_path, monkeypatch
):
    from nir_stage2.planner_prompts import LEGACY_PLANNER_INSTRUCTION

    client, evaluator = Client(), Evaluator()
    raw = json.loads(packet())
    raw["directions"][0]["implementation_instructions"] = "x" * 1702
    raw["directions"][1]["implementation_instructions"] = "y" * 1631
    client.planner_response = "\n\n```json\n" + json.dumps(raw) + "\n```"
    parser = planning.parse_directions

    def old_parser(content, **kwargs):
        json.loads(content)
        return parser(content, **kwargs)

    with monkeypatch.context() as legacy:
        legacy.setitem(
            planning.PLANNER_INSTRUCTIONS, "current", LEGACY_PLANNER_INSTRUCTION
        )
        legacy.setattr(planning, "parse_directions", old_parser)
        legacy.setattr(planning, "_automatic_retry_reason", lambda result: None)
        with pytest.raises(BuildInfrastructureError, match="invalid planner"):
            build(tmp_path, client=client, evaluator=evaluator)
    root = tmp_path / "runs/mock-planned"
    original_response = (
        root / "nodes/n000/planning/attempts/0001/response.md"
    ).read_bytes()
    tree, directory = build(tmp_path, client=client, evaluator=evaluator)
    assert len(client.plans) == 1
    assert evaluator.calls == ["n000", "n001", "n002"]
    assert (root / "planner_template.md").read_text() == LEGACY_PLANNER_INSTRUCTION
    assert (
        root / "nodes/n000/planning/attempts/0001/response.md"
    ).read_bytes() == original_response
    result = read_json(root / "nodes/n000/planning/attempts/0001/result.json")
    assert result["local_reparse"] is True
    assert result["validation_history"][0]["error_type"] == "JSONDecodeError"
    assert validate_tree(directory, repo_root=tmp_path)
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    assert load_tree(frozen)


def test_old_prompt_tree_resumes_without_mixing_new_examples(tmp_path, monkeypatch):
    from nir_stage2 import prompts
    from nir_stage2.planner_prompts import LEGACY_PLANNER_INSTRUCTION

    client, evaluator = Client(), Evaluator()
    cfg = config(tmp_path, depth=2)
    create = client.create

    def interrupt_second_packet(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        if prompt.startswith("# Planning contract") and client.plans:
            raise RuntimeError("simulated process interruption")
        return create(**kwargs)

    with monkeypatch.context() as patch:
        patch.setitem(
            prompts.RESPONSE_CONTRACTS, "current", prompts.LEGACY_RESPONSE_CONTRACT
        )
        patch.setitem(
            planning.PLANNER_INSTRUCTIONS, "current", LEGACY_PLANNER_INSTRUCTION
        )
        patch.setattr(client, "create", interrupt_second_packet)
        with pytest.raises(RuntimeError, match="simulated process interruption"):
            build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)

    directory = tmp_path / "runs/mock-planned"
    saved = {
        p: p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
        and (
            p.parent.name in {"n000", "n001", "n002"} or p.name.endswith("template.md")
        )
    }
    tree, directory = build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert len(tree["nodes"]) == 7
    assert evaluator.calls == [f"n{i:03d}" for i in range(7)]
    assert len(client.plans) == 3
    for path, content in saved.items():
        assert path.read_bytes() == content
    for node in tree["nodes"][1:]:
        prompt = (directory / "nodes" / node["node_id"] / "prompt.md").read_text()
        assert prompt.endswith(prompts.LEGACY_RESPONSE_CONTRACT + "\n")
        assert "Response structure example" not in prompt
    assert (directory / "planner_template.md").read_text() == LEGACY_PLANNER_INSTRUCTION
    assert validate_tree(directory, repo_root=tmp_path)
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    assert load_tree(frozen)


def test_full_63_node_mock_tree_and_resume_freeze_resources(tmp_path):
    client, evaluator = Client(), Evaluator()
    cfg = config(tmp_path, depth=5)
    tree, directory = build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert tree["schema_version"] == 4
    assert len(tree["nodes"]) == 63
    assert len(client.plans) == 31
    assert len(client.calls) == 31 + 62
    assert len(evaluator.calls) == 63
    assert tree["resources"]["planning"]["requests"] == 31
    assert tree["resources"]["generation"]["requests"] == 62
    assert tree["resources"]["total"]["total_tokens"] == 93 * 30
    assert validate_tree(directory, repo_root=tmp_path)["schema_version"] == 4
    # Check separate model parameters and prompts on the actual mock requests.
    assert client.plans[0]["max_tokens"] == 8192
    assert all(r["response_format"] == {"type": "json_object"} for r in client.plans)
    candidate_calls = [c for c in client.calls if c not in client.plans]
    assert all(c["max_tokens"] == 32768 for c in candidate_calls)
    assert all("response_format" not in c for c in candidate_calls)
    assert "Ancestor path" not in candidate_calls[0]["messages"][0]["content"]
    assert "n000-d000" in candidate_calls[0]["messages"][0]["content"]
    assert "n000-d001" not in candidate_calls[0]["messages"][0]["content"]
    for path in directory.rglob("*"):
        if path.is_file():
            assert b"fixture-private-key" not in path.read_bytes()
            assert b"https://fixture.invalid" not in path.read_bytes()
    build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert len(client.calls) == 93 and len(evaluator.calls) == 63
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    assert not list(frozen.rglob("raw_generation.json"))
    source = load_tree(frozen)
    assert source.provenance["planning"]["settings"]["max_tokens"] == 8192
    assert len(source.planning_usage) == 31
    trajectory = simulate(source, make_policy("greedy"), budget=62, rng=Random(1))
    assert trajectory["events"][-1]["resources"] == tree["resources"]
    assert trajectory["events"][1]["resources"]["planning"]["requests"] == 1
    assert (
        trajectory["events"][2]["parent_id"] != "n000"
        or trajectory["events"][2]["resources"]["planning"]["requests"] == 1
    )
    with pytest.raises(BuildInfrastructureError, match="frozen"):
        build_tree(
            cfg,
            tree_id="mock-planned",
            artifact_root=tmp_path / "frozen",
            client=client,
            evaluator=evaluator,
        )


@pytest.mark.parametrize(
    "bad_response",
    ["malformed", "\n\n```json\n" + packet(), packet().replace("}, {", "}], [{")],
)
def test_bad_plan_is_durable_and_explicit_retry_keeps_old_attempt(
    tmp_path, bad_response
):
    client, evaluator = Client(), Evaluator()
    client.planner_response = bad_response
    with pytest.raises(BuildInfrastructureError, match="invalid planner"):
        build(tmp_path, client=client, evaluator=evaluator)
    assert len(client.calls) == 2 and evaluator.calls == ["n000"]
    assert not (tmp_path / "runs/mock-planned/nodes/n001").exists()
    with pytest.raises(BuildInfrastructureError, match="retry-planner"):
        build(tmp_path, client=client, evaluator=evaluator)
    assert len(client.calls) == 2
    client.planner_response = "valid"
    tree, directory = build(tmp_path, client=client, evaluator=evaluator, retry="n000")
    packet = read_json(directory / "nodes/n000/planning/plan.json")
    assert len(packet["attempts"]) == 3
    assert packet["attempts"][1]["retry_reason"] == "response_format"
    assert "retry_reason" not in packet["attempts"][2]
    assert tree["resources"]["planning"]["requests"] == 3
    assert tree["resources"]["planning"]["input_tokens"] == 30
    assert all(
        a["response_format"] == {"type": "json_object"} for a in packet["attempts"]
    )
    for attempt in packet["attempts"]:
        result = read_json(
            directory / "nodes/n000/planning" / attempt["directory"] / "result.json"
        )
        assert result["response_format"] == {"type": "json_object"}
    assert validate_tree(directory, repo_root=tmp_path)
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    source = load_tree(frozen)
    t = simulate(source, make_policy("greedy"), budget=2, rng=Random())
    assert t["events"][1]["resources"]["planning"]["requests"] == 3
    assert t["events"][2]["resources"]["planning"]["requests"] == 3
    with pytest.raises(BuildInfrastructureError, match="erroneous"):
        build(tmp_path, client=client, evaluator=evaluator, retry="n000")


def test_saved_raw_plan_survives_interrupted_parse(tmp_path, monkeypatch):
    client, evaluator = Client(), Evaluator()
    parser = planning.parse_directions

    def interrupt(*args, **kwargs):
        raise RuntimeError("crash before parsing")

    monkeypatch.setattr(planning, "parse_directions", interrupt)
    with pytest.raises(RuntimeError, match="crash"):
        build(tmp_path, client=client, evaluator=evaluator)
    monkeypatch.setattr(planning, "parse_directions", parser)
    build(tmp_path, client=client, evaluator=evaluator)
    assert len(client.plans) == 1


@pytest.mark.parametrize(
    "revision", ["current", "flexible", "flexible-v2", "flexible-v3"]
)
def test_debug_context_uses_only_own_history_and_fixed_sibling_packet(
    tmp_path, revision
):
    client = Client()
    cfg = config(tmp_path, depth=2)
    tree, directory = build(
        tmp_path,
        cfg=replace(cfg, prompt=replace(cfg.prompt, revision=revision)),
        client=client,
        evaluator=Evaluator(fail_nodes=("n001",)),
    )
    root_packet = read_json(directory / "nodes/n000/planning/plan.json")
    assert [d["direction_id"] for d in root_packet["directions"]] == [
        "n000-d000",
        "n000-d001",
    ]
    assert (
        read_json(directory / "nodes/n002/generation.json")["direction"]
        == root_packet["directions"][1]
    )
    n001_prompt = (
        directory / "nodes/n001/planning/attempts/0001/prompt.md"
    ).read_text()
    assert "repair this bug" in n001_prompt and "EXECUTION_ERROR" in n001_prompt
    if revision == "flexible":
        assert "For a failed parent, propose repairs" in n001_prompt
    if revision == "flexible-v2":
        assert "For a failed parent, diagnose the failing operation" in n001_prompt
    if revision == "flexible-v3":
        assert (
            "For a failed parent, first identify the failing operation" in n001_prompt
        )
    history = planning.history_for_parent(directory, tree, "n001")
    assert [n["node_id"] for n in history] == ["n000", "n001"]
    assert "n002" not in n001_prompt
    assert "Selected parent failure" in (directory / "nodes/n003/prompt.md").read_text()
    for entry in history:
        assert len(entry["summary"]) <= 400
    assert validate_tree(directory, repo_root=tmp_path)


def test_root_check_cases_reject_unreleased_dates_before_generation(tmp_path):
    class CaseClient(Client):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if not prompt.startswith("# Planning contract"):
                assert "# Selected forecast check input" in prompt
                return result
            data = json.loads(packet())
            for direction in data["directions"]:
                direction["check"] = {
                    "case_id": "short_lag",
                    "observation_dates": [
                        "2024-11-16" if len(self.plans) == 1 else "2024-11-09"
                    ],
                    "expected": "Use the most recent released row.",
                }
            result.choices[0].message.content = json.dumps(data)
            return result

    client = CaseClient()
    evaluator = Evaluator()
    cfg = config(tmp_path)
    cfg = replace(cfg, prompt=replace(cfg.prompt, revision=CONTROL_CASE_REVISION))
    run_dir = tmp_path / "runs/mock-planned"
    (run_dir / "nodes/n000").mkdir(parents=True)
    baseline, _ = Evaluator()(
        run_dir / "nodes/n000/candidate.py",
        None,
        image="fixture",
        artifact_root=run_dir,
    )
    atomic_write_json(
        run_dir / "nodes/n000/validation.json",
        compact_validation(baseline),
    )
    tree, directory = build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert tree["summary"]["successful_candidates"] == 2
    cases = read_json(directory / "data_overview.json")[CONTROL_CASES]
    assert {name: case["target_lag_days"] for name, case in cases.items()} == {
        "short_lag": 14,
        "long_lag": 203,
    }
    plan = read_json(directory / "nodes/n000/planning/plan.json")
    assert plan["attempts"][1]["retry_reason"] == "response_format"
    assert plan["directions"][0]["check"]["observation_dates"] == ["2024-11-09"]
    assert evaluator.calls == ["n001", "n002"]
    assert len(client.plans) == 2 and len(client.calls) == 4
    assert validate_tree(directory)["pilot_status"] == "PASS"
    build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert len(client.calls) == 4


def test_root_analysis_starts_models_without_baseline_and_resumes(tmp_path):
    summary = "A short observation lag supports recent dynamics."

    class CaseClient(Client):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if not prompt.startswith("# Planning contract"):
                return result
            data = json.loads(packet())
            for direction in data["directions"]:
                direction["check"] = {
                    "case_id": "short_lag",
                    "observation_dates": ["2024-11-09"],
                    "expected": "Use the most recently released row.",
                }
            if "# Complete released history for short_lag" in prompt:
                # The first response has the descendant schema and must be retried.
                if len(self.plans) > 1:
                    data["data_analysis"] = summary
            result.choices[0].message.content = json.dumps(data)
            return result

    cfg = config(tmp_path, depth=2)
    cfg = replace(cfg, prompt=replace(cfg.prompt, revision=ROOT_ANALYSIS_REVISION))
    client, evaluator = CaseClient(), Evaluator(fail_nodes=("n001",))
    tree, directory = build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    root = directory / "nodes/n000"
    initial_plan = read_json(root / "planning/plan.json")
    assert initial_plan["data_analysis"] == summary
    assert initial_plan["attempts"][1]["retry_reason"] == "response_format"
    initial_prompt = (root / "planning/attempts/0002/prompt.md").read_text()
    assert "2024-11-09,2516" in initial_prompt
    assert "Complete released history for long_lag" in initial_prompt
    assert "Selected parent" not in initial_prompt
    assert str(BASELINE_MAE) not in initial_prompt
    assert evaluator.calls[0] == "n000"
    for node in tree["nodes"][1:3]:
        assert node["operator"] == "draft"
        prompt = (directory / node["artifacts"]["prompt"]).read_text()
        assert summary in prompt and "2024-11-09,2516" in prompt
        assert "Selected parent" not in prompt
        assert str(BASELINE_MAE) not in prompt
    later_prompt = (
        directory / "nodes/n001/planning/attempts/0001/prompt.md"
    ).read_text()
    assert "repair this bug" in later_prompt
    assert "Selected parent source" in later_prompt
    assert tree["nodes"][3]["operator"] == "debug"
    assert tree["nodes"][5]["operator"] == "improve"
    assert validate_tree(directory)
    frozen = freeze_tree(directory, destination_root=tmp_path / "frozen")
    assert load_tree(frozen)
    calls = len(client.calls)
    build(tmp_path, cfg=cfg, client=client, evaluator=evaluator)
    assert len(client.calls) == calls


EXPERT = ExpertPlannerSettings("deepseek/deepseek-v4.1-flash-1017", "pareto-inference")


def expert_config(tmp_path, depth=1):
    cfg = config(tmp_path, depth)
    return replace(
        cfg,
        prompt=replace(cfg.prompt, revision=ROOT_ANALYSIS_REVISION),
        planner_expert=EXPERT,
    )


class ExpertClient(Client):
    def __init__(self, fail):
        super().__init__()
        self.fail = fail

    def create(self, **kwargs):
        result = super().create(**kwargs)
        prompt = kwargs["messages"][0]["content"]
        if not prompt.startswith("# Planning contract"):
            return result
        result.usage.cost = 0.25
        choice = result.choices[0]
        failure = self.fail(len(self.plans), kwargs)
        if failure is not None:
            choice.finish_reason, choice.message.content = failure
            return result
        payload = json.loads(packet(int(re.search(r"K = (\d+)", prompt)[1])))
        if "Complete released history for short_lag" in prompt:
            payload["data_analysis"] = "Analyze the available history."
        for direction in payload["directions"]:
            direction["check"] = {
                "case_id": "short_lag",
                "observation_dates": ["2024-11-09"],
                "expected": "Use the latest row.",
            }
        choice.message.content = json.dumps(payload)
        return result


def test_full_root_analysis_profile_replays_wide_root_with_recorded_costs(tmp_path):
    class CostClient(ExpertClient):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if not prompt.startswith("# Planning contract"):
                result.usage.cost = 0.125
            return result

    env = tmp_path / ".env"
    env.write_text(
        "router_ai_token=fixture-private-key\nrouter_ai_adress=https://fixture.invalid/api/v1\n"
    )
    cfg = load_stage2_config(
        env_file=env,
        settings_file=ROOT / "config/stage2/prompt-root-analysis-full.toml",
        repo_root=tmp_path,
    )
    client = CostClient(
        lambda number, _: ("length", '{"directions":') if number <= 2 else None
    )
    tree, directory = build(tmp_path, cfg=cfg, client=client)
    assert cfg.tree.maximum_nodes == len(tree["nodes"]) == 94
    assert tree["nodes"][0]["children"] == ["n001", "n002", "n003"]
    assert tree["nodes"][1]["children"] == ["n004", "n005"]
    root = read_json(directory / "nodes/n000/planning/plan.json")
    assert [attempt["trigger"] for attempt in root["attempts"]] == [
        "initial",
        "primary_retry",
        "planning_failure",
    ]
    assert len(root["directions"]) == 3
    assert tree["resources"]["planning"]["requests"] == 48
    assert tree["resources"]["planning"]["cost_rub"] == 48 * 0.25
    assert tree["resources"]["generation"]["cost_rub"] == 93 * 0.125
    assert tree["resources"]["total"]["cost_rub_coverage"] == len(client.calls) == 141
    assert validate_tree(directory) == tree
    build(tmp_path, cfg=cfg, client=client)
    assert len(client.calls) == 141
    source = load_tree(freeze_tree(directory, destination_root=tmp_path / "frozen"))
    assert source.root_branch_factor == 3
    trajectory = simulate(source, make_policy("greedy"), budget=93, rng=Random(1))
    assert trajectory["actual_budget"] == 93
    assert trajectory["events"][-1]["resources"] == tree["resources"]


@pytest.mark.parametrize(
    ("location", "name", "baseline"),
    [
        ("06", "California", 525.7714285714286),
        ("48", "Texas", 514.2857142857143),
        ("12", "Florida", 407.74285714285713),
        ("17", "Illinois", 275.22857142857146),
    ],
)
def test_regional_tree_resume_and_freeze(tmp_path, location, name, baseline):
    from nir_stage1.prepare import DATA_PATH, load_verified_dataset
    from nir_stage2.pipeline import _baseline_mae
    from nir_stage2.prompts import build_data_overview

    dataset = load_verified_dataset(DATA_PATH.parent / location / DATA_PATH.name)
    cases = build_data_overview(dataset, include_control_cases=True)[CONTROL_CASES]
    allowed_date = cases["short_lag"]["recent_rows"][-1]["date"]

    class RegionalClient(ExpertClient):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if prompt.startswith("# Planning contract"):
                payload = json.loads(result.choices[0].message.content)
                for direction in payload["directions"]:
                    direction["check"]["observation_dates"] = [allowed_date]
                result.choices[0].message.content = json.dumps(payload)
            return result

    class RegionalEvaluator(Evaluator):
        def __call__(self, program, dataset, **kwargs):
            report, path = super().__call__(program, dataset, **kwargs)
            if program.parent.name == "n000":
                report["mae"] = _baseline_mae(cfg)
            return report, path

    cfg = replace(expert_config(tmp_path, depth=2), location=location)
    client = RegionalClient(lambda *_: None)
    tree, directory = build(
        tmp_path, cfg=cfg, client=client, evaluator=RegionalEvaluator()
    )
    assert tree["task"]["location"] == location
    assert tree["readiness"]["baseline_mae"] == pytest.approx(baseline)
    assert f"{name} influenza" in client.plans[0]["messages"][0]["content"]
    count = len(client.calls)
    build(tmp_path, cfg=cfg, client=client, evaluator=RegionalEvaluator())
    assert len(client.calls) == count
    with pytest.raises(
        BuildInfrastructureError, match="checkpoint data overview changed"
    ):
        build(tmp_path, cfg=replace(cfg, location="US"), client=client)
    assert load_tree(freeze_tree(directory, destination_root=tmp_path / "frozen"))


def test_new_york_litellm_expert_fallback_and_resume(tmp_path):
    from nir_stage1.prepare import DATA_PATH, load_verified_dataset
    from nir_stage2.pipeline import _baseline_mae
    from nir_stage2.prompts import build_data_overview

    dataset = load_verified_dataset(DATA_PATH.parent / "36" / DATA_PATH.name)
    cases = build_data_overview(dataset, include_control_cases=True)[CONTROL_CASES]
    allowed_date = cases["short_lag"]["recent_rows"][-1]["date"]

    class NewYorkClient(ExpertClient):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if (
                prompt.startswith("# Planning contract")
                and result.choices[0].message.content
            ):
                payload = json.loads(result.choices[0].message.content)
                for direction in payload["directions"]:
                    direction["check"]["observation_dates"] = [allowed_date]
                result.choices[0].message.content = json.dumps(payload)
            return result

    class NewYorkEvaluator(Evaluator):
        def __call__(self, program, dataset, **kwargs):
            report, path = super().__call__(program, dataset, **kwargs)
            if program.parent.name == "n000":
                report["mae"] = _baseline_mae(cfg)
            if program.parent.name == "n001":
                for fold in report["folds"]:
                    fold["prediction"] = 0.0
            return report, path

    env = tmp_path / ".env"
    env.write_text(
        "lite_llm_token=fixture-private-key\nserver_address=https://fixture.invalid/v1\n"
    )
    cfg = load_stage2_config(
        env_file=env,
        settings_file=ROOT
        / "config/stage2/prompt-root-analysis-new-york-litellm-pilot.toml",
        repo_root=tmp_path,
    )
    cfg = replace(cfg, llm_workers=1, docker_workers=1)
    client = NewYorkClient(lambda number, _: ("stop", "") if number == 1 else None)
    tree, directory = build(
        tmp_path, cfg=cfg, client=client, evaluator=NewYorkEvaluator()
    )
    assert tree["task"]["location"] == "36"
    assert tree["readiness"]["baseline_mae"] == pytest.approx(370.45714285714286)
    assert "New York influenza" in client.plans[0]["messages"][0]["content"]
    assert client.plans[0]["model"] == client.plans[1]["model"] == "qwen3.8-27b"
    assert client.plans[0]["reasoning_effort"] == "low"
    assert client.plans[0]["max_tokens"] == 16384
    assert client.plans[1]["reasoning_effort"] == "xhigh"
    assert client.plans[1]["max_tokens"] == 32768
    stagnation = read_json(directory / "nodes/n001/planning/plan.json")
    assert stagnation["attempts"][0]["trigger"] == "stagnation"
    assert stagnation["attempts"][0]["request"]["model"] == "qwen3.8-27b"
    assert stagnation["attempts"][0]["request"]["reasoning_effort"] == "xhigh"
    assert tree["resources"]["total"]["cost_rub"] is None
    assert tree["resources"]["total"]["cost_rub_coverage"] == 0
    count = len(client.calls)
    build(tmp_path, cfg=cfg, client=client, evaluator=NewYorkEvaluator())
    assert len(client.calls) == count
    assert load_tree(freeze_tree(directory, destination_root=tmp_path / "frozen"))


@pytest.mark.parametrize(
    ("failures", "triggers"),
    [
        ([], ["initial"]),
        ([("stop", "")], ["initial", "planning_failure"]),
        (
            [("length", "short"), ("stop", "{}")],
            ["initial", "primary_retry", "planning_failure"],
        ),
        (
            [("stop", "{}"), ("stop", "{}")],
            ["initial", "primary_retry", "planning_failure"],
        ),
    ],
)
def test_expert_uses_saved_failure_reason_and_cost(tmp_path, failures, triggers):
    client = ExpertClient(
        lambda index, _: failures[index - 1] if index <= len(failures) else None
    )
    cfg = expert_config(tmp_path)
    tree, directory = build(tmp_path, cfg=cfg, client=client)
    folder = directory / "nodes/n000/planning"
    saved = read_json(folder / "plan.json")
    assert [entry["trigger"] for entry in saved["attempts"]] == triggers
    expected_model = EXPERT.routed_model if failures else cfg.llm.llm_model
    assert client.plans[-1]["model"] == expected_model
    assert client.plans[-1]["max_tokens"] == (16384 if failures else 8192)
    assert all(
        call["model"] == cfg.llm.llm_model
        for call in client.calls
        if call not in client.plans
    )
    last = saved["attempts"][-1]
    attempt = folder / last["directory"]
    result = read_json(attempt / "result.json")
    assert result["request"] == last["request"]
    assert result["cost_rub"] == 0.25
    assert validate_tree(directory) == tree
    frozen = freeze_tree(directory, destination_root=tmp_path / "frozen")
    assert load_tree(frozen)
    if failures:
        saved["attempts"][-1]["request"]["model"] = "replaced"
        atomic_write_json(folder / "plan.json", saved)
        with pytest.raises(
            TreeValidationError, match="expert-planner attempt provenance"
        ):
            validate_tree(directory)


def corrective_config(tmp_path, depth=1):
    cfg = expert_config(tmp_path, depth)
    return replace(
        cfg,
        planner_expert=replace(
            EXPERT,
            reasoning_effort="medium",
            retry_invalid_packet=True,
            retry_max_tokens=24576,
            send_temperature=False,
        ),
    )


@pytest.mark.parametrize(
    ("failure", "reason", "limit", "diagnostic_detail"),
    [
        ("length", "output_truncated", 24576, None),
        ("syntax", "invalid_json", 16384, ("line", 1)),
        ("empty", "empty_response", 16384, None),
        ("analysis", "response_format", 16384, ("actual_characters", 1054)),
        (
            "dates",
            "response_format",
            16384,
            ("field", "directions[0].check.observation_dates"),
        ),
    ],
)
def test_expert_corrective_retry_with_precise_diagnostics(
    tmp_path, failure, reason, limit, diagnostic_detail
):
    class CorrectiveClient(ExpertClient):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            prompt = kwargs["messages"][0]["content"]
            if prompt.startswith("# Planning contract") and len(self.plans) == 2:
                choice = result.choices[0]
                payload = json.loads(choice.message.content)
                if failure == "analysis":
                    payload["data_analysis"] = "Long context." * 81 + "x"
                    assert len(payload["data_analysis"]) == 1054
                    choice.message.content = json.dumps(payload)
                elif failure == "dates":
                    payload["directions"][0]["check"]["observation_dates"] = [
                        "2024-11-16"
                    ]
                    choice.message.content = json.dumps(payload)
                elif failure == "empty":
                    choice.message.content = ""
                else:
                    choice.message.content = '{"directions":'
                    if failure == "length":
                        choice.finish_reason = "length"
            return result

    client = CorrectiveClient(lambda number, _: ("stop", "") if number == 1 else None)
    cfg = corrective_config(tmp_path)
    _, directory = build(tmp_path, cfg=cfg, client=client)
    folder = directory / "nodes/n000/planning"
    saved = read_json(folder / "plan.json")
    first, expert, retry = saved["attempts"]
    assert first["role"] == "primary"
    assert (
        expert["trigger"] == "planning_failure" and retry["trigger"] == "expert_retry"
    )
    assert client.plans[1]["max_tokens"] == 16384
    assert client.plans[2]["max_tokens"] == limit
    assert retry["diagnostic"]["reason"] == reason
    if diagnostic_detail:
        key, value = diagnostic_detail
        assert retry["diagnostic"][key] == value
    if failure == "dates":
        assert "2024-11-09" in retry["diagnostic"]["allowed_dates"]
        assert "2024-11-16" not in retry["diagnostic"]["allowed_dates"]
    retry_prompt = client.plans[2]["messages"][0]["content"]
    assert "# Corrective planning attempt" in retry_prompt
    assert ("previous visible response" in retry_prompt) == (
        reason == "response_format"
    )
    assert all("temperature" not in request for request in client.plans[1:])
    assert all(
        request["model"] == cfg.llm.llm_model and "temperature" in request
        for request in client.calls
        if request not in client.plans
    )
    assert validate_tree(directory)
    assert load_tree(freeze_tree(directory, destination_root=tmp_path / "frozen"))


@pytest.mark.parametrize("corrective", [False, True])
def test_expert_resume_reuses_raw_response(tmp_path, monkeypatch, corrective):
    cfg = corrective_config(tmp_path) if corrective else expert_config(tmp_path)
    accepted_attempt = 3 if corrective else 2
    client = ExpertClient(
        lambda number, _: ("stop", "") if number < accepted_attempt else None
    )
    parse = planning._parse_plan_fields

    def interrupted(*args, **kwargs):
        if len(client.plans) == accepted_attempt:
            raise RuntimeError("interrupted after checkpoint")
        return parse(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(planning, "_parse_plan_fields", interrupted)
        with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
            build(tmp_path, cfg=cfg, client=client)
    _, directory = build(tmp_path, cfg=cfg, client=client)
    assert len(client.plans) == accepted_attempt
    assert validate_tree(directory)


@pytest.mark.parametrize("corrective", [False, True])
def test_failed_expert_supports_explicit_primary_recovery(tmp_path, corrective):
    cfg = corrective_config(tmp_path) if corrective else expert_config(tmp_path)
    failed_attempts = 3 if corrective else 2
    client = ExpertClient(
        lambda count, _: (
            ("stop", "")
            if count == 1
            else ("stop", "{}") if count <= failed_attempts else None
        )
    )
    with pytest.raises(BuildInfrastructureError, match="use --retry-planner n000"):
        build(tmp_path, cfg=cfg, client=client)
    with pytest.raises(BuildInfrastructureError, match="use --retry-planner n000"):
        build(tmp_path, cfg=cfg, client=client)
    assert len(client.plans) == failed_attempts
    _, directory = build(tmp_path, cfg=cfg, client=client, retry="n000")
    saved = read_json(directory / "nodes/n000/planning/plan.json")
    expected = ["initial", "planning_failure"]
    if corrective:
        expected.append("expert_retry")
    assert [entry["trigger"] for entry in saved["attempts"]] == [*expected, "manual"]
    assert client.plans[-1]["model"] == cfg.llm.llm_model
    assert validate_tree(directory)


@pytest.mark.parametrize("corrective", [False, True])
def test_stagnating_branch_uses_expert_then_returns_to_primary(tmp_path, corrective):
    class DuplicateEvaluator(Evaluator):
        def __call__(self, program, *args, **kwargs):
            report, path = super().__call__(program, *args, **kwargs)
            if program.parent.name == "n001":
                report["mae"] = BASELINE_MAE
                for fold in report["folds"]:
                    fold["prediction"] = 0.0
            return report, path

    cfg = (
        corrective_config(tmp_path, depth=2)
        if corrective
        else expert_config(tmp_path, depth=2)
    )
    client = ExpertClient(
        lambda _, request: (
            ("stop", "{}") if request["model"] == EXPERT.routed_model else None
        )
    )
    _, directory = build(
        tmp_path, cfg=cfg, client=client, evaluator=DuplicateEvaluator()
    )
    packet = read_json(directory / "nodes/n001/planning/plan.json")
    expected = ["stagnation", "expert_retry"] if corrective else ["stagnation"]
    assert [entry["trigger"] for entry in packet["attempts"]] == [
        *expected,
        "after_expert",
    ]
    assert packet["attempts"][0]["diagnostic"] == {
        "reason": "repeated_predictions",
        "ancestor_id": "n000",
    }
    ordinary = read_json(directory / "nodes/n002/planning/plan.json")
    assert [entry["trigger"] for entry in ordinary["attempts"]] == ["initial"]
    assert validate_tree(directory)


def test_stagnation_requires_two_adjacent_non_improving_successes(tmp_path):
    nodes = []
    for index, (status, mae) in enumerate(
        (("PASS", 100), ("PASS", 110), ("PASS", 110))
    ):
        node_id = f"n{index:03d}"
        nodes.append(
            {
                "node_id": node_id,
                "parent_id": f"n{index - 1:03d}" if index else None,
                "status": status,
            }
        )
        atomic_write_json(
            tmp_path / "nodes" / node_id / "validation.json",
            {"status": status, "mae": mae, "prediction_vector_sha256": str(index)},
        )
    tree = {"nodes": nodes}
    assert stagnation_context(tmp_path, tree, "n001") is None
    assert stagnation_context(tmp_path, tree, "n002")["reason"] == "mae_stagnation"
    path = tmp_path / "nodes/n001/validation.json"
    result = read_json(path)
    atomic_write_json(path, {**result, "status": "ERROR", "mae": None})
    assert stagnation_context(tmp_path, tree, "n002") is None


def test_generation_error_parent_retains_direction_in_planning_history(tmp_path):
    client = Client()
    client.invalid_candidate = True
    tree, directory = build(tmp_path, cfg=config(tmp_path, depth=2), client=client)
    assert tree["summary"]["generation_errors"] == 6
    prompt = (directory / "nodes/n001/planning/attempts/0001/prompt.md").read_text()
    assert "invalid candidate response" in prompt
    assert "Hypothesis 0" in prompt
    assert validate_tree(directory, repo_root=tmp_path)


def test_resume_rejects_planner_parameter_changes(tmp_path):
    build(tmp_path)
    with pytest.raises(BuildInfrastructureError, match="planning"):
        build(
            tmp_path,
            cfg=replace(config(tmp_path), planner=PlannerSettings(max_tokens=4096)),
        )


def test_unknown_usage_keeps_candidate_valid_and_does_not_double_count_reasoning(
    tmp_path,
):
    client = Client()
    client.usage = False
    tree, directory = build(tmp_path, client=client)
    assert tree["pilot_status"] == "PASS"
    usage = tree["resources"]["total"]
    assert usage["requests"] == 3 and usage["input_tokens"] is None
    assert usage["known_input_tokens"] == 0 and usage["input_tokens_coverage"] == 0
    assert usage["cost_usd"] is None
    assert usage["cost_rub"] is None and usage["cost_rub_coverage"] == 0
    totals = resource_groups(
        [RequestUsage(10, 20, 15, 1, cost_rub=0.25)],
        [RequestUsage(None, 30, None, 2)],
    )
    assert totals["total"]["output_tokens"] == 50
    assert totals["total"]["total_tokens"] is None
    assert totals["total"]["known_cost_rub"] == 0.25
    assert totals["total"]["cost_rub_coverage"] == 1
    assert totals["total"]["cost_rub"] is None


@pytest.mark.parametrize("target", ["packet", "direction", "template", "resources"])
def test_validator_detects_planning_tampering(tmp_path, target):
    tree, directory = build(tmp_path)
    if target == "packet":
        path = directory / "nodes/n000/planning/plan.json"
        data = read_json(path)
        data["directions"][0]["hypothesis"] = "tampered"
        atomic_write_json(path, data)
    elif target == "direction":
        path = directory / "nodes/n001/generation.json"
        data = read_json(path)
        data["direction_sha256"] = "wrong"
        atomic_write_json(path, data)
    elif target == "template":
        (directory / "planner_template.md").write_text("modified")
    else:
        tree["resources"]["planning"]["requests"] = 999
        atomic_write_json(directory / "tree.json", tree)
    with pytest.raises(TreeValidationError, match="planning"):
        validate_tree(directory, repo_root=tmp_path)


def test_transport_retries_are_reused_and_exhaustion_can_resume(tmp_path, monkeypatch):
    from nir_stage2 import generator

    sleeps = []
    transport = generator.request_generation
    # Avoid real backoff sleeps while retaining request_generation's retry logic.
    monkeypatch.setattr(
        generator,
        "request_generation",
        lambda *a, **k: transport(*a, **k, sleep=sleeps.append),
    )
    client, evaluator = Client(), Evaluator()
    real_create = client.create
    count = 0

    def failing(**kwargs):
        nonlocal count
        count += 1
        if count <= 3:
            raise openai.APIConnectionError(
                request=httpx.Request("POST", "https://fixture.invalid")
            )
        return real_create(**kwargs)

    client.create = failing
    with pytest.raises(BuildInfrastructureError, match="planner API failure"):
        build(tmp_path, client=client, evaluator=evaluator)
    assert count == 3 and sleeps == [1.0, 5.0]
    assert evaluator.calls == ["n000"]
    tree, directory = build(tmp_path, client=client, evaluator=evaluator)
    assert tree["resources"]["planning"]["requests"] == 2
    assert tree["resources"]["planning"]["input_tokens_coverage"] == 1
    assert tree["resources"]["planning"]["input_tokens"] is None
    assert validate_tree(directory, repo_root=tmp_path)


def test_schema_v4_comparison_and_order_diagnostics_charge_packets_once(tmp_path):
    from nir_search.order_sensitivity import run_sensitivity

    tree, directory = build(tmp_path)
    frozen = freeze_tree(
        directory, destination_root=tmp_path / "frozen", repo_root=tmp_path
    )
    source = load_tree(frozen)
    check_compatible((source, replace(source, tree_id="another")))
    with pytest.raises(ValueError, match="incompatible"):
        check_compatible(
            (
                source,
                replace(
                    source,
                    tree_id="another",
                    provenance={**source.provenance, "planning": {}},
                ),
            )
        )
    reverse = reorder_children(source, mode="reverse")
    t = simulate(reverse, make_policy("greedy"), budget=2, rng=Random())
    assert t["events"][1]["revealed_node"]["node_id"] == "n002"
    for event in t["events"][1:]:
        assert event["resources"]["planning"]["requests"] == 1
    config = ComparisonConfig((frozen,), ("greedy", "random"), (1, 2), (0, 1))
    result = run_comparison(
        config,
        experiment_id="schema4",
        artifact_root=tmp_path / "compare",
        progress=lambda s: None,
    )
    assert "Запросы планирования" in (result / "report.md").read_text()
    import csv

    with (result / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["planning_requests"] == "1" for r in rows)
    assert all(r["generation_requests"] == r["budget"] for r in rows)
    diag = run_sensitivity(
        config,
        experiment_id="schema4-order",
        artifact_root=tmp_path / "compare",
        random_orders=2,
        policy_seeds=2,
        progress=lambda s: None,
    )
    with (diag / "runs.csv").open() as f:
        assert all(r["planning_requests"] == "1" for r in csv.DictReader(f))


def test_checkpoint_checksum_is_checked_before_model_requests(tmp_path):
    client = Client()
    _, directory = build(tmp_path, client=client)
    calls = len(client.calls)
    (directory / "nodes/n001/candidate.py").write_text("modified")
    with pytest.raises(BuildInfrastructureError, match="checkpoint checksum"):
        build(tmp_path, client=client)
    assert len(client.calls) == calls


def test_planner_empty_content_stops_without_code_generation(tmp_path):
    client = Client()
    client.planner_response = None
    with pytest.raises(BuildInfrastructureError, match="invalid planner"):
        build(tmp_path, client=client)
    directory = tmp_path / "runs/mock-planned"
    result = read_json(directory / "nodes/n000/planning/attempts/0001/result.json")
    assert result["error_category"] == "reasoning_budget_exhausted"
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("finish_reason", "category", "requests"),
    [("length", "output_truncated", 2), ("content_filter", "incomplete_response", 1)],
)
def test_planner_incomplete_finish_is_rejected_even_with_complete_json(
    tmp_path, finish_reason, category, requests
):
    client = Client()
    client.finish_reason = finish_reason
    with pytest.raises(BuildInfrastructureError, match=category):
        build(tmp_path, client=client)
    path = tmp_path / "runs/mock-planned/nodes/n000/planning/attempts/0001"
    result = read_json(path / "result.json")
    assert result["error_category"] == category
    assert result["finish_reason"] == finish_reason
    assert (path / "response.md").read_text() == packet()
    with pytest.raises(BuildInfrastructureError, match="retry-planner"):
        build(tmp_path, client=client)
    assert len(client.plans) == len(client.calls) == requests
    if requests == 2:
        assert read_json(path.parent / "0002/result.json")["finish_reason"] == "length"
        client.finish_reason = "stop"
        tree, _ = build(tmp_path, client=client, retry="n000")
        assert tree["resources"]["planning"]["requests"] == 3


@pytest.mark.parametrize("interrupt_after_first_attempt", [False, True])
@pytest.mark.parametrize(
    ("finish_reason", "retry_reason"),
    [("length", "output_truncated"), ("stop", "response_format")],
)
def test_invalid_plan_is_retried_once_and_both_attempts_count(
    tmp_path, monkeypatch, interrupt_after_first_attempt, finish_reason, retry_reason
):
    client, evaluator = Client(), Evaluator()
    create = client.create
    directions = json.loads(packet())["directions"]
    first_content = (
        '{"directions": ['
        if finish_reason == "length"
        else json.dumps({"directions": directions[:1], **directions[1]})
    )

    def fail_first_request(**kwargs):
        response = create(**kwargs)
        if len(client.calls) == 1:
            response.choices[0].finish_reason = finish_reason
            response.choices[0].message.content = first_content
        return response

    monkeypatch.setattr(client, "create", fail_first_request)
    if interrupt_after_first_attempt:
        run_attempt = planning._run_planner_attempt

        def stop_after_checkpoint(*args, **kwargs):
            run_attempt(*args, **kwargs)
            raise RuntimeError("interrupted after saving the attempt")

        with monkeypatch.context() as patch:
            patch.setattr(planning, "_run_planner_attempt", stop_after_checkpoint)
            with pytest.raises(RuntimeError, match="interrupted after saving"):
                build(tmp_path, client=client, evaluator=evaluator)
        assert evaluator.calls == ["n000"]
        assert len(client.calls) == 1

    tree, directory = build(tmp_path, client=client, evaluator=evaluator)
    assert client.plans[0] == client.plans[1]
    assert len(client.plans) == 2
    assert evaluator.calls == ["n000", "n001", "n002"]
    plan_dir = directory / "nodes/n000/planning"
    saved = read_json(plan_dir / "plan.json")
    assert saved["status"] == "PASS"
    assert saved["attempts"][1]["retry_reason"] == retry_reason
    assert (plan_dir / "attempts/0001/response.md").read_text() == first_content
    assert tree["resources"]["planning"]["requests"] == 2
    assert tree["resources"]["planning"]["output_tokens"] == 40
    assert validate_tree(directory, repo_root=tmp_path)


def test_profile_requires_planner_and_history_can_be_bounded(tmp_path):
    with pytest.raises(BuildInfrastructureError, match="require"):
        build(tmp_path, cfg=replace(config(tmp_path), planner=None))
    cfg = replace(
        config(tmp_path, depth=2),
        planner=PlannerSettings(history_max_nodes=1, history_entry_max_chars=40),
    )
    tree, directory = build(tmp_path, cfg=cfg)
    history = planning.history_for_parent(directory, tree, "n001")
    assert len(history) == 1 and history[0]["node_id"] == "n001"
    assert len(history[0]["summary"]) <= 40
