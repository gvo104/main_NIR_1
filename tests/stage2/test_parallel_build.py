from dataclasses import replace
from pathlib import Path
from random import Random
import re
import subprocess
import sys
from threading import Barrier, Event, Lock

import pytest

from nir_search.policies import make_policy
from nir_search.simulator import simulate
from nir_search.tree_source import load_tree
from nir_stage2.config import load_stage2_config
from nir_stage2.pipeline import BuildInfrastructureError, build_tree
from nir_stage2.tree import freeze_tree, read_json, validate_tree

from test_pipeline import FakeClient, FakeEvaluator, _config
from test_planning import Client, Evaluator, config

TIMEOUT = 8


class Activity:
    """Track in-flight work independently of its order of completion."""

    def __init__(self):
        self.lock = Lock()
        self.active = 0
        self.peak = 0

    def run(self, action):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            return action()
        finally:
            with self.lock:
                self.active -= 1


def test_parallel_build_overlaps_stages_and_saves_bfs(tmp_path):
    cfg = replace(config(tmp_path, depth=2), llm_workers=2, docker_workers=2)
    llm, docker = Activity(), Activity()
    generation_started = Barrier(2, timeout=TIMEOUT)
    planning_started = Barrier(2, timeout=TIMEOUT)
    evaluation_started = Event()
    second_node_saved = Event()
    completion = []
    evaluator = Evaluator(fail_nodes=("n001",))

    class OverlappingClient(Client):
        def create(self, **kwargs):
            def request():
                if kwargs.get("response_format") and self.plans:
                    planning_started.wait()
                match = re.search(
                    r"sample_id: (n00[12])\.", kwargs["messages"][0]["content"]
                )
                if match:
                    generation_started.wait()
                    if match[1] == "n002":
                        assert evaluation_started.wait(
                            TIMEOUT
                        ), "Docker did not overlap LLM"
                return super(OverlappingClient, self).create(**kwargs)

            return llm.run(request)

    def evaluate(program, dataset, **kwargs):
        def check():
            if program.parent.name == "n001":
                evaluation_started.set()
                assert second_node_saved.wait(TIMEOUT), "n002 did not finish first"
            return evaluator(program, dataset, **kwargs)

        return docker.run(check)

    def progress(message):
        if message.endswith((" PASS", " EXECUTION_ERROR")):
            completion.append(message.split("]", 1)[0].removeprefix("["))
        if message == "[n002] PASS":
            second_node_saved.set()

    client = OverlappingClient()
    tree, directory = build_tree(
        cfg,
        tree_id="parallel",
        artifact_root=tmp_path,
        client=client,
        evaluator=evaluate,
        progress=progress,
    )
    assert llm.peak == docker.peak == 2
    assert completion[:2] == ["n002", "n001"]
    assert len(client.plans) == 3 and len(client.calls) == 9
    assert tree["resources"]["planning"]["requests"] == 3
    assert [node["node_id"] for node in tree["nodes"]] == tree["node_order"]
    assert [node["operator"] for node in tree["nodes"][3:5]] == ["debug", "debug"]
    assert tree["nodes"][1]["children"] == ["n003", "n004"]
    validate_tree(directory)
    source = load_tree(freeze_tree(directory, destination_root=tmp_path / "frozen"))
    result = simulate(source, make_policy("greedy"), budget=6, rng=Random(0))
    assert result["actual_budget"] == 6


def test_parallel_checkpoint_resumes_with_different_limits(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "router_ai_token=fixture-token\nrouter_ai_address=https://fixture.invalid/api/v1\n"
    )
    profile = tmp_path / "stage2.toml"
    source = (
        Path(__file__).resolve().parents[2] / "config/stage2/prompt-revised-mini.toml"
    ).read_text()

    def load_profile(llm_workers, docker_workers):
        profile.write_text(
            source.replace(
                "[runtime]",
                f"[runtime]\nllm_workers = {llm_workers}\ndocker_workers = {docker_workers}",
            )
        )
        return load_stage2_config(
            env_file=env_file, settings_file=profile, repo_root=tmp_path
        )

    client, evaluator = Client(), Evaluator()
    sibling_saved = Event()

    def interrupt(program, dataset, **kwargs):
        if program.parent.name == "n001":
            assert sibling_saved.wait(TIMEOUT)
            partial = kwargs["artifact_root"] / "partial"
            partial.mkdir(parents=True)
            raise OSError("validation interrupted")
        return evaluator(program, dataset, **kwargs)

    def progress(message):
        if message == "[n002] PASS":
            sibling_saved.set()

    kwargs = dict(
        tree_id="resume",
        artifact_root=tmp_path / "runs",
        client=client,
        progress=progress,
    )
    with pytest.raises(OSError, match="validation interrupted"):
        build_tree(load_profile(2, 2), evaluator=interrupt, **kwargs)
    directory = tmp_path / "runs/resume"
    assert [
        node["node_id"] for node in read_json(directory / "tree.json")["nodes"]
    ] == ["n000", "n002"]
    first = directory / "nodes/n001"
    second = directory / "nodes/n002"
    raw = (first / "raw_generation.json").read_bytes()
    validation = (second / "validation.json").read_bytes()
    assert not (first / "validation.json").exists()
    assert len(client.calls) == 3
    assert evaluator.calls == ["n000", "n002"]

    tree, _ = build_tree(load_profile(1, 1), evaluator=evaluator, **kwargs)
    assert len(client.calls) == 9
    assert evaluator.calls == ["n000", "n002", "n001", "n003", "n004", "n005", "n006"]
    assert (first / "raw_generation.json").read_bytes() == raw
    assert (second / "validation.json").read_bytes() == validation
    assert [node["node_id"] for node in validate_tree(directory)["nodes"]] == tree[
        "node_order"
    ]


def test_parallel_manual_retry_preserves_attempts(tmp_path):
    cfg = replace(config(tmp_path), llm_workers=2)
    client, evaluator = Client(), Evaluator()
    client.planner_response = '{"directions":[]}'
    kwargs = dict(
        tree_id="retry",
        artifact_root=tmp_path,
        client=client,
        evaluator=evaluator,
        progress=lambda _: None,
    )
    with pytest.raises(BuildInfrastructureError, match="invalid planner"):
        build_tree(cfg, **kwargs)
    assert len(client.calls) == 2
    assert evaluator.calls == ["n000"]
    client.planner_response = "valid"
    tree, directory = build_tree(cfg, retry_planner="n000", **kwargs)
    assert tree["resources"]["planning"]["requests"] == 3
    assert len(client.calls) == 5
    assert validate_tree(directory)["pilot_status"] == "PASS"


def test_parallel_build_without_planner(tmp_path):
    cfg = replace(_config(tmp_path), llm_workers=2, docker_workers=2)
    client, evaluator = FakeClient(), FakeEvaluator()
    tree, directory = build_tree(
        cfg,
        tree_id="unplanned",
        artifact_root=tmp_path,
        client=client,
        evaluator=evaluator,
        progress=lambda _: None,
    )
    assert len(client.completions.calls) == len(tree["nodes"]) - 1
    assert len(evaluator.calls) == len(tree["nodes"])
    assert validate_tree(directory)["pilot_status"] == "PASS"


def test_second_process_is_rejected_before_writing_tree(tmp_path):
    client = Client()
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path\n"
        "import sys\n"
        "from nir_stage2.pipeline import _lock_run\n"
        "with _lock_run(Path(sys.argv[1])):\n"
        "    print('locked', flush=True)\n"
        "    sys.stdin.read()\n",
        str(tmp_path / "locked"),
    ]
    kwargs = dict(
        tree_id="locked",
        artifact_root=tmp_path,
        client=client,
        evaluator=Evaluator(),
        progress=lambda _: None,
    )
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as holder:
        try:
            assert holder.stdout.readline().strip() == "locked"
            with pytest.raises(BuildInfrastructureError, match="another process"):
                build_tree(config(tmp_path), **kwargs)
            assert not (tmp_path / "locked").exists()
            assert not client.calls
        finally:
            holder.stdin.close()
    assert holder.returncode == 0
    tree, _ = build_tree(config(tmp_path), **kwargs)
    assert tree["pilot_status"] == "PASS"
