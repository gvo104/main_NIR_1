from __future__ import annotations

from pathlib import Path

import pytest

from nir_stage0.config import ConfigError
from nir_stage2.config import load_stage2_config, load_tree_settings, validate_tree_id

ROOT = Path(__file__).resolve().parents[2]


def _settings(
    path: Path, *, branch_factor: int = 3, max_depth: int = 2, workers: str = ""
) -> None:
    path.write_text(f"""[llm]
model = "qwen3.8-27b"
smoke_max_tokens = 4096
aide_max_tokens = 32768
temperature = 0.7
reasoning_effort = "low"

[runtime]
request_timeout = 300
executor_image = "fixture"
{workers}

[prompt]
profile = "era-v2"

[tree]
branch_factor = {branch_factor}
max_depth = {max_depth}
split = "validation"
metric = "mae"
transport_attempts = 3
""")


def test_loads_stage2_settings_and_secrets_separately(tmp_path):
    settings = tmp_path / "stage2.toml"
    env = tmp_path / ".env"
    _settings(settings)
    env.write_text("lite_llm_token=secret\nserver_address=https://llm.example/v1\n")

    config = load_stage2_config(
        env_file=env, settings_file=settings, repo_root=tmp_path
    )

    assert config.llm.llm_model == "qwen3.8-27b"
    assert config.llm.aide_max_tokens == 32768
    assert config.prompt.profile == "era-v2"
    assert config.tree.maximum_nodes == 13
    assert (config.llm_workers, config.docker_workers) == (1, 1)
    assert "secret" not in repr(config.llm)


@pytest.mark.parametrize(
    ("workers", "expected"),
    [
        ("llm_workers = 3", (3, 1)),
        ("docker_workers = 2", (1, 2)),
        ("llm_workers = 2\ndocker_workers = 3", (2, 3)),
    ],
)
def test_loads_independent_runtime_worker_limits(tmp_path, workers, expected):
    settings = tmp_path / "stage2.toml"
    env = tmp_path / ".env"
    _settings(settings, workers=workers)
    env.write_text("lite_llm_token=secret\nserver_address=https://llm.example/v1\n")
    config = load_stage2_config(
        env_file=env, settings_file=settings, repo_root=tmp_path
    )
    assert (config.llm_workers, config.docker_workers) == expected


@pytest.mark.parametrize("key", ["llm_workers", "docker_workers"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true", '"2"'])
def test_rejects_invalid_worker_limit(tmp_path, key, value):
    settings = tmp_path / "stage2.toml"
    env = tmp_path / ".env"
    _settings(settings, workers=f"{key} = {value}")
    env.write_text("lite_llm_token=secret\nserver_address=https://llm.example/v1\n")
    with pytest.raises(ConfigError, match=rf"runtime\.{key}"):
        load_stage2_config(env_file=env, settings_file=settings, repo_root=tmp_path)


def test_loads_main_tree_profile(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "router_ai_token=secret\n" "router_ai_adress=https://routerai.ru/api/v1\n"
    )

    config = load_stage2_config(
        env_file=env,
        settings_file=ROOT / "config/stage2-main.toml",
        repo_root=ROOT,
    )

    assert config.llm.provider == "routerai"
    assert config.llm.llm_model == "qwen/qwen3.8-27b"
    assert config.llm.reasoning_api == "object"
    assert config.prompt.profile == "era-v2"
    assert config.tree.branch_factor == 2
    assert config.tree.max_depth == 5
    assert config.tree.maximum_nodes == 63


@pytest.mark.parametrize("tree_id", ["Pilot", "pilot_1", "../pilot", ""])
def test_rejects_unsafe_tree_id(tree_id):
    with pytest.raises(ConfigError):
        validate_tree_id(tree_id)


def test_rejects_non_validation_tree(tmp_path):
    settings = tmp_path / "stage2.toml"
    _settings(settings)
    text = settings.read_text().replace('split = "validation"', 'split = "test"')
    settings.write_text(text)
    with pytest.raises(ConfigError, match="validation"):
        load_tree_settings(settings)


def test_rejects_unknown_prompt_profile(tmp_path):
    settings = tmp_path / "stage2.toml"
    _settings(settings)
    settings.write_text(
        settings.read_text().replace('profile = "era-v2"', 'profile = "manual"')
    )
    env = tmp_path / ".env"
    env.write_text("lite_llm_token=secret\nserver_address=https://llm.example/v1\n")

    with pytest.raises(ConfigError, match="prompt.profile"):
        load_stage2_config(
            env_file=env,
            settings_file=settings,
            repo_root=tmp_path,
        )


@pytest.mark.parametrize(
    ("filename", "model", "reasoning_api", "reasoning_effort"),
    [
        (
            "routerai-qwen3.6-35b-a3b.toml",
            "qwen/qwen3.6-35b-a3b",
            "object",
            "low",
        ),
        (
            "routerai-glm-4.7-flash.toml",
            "z-ai/glm-4.7-flash",
            "object",
            "low",
        ),
        (
            "routerai-qwen3-coder-30b-a3b-instruct.toml",
            "qwen/qwen3-coder-30b-a3b-instruct",
            "none",
            "none",
        ),
        (
            "routerai-qwen3.5-9b.toml",
            "qwen/qwen3.5-9b",
            "object",
            "low",
        ),
    ],
)
def test_loads_routerai_profiles(
    tmp_path, filename, model, reasoning_api, reasoning_effort
):
    env = tmp_path / ".env"
    env.write_text(
        "router_ai_token=fixture-token\n"
        "router_ai_adress=https://routerai.ru/api/v1\n"
    )

    config = load_stage2_config(
        env_file=env,
        settings_file=ROOT / "config/stage2" / filename,
        repo_root=ROOT,
    )

    assert config.llm.provider == "routerai"
    assert config.llm.llm_model == model
    assert config.llm.reasoning_api == reasoning_api
    assert config.llm.reasoning_effort == reasoning_effort
    assert config.tree.maximum_nodes == 13
