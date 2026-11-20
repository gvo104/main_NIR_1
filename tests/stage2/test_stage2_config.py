from __future__ import annotations

from pathlib import Path

import pytest

from nir_stage0.config import ConfigError
from nir_stage2.config import load_stage2_config, load_tree_settings, validate_tree_id


def _settings(path: Path, *, branch_factor: int = 3, max_depth: int = 2) -> None:
    path.write_text(f"""[llm]
model = "qwen3.8-27b"
smoke_max_tokens = 4096
aide_max_tokens = 32768
temperature = 0.7
reasoning_effort = "low"

[runtime]
request_timeout = 300
executor_image = "fixture"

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
    assert "secret" not in repr(config.llm)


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
