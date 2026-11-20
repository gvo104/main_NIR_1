"""Validated configuration for the stage 2 tree generator."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from nir_stage0.config import ConfigError, LLMConfig, load_llm_config

TREE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
PROMPT_PROFILES = {"era-v2"}


@dataclass(frozen=True)
class TreeSettings:
    branch_factor: int
    max_depth: int
    split: str
    metric: str
    transport_attempts: int

    @property
    def maximum_nodes(self) -> int:
        return sum(self.branch_factor**depth for depth in range(self.max_depth + 1))


@dataclass(frozen=True)
class PromptSettings:
    profile: str


@dataclass(frozen=True)
class Stage2Config:
    llm: LLMConfig
    prompt: PromptSettings
    tree: TreeSettings
    settings_path: Path


def validate_tree_id(tree_id: str) -> str:
    if not TREE_ID_PATTERN.fullmatch(tree_id):
        raise ConfigError(
            "tree_id must contain only lowercase letters, digits, and hyphens"
        )
    return tree_id


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer")
    return value


def load_tree_settings(path: str | Path) -> TreeSettings:
    settings_path = Path(path).expanduser().resolve()
    if not settings_path.is_file():
        raise ConfigError(f"settings file does not exist: {settings_path}")
    try:
        with settings_path.open("rb") as file:
            payload = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML settings file: {settings_path}") from exc
    tree = payload.get("tree")
    if not isinstance(tree, dict):
        raise ConfigError("missing [tree] section in settings file")
    branch_factor = _positive_int(tree.get("branch_factor"), "tree.branch_factor")
    max_depth = _positive_int(tree.get("max_depth"), "tree.max_depth")
    attempts = _positive_int(tree.get("transport_attempts"), "tree.transport_attempts")
    split = tree.get("split")
    metric = tree.get("metric")
    if split != "validation":
        raise ConfigError("tree.split must be 'validation'")
    if metric != "mae":
        raise ConfigError("tree.metric must be 'mae'")
    return TreeSettings(branch_factor, max_depth, split, metric, attempts)


def load_prompt_settings(path: str | Path) -> PromptSettings:
    settings_path = Path(path).expanduser().resolve()
    if not settings_path.is_file():
        raise ConfigError(f"settings file does not exist: {settings_path}")
    try:
        with settings_path.open("rb") as file:
            payload = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML settings file: {settings_path}") from exc
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        raise ConfigError("missing [prompt] section in settings file")
    profile = prompt.get("profile")
    if profile not in PROMPT_PROFILES:
        allowed = ", ".join(sorted(PROMPT_PROFILES))
        raise ConfigError(f"prompt.profile must be one of: {allowed}")
    return PromptSettings(profile=profile)


def load_stage2_config(
    *,
    env_file: str | Path | None,
    settings_file: str | Path = "config/stage2.toml",
    repo_root: str | Path | None = None,
) -> Stage2Config:
    root = Path(repo_root or Path.cwd()).resolve()
    settings_path = Path(settings_file).expanduser()
    if not settings_path.is_absolute():
        settings_path = root / settings_path
    settings_path = settings_path.resolve()
    return Stage2Config(
        llm=load_llm_config(
            env_file,
            settings_path,
            repo_root=root,
        ),
        prompt=load_prompt_settings(settings_path),
        tree=load_tree_settings(settings_path),
        settings_path=settings_path,
    )
