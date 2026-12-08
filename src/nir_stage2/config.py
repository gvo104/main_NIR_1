"""Validated configuration for the stage 2 tree generator."""

from __future__ import annotations

import re
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from nir_stage0.config import ConfigError, LLMConfig, load_llm_config

TREE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
PROMPT_PROFILES = {"era-v2", "era-v3-planned"}
CONTROL_CASE_REVISION = "flexible-cases"
ROOT_ANALYSIS_REVISION = "root-analysis"
CONTROL_CASE_REVISIONS = (CONTROL_CASE_REVISION, ROOT_ANALYSIS_REVISION)
PROMPT_REVISIONS = (
    "current",
    "revised",
    "revised-v2",
    "flexible",
    "flexible-v2",
    "flexible-v3",
    *CONTROL_CASE_REVISIONS,
)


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
    revision: str = "current"

    def __post_init__(self):
        if self.revision not in PROMPT_REVISIONS:
            raise ConfigError(
                f"prompt.revision must be one of: {', '.join(PROMPT_REVISIONS)}"
            )
        if self.revision != "current" and self.profile != "era-v3-planned":
            raise ConfigError("revised prompts require era-v3-planned")


@dataclass(frozen=True)
class PlannerSettings:
    max_tokens: int = 8192
    temperature: float = 0.7
    reasoning_effort: str = "low"
    request_timeout: float = 300.0
    history_max_nodes: int = 6
    history_entry_max_chars: int = 400

    def __post_init__(self):
        from nir_stage0.config import REASONING_EFFORTS

        for name in ("max_tokens", "history_max_nodes", "history_entry_max_chars"):
            _positive_int(getattr(self, name), f"planner.{name}")
        for name in ("temperature", "request_timeout"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ConfigError(f"planner.{name} must be finite numeric")
        if not 0 <= self.temperature <= 2 or self.request_timeout <= 0:
            raise ConfigError("invalid planner temperature or timeout")
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ConfigError("invalid planner.reasoning_effort")


@dataclass(frozen=True)
class Stage2Config:
    llm: LLMConfig
    prompt: PromptSettings
    tree: TreeSettings
    settings_path: Path
    planner: PlannerSettings | None = None
    llm_workers: int = 1
    docker_workers: int = 1

    def __post_init__(self):
        _positive_int(self.llm_workers, "runtime.llm_workers")
        _positive_int(self.docker_workers, "runtime.docker_workers")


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
    return PromptSettings(profile=profile, revision=prompt.get("revision", "current"))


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
    prompt = load_prompt_settings(settings_path)
    with settings_path.open("rb") as file:
        settings = tomllib.load(file)
    planner = None
    if prompt.profile == "era-v3-planned":
        if not isinstance(settings.get("planner"), dict):
            raise ConfigError("era-v3-planned requires [planner]")
        try:
            planner = PlannerSettings(**settings["planner"])
        except TypeError as exc:
            raise ConfigError("invalid planner settings") from exc
    elif "planner" in settings:
        raise ConfigError("[planner] requires era-v3-planned")
    runtime = settings.get("runtime", {})
    return Stage2Config(
        llm=load_llm_config(
            env_file,
            settings_path,
            repo_root=root,
        ),
        prompt=prompt,
        tree=load_tree_settings(settings_path),
        settings_path=settings_path,
        planner=planner,
        llm_workers=runtime.get("llm_workers", 1),
        docker_workers=runtime.get("docker_workers", 1),
    )
