"""Validated configuration for the stage 2 tree generator."""

from __future__ import annotations

import re
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from nir_stage0.config import ConfigError, LLMConfig, load_llm_config
from nir_stage1.prepare import REGION_SHA256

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
    root_branch_factor: int | None = None

    def __post_init__(self):
        if self.root_branch_factor is not None:
            _positive_int(self.root_branch_factor, "tree.root_branch_factor")

    @property
    def root_width(self) -> int:
        return self.root_branch_factor or self.branch_factor

    @property
    def maximum_nodes(self) -> int:
        return 1 + self.root_width * sum(
            self.branch_factor**depth for depth in range(self.max_depth)
        )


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
class ExpertPlannerSettings:
    model: str
    endpoint: str | None = None
    max_tokens: int = 16384
    temperature: float = 1.0
    reasoning_effort: str = "high"
    retry_invalid_packet: bool = False
    retry_max_tokens: int | None = None
    send_temperature: bool = True

    def __post_init__(self):
        PlannerSettings(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
        )
        for field, pattern in (
            ("model", r"[\w.-]+(?:/[\w.-]+)?"),
            ("endpoint", r"[\w.-]+(?:/[\w.-]+)?"),
        ):
            value = getattr(self, field)
            if field == "endpoint" and value is None:
                continue
            if not isinstance(value, str) or not re.fullmatch(pattern, value, re.ASCII):
                raise ConfigError(f"invalid planner_expert.{field}")
        for field in ("retry_invalid_packet", "send_temperature"):
            if not isinstance(getattr(self, field), bool):
                raise ConfigError(f"planner_expert.{field} must be a boolean")
        if self.retry_max_tokens is not None:
            limit = _positive_int(
                self.retry_max_tokens, "planner_expert.retry_max_tokens"
            )
            if not self.retry_invalid_packet or limit < self.max_tokens:
                raise ConfigError(
                    "planner_expert.retry_max_tokens requires retries "
                    "and must be at least planner_expert.max_tokens"
                )

    def protocol_fields(self) -> dict:
        settings = asdict(self)
        if self.endpoint is None:
            settings.pop("endpoint")
        if not self.retry_invalid_packet:
            settings.pop("retry_invalid_packet")
        if self.retry_max_tokens is None:
            settings.pop("retry_max_tokens")
        if self.send_temperature:
            settings.pop("send_temperature")
        return settings

    def token_limit(self, diagnostic: dict | None = None) -> int:
        if (
            self.retry_max_tokens is not None
            and diagnostic
            and diagnostic["reason"] == "output_truncated"
        ):
            return self.retry_max_tokens
        return self.max_tokens

    @property
    def routed_model(self) -> str:
        return f"{self.model}@provider={self.endpoint}&allow_fallbacks=false"


@dataclass(frozen=True)
class Stage2Config:
    llm: LLMConfig
    prompt: PromptSettings
    tree: TreeSettings
    settings_path: Path
    planner: PlannerSettings | None = None
    llm_workers: int = 1
    docker_workers: int = 1
    planner_expert: ExpertPlannerSettings | None = None
    location: str = "US"

    def __post_init__(self):
        if self.location not in REGION_SHA256:
            raise ConfigError("unsupported task location")
        _positive_int(self.llm_workers, "runtime.llm_workers")
        _positive_int(self.docker_workers, "runtime.docker_workers")
        if self.planner_expert is not None and (
            self.planner is None
            or self.prompt.revision != ROOT_ANALYSIS_REVISION
            or self.llm.provider not in ("routerai", "litellm")
        ):
            raise ConfigError("[planner_expert] requires root-analysis")
        if self.planner_expert is not None:
            if self.llm.provider == "routerai" and (
                self.planner_expert.endpoint is None
                or "/" not in self.planner_expert.model
            ):
                raise ConfigError(
                    "RouterAI expert requires a provider endpoint and model namespace"
                )
            if (
                self.llm.provider == "litellm"
                and self.planner_expert.endpoint is not None
            ):
                raise ConfigError(
                    "LiteLLM expert uses its model ID without a RouterAI endpoint"
                )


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
    return TreeSettings(
        branch_factor,
        max_depth,
        split,
        metric,
        attempts,
        tree.get("root_branch_factor"),
    )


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
    expert = None
    if "planner_expert" in settings:
        try:
            expert = ExpertPlannerSettings(**settings["planner_expert"])
        except TypeError as exc:
            raise ConfigError("invalid planner_expert settings") from exc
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
        planner_expert=expert,
        location=settings.get("task", {}).get("location", "US"),
    )
