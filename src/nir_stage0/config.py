"""Validated configuration for supported OpenAI-compatible endpoints."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values

PROVIDERS = {"litellm", "routerai"}
REASONING_APIS = {"flat", "object", "none"}
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
PROVIDER_ENV_KEYS = {
    "litellm": {
        "token": ("lite_llm_token",),
        "address": ("server_address",),
    },
    "routerai": {
        "token": ("router_ai_token",),
        # Keep the misspelling for compatibility with the existing local .env.
        "address": ("router_ai_address", "router_ai_adress"),
    },
}
ALL_SECRET_ENV_KEYS = tuple(
    dict.fromkeys(
        key
        for provider_keys in PROVIDER_ENV_KEYS.values()
        for kind_keys in provider_keys.values()
        for key in kind_keys
    )
)


class ConfigError(ValueError):
    """Raised when the LLM configuration is missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    api_token: str = field(repr=False)
    base_url: str
    llm_model: str
    max_tokens: int
    temperature: float
    provider: str = "litellm"
    reasoning_effort: str = "low"
    reasoning_api: str = "flat"
    aide_max_tokens: int = 32768
    request_timeout: float = 300.0
    executor_image: str = "nir-stage0-executor:latest"

    def redacted_dict(self) -> dict[str, str | int | float]:
        values = asdict(self)
        values["api_token"] = "***"
        return values

    @contextmanager
    def aide_environment(self) -> Iterator[None]:
        """Temporarily expose only the names required by AIDE's OpenAI backend."""

        keys = ("OPENAI_API_KEY", "OPENAI_BASE_URL")
        previous = {key: os.environ.get(key) for key in keys}
        os.environ["OPENAI_API_KEY"] = self.api_token
        os.environ["OPENAI_BASE_URL"] = self.base_url
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {
        key: value for key, value in dotenv_values(path).items() if value is not None
    }


def _read_settings_file(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"settings file does not exist: {path}")
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML settings file: {path}") from exc


def _settings_section(settings: dict, name: str) -> dict:
    section = settings.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"missing [{name}] section in settings file")
    return section


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer")
    if value <= 0:
        raise ConfigError(f"{name} must be positive")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be numeric")
    result = float(value)
    if result <= 0:
        raise ConfigError(f"{name} must be positive")
    return result


def _normalize_base_url(raw: str, provider: str) -> str:
    value = raw.strip().rstrip("/")
    parsed = urlsplit(value)
    expected_path = "/v1" if provider == "litellm" else "/api/v1"
    allowed_schemes = {"http", "https"} if provider == "litellm" else {"https"}
    address_name = "server_address" if provider == "litellm" else "router_ai_address"
    scheme_description = "HTTP(S)" if provider == "litellm" else "HTTPS"
    if parsed.scheme not in allowed_schemes or not parsed.netloc:
        raise ConfigError(
            f"{address_name} must be an absolute {scheme_description} URL"
        )
    if parsed.query or parsed.fragment:
        raise ConfigError(
            f"{address_name} must not contain query parameters or a fragment"
        )
    if parsed.path.rstrip("/") != expected_path:
        raise ConfigError(
            f"{address_name} must point to the OpenAI-compatible "
            f"{expected_path} base URL"
        )
    return urlunsplit((parsed.scheme, parsed.netloc, expected_path, "", ""))


def _provider_credentials(
    provider: str, sources: list[Mapping[str, str]]
) -> tuple[str, str]:
    keys = PROVIDER_ENV_KEYS[provider]
    resolved: dict[str, str] = {}
    for source in sources:
        if provider == "routerai":
            canonical = source.get("router_ai_address", "").strip()
            legacy = source.get("router_ai_adress", "").strip()
            if canonical and legacy and canonical != legacy:
                raise ConfigError(
                    "router_ai_address and router_ai_adress conflict in one "
                    "configuration source"
                )
        for kind, aliases in keys.items():
            present = [source.get(alias, "").strip() for alias in aliases]
            present = [value for value in present if value]
            if present:
                resolved[kind] = present[0]

    missing: list[str] = []
    if "token" not in resolved:
        missing.append(keys["token"][0])
    if "address" not in resolved:
        missing.append(" or ".join(keys["address"]))
    if missing:
        raise ConfigError(f"missing required configuration keys: {', '.join(missing)}")
    return resolved["token"], resolved["address"]


def load_llm_config(
    env_file: str | Path | None = None,
    settings_file: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
) -> LLMConfig:
    """Load provider secrets from dotenv and runtime settings from TOML."""

    root = Path(repo_root) if repo_root is not None else Path.cwd()
    root = root.resolve()
    if settings_file is None:
        settings_path = root / "config/stage0.toml"
    else:
        settings_path = Path(settings_file).expanduser()
        if not settings_path.is_absolute():
            settings_path = root / settings_path
        settings_path = settings_path.resolve()
    settings = _read_settings_file(settings_path)
    llm_settings = _settings_section(settings, "llm")
    runtime_settings = _settings_section(settings, "runtime")

    provider = llm_settings.get("provider", "litellm")
    if provider not in PROVIDERS:
        allowed = ", ".join(sorted(PROVIDERS))
        raise ConfigError(f"llm.provider must be one of: {allowed}")
    reasoning_api = llm_settings.get("reasoning_api", "flat")
    if reasoning_api not in REASONING_APIS:
        allowed = ", ".join(sorted(REASONING_APIS))
        raise ConfigError(f"llm.reasoning_api must be one of: {allowed}")

    sources: list[Mapping[str, str]] = [
        _read_env_file(root.parent / ".env"),
        _read_env_file(root / ".env"),
    ]
    if env_file is not None:
        explicit = Path(env_file).expanduser().resolve()
        if not explicit.is_file():
            raise ConfigError(f"env file does not exist: {explicit}")
        sources.append(_read_env_file(explicit))
    source_env = os.environ if environ is None else environ
    sources.append(
        {key: source_env[key] for key in ALL_SECRET_ENV_KEYS if key in source_env}
    )
    api_token, raw_base_url = _provider_credentials(provider, sources)

    model = llm_settings.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("llm.model must be a non-empty string")
    max_tokens = _positive_int(
        llm_settings.get("smoke_max_tokens"), "llm.smoke_max_tokens"
    )
    aide_max_tokens = _positive_int(
        llm_settings.get("aide_max_tokens"), "llm.aide_max_tokens"
    )
    temperature_value = llm_settings.get("temperature")
    if isinstance(temperature_value, bool) or not isinstance(
        temperature_value, (int, float)
    ):
        raise ConfigError("llm.temperature must be numeric")
    temperature = float(temperature_value)
    if not 0.0 <= temperature <= 2.0:
        raise ConfigError("llm.temperature must be between 0 and 2")
    reasoning_effort = llm_settings.get("reasoning_effort")
    if reasoning_effort not in REASONING_EFFORTS:
        allowed = ", ".join(sorted(REASONING_EFFORTS))
        raise ConfigError(f"llm.reasoning_effort must be one of: {allowed}")

    request_timeout = _positive_float(
        runtime_settings.get("request_timeout"), "runtime.request_timeout"
    )
    executor_image = runtime_settings.get("executor_image")
    if not isinstance(executor_image, str) or not executor_image.strip():
        raise ConfigError("runtime.executor_image must be a non-empty string")

    return LLMConfig(
        api_token=api_token,
        base_url=_normalize_base_url(raw_base_url, provider),
        llm_model=model.strip(),
        max_tokens=max_tokens,
        temperature=temperature,
        provider=provider,
        reasoning_effort=reasoning_effort,
        reasoning_api=reasoning_api,
        aide_max_tokens=aide_max_tokens,
        request_timeout=request_timeout,
        executor_image=executor_image.strip(),
    )
