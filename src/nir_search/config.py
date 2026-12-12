"""Validated experiment settings, independent of LLM configuration."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .policies import POLICY_NAMES

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ComparisonConfig:
    trees: tuple[Path, ...]
    policies: tuple[str, ...]
    budgets: tuple[int, ...]
    seeds: tuple[int, ...]
    epsilon: float = 0.1
    c_puct: float = 1.0
    adaptive: dict = field(default_factory=dict)

    def resolved(self) -> dict:
        return {
            "trees": [str(path) for path in self.trees],
            "policies": list(self.policies),
            "budgets": list(self.budgets),
            "seeds": list(self.seeds),
            "epsilon": self.epsilon,
            "c_puct": self.c_puct,
            "adaptive": self.adaptive,
        }


def load_config(path: str | Path, *, repo_root: Path = ROOT) -> ComparisonConfig:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    with path.open("rb") as file:
        data = tomllib.load(file)
    experiment = data.get("experiment", {})
    trees = experiment.get("trees")
    policies = experiment.get("policies")
    budgets = experiment.get("budgets")
    start, stop = experiment.get("seed_start"), experiment.get("seed_stop")
    if (
        not isinstance(trees, list)
        or not trees
        or any(not isinstance(p, str) or not p for p in trees)
    ):
        raise ValueError("experiment.trees must be a nonempty list of paths")
    if (
        not isinstance(policies, list)
        or not policies
        or any(not isinstance(p, str) or p not in POLICY_NAMES for p in policies)
        or len(set(policies)) != len(policies)
    ):
        raise ValueError("experiment.policies must contain unique known policy names")
    if (
        not isinstance(budgets, list)
        or not budgets
        or any(isinstance(b, bool) or not isinstance(b, int) or b <= 0 for b in budgets)
        or budgets != sorted(set(budgets))
    ):
        raise ValueError("experiment.budgets must be positive, unique and increasing")
    if (
        any(isinstance(s, bool) or not isinstance(s, int) for s in (start, stop))
        or start < 0
        or stop <= start
    ):
        raise ValueError(
            "seed range must satisfy 0 <= seed_start < seed_stop (exclusive)"
        )
    epsilon = data.get("epsilon_greedy", {}).get("epsilon", 0.1)
    c_puct = data.get("futs", {}).get("c_puct", 1.0)
    for name, value in (("epsilon", epsilon), ("c_puct", c_puct)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
    if not 0 <= epsilon <= 1 or c_puct < 0:
        raise ValueError("epsilon must be in [0, 1]; c_puct must be nonnegative")
    defaults = {
        "exts": {"temperature": 0.3, "tau": 0.25, "alpha": math.sqrt(2)},
        "ab_mcts": {"prior": 1.0},
        "bg_mcts": {"c": math.sqrt(2), "widening": 1.0},
    }
    adaptive = {}
    for name, defaults_for_policy in defaults.items():
        overrides = data.get(name, {})
        if not isinstance(overrides, dict) or set(overrides) - set(defaults_for_policy):
            raise ValueError(f"invalid {name} settings")
        adaptive[name] = {**defaults_for_policy, **overrides}
        for key, value in adaptive[name].items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"invalid {name}.{key}")
            if key == "tau":
                if not 0 <= value <= 1:
                    raise ValueError("exts.tau must be in [0, 1]")
            elif key in ("temperature", "prior"):
                if value <= 0 or (key == "temperature" and value < 0.01):
                    raise ValueError(f"{name}.{key} must be positive")
            elif value < 0:
                raise ValueError(f"{name}.{key} must be nonnegative")
    paths = tuple((repo_root / p).resolve() for p in trees)
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate tree paths")
    return ComparisonConfig(
        paths,
        tuple(policies),
        tuple(budgets),
        tuple(range(start, stop)),
        float(epsilon),
        float(c_puct),
        adaptive,
    )
