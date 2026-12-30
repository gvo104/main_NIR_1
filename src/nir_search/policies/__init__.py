"""Explicit policy registry; add new implementations here."""

from .adaptive import AdaptivePolicy
from .base import Policy
from .epsilon_greedy import EpsilonGreedyPolicy
from .futs import FUTSPolicy
from .greedy import GreedyPolicy
from .random_policy import RandomPolicy
from .switch import RootSwitch, SWITCH_OPTIONS

POLICY_NAMES = (
    "random",
    "greedy",
    "epsilon_greedy",
    "futs",
    "exts",
    "ab_mcts",
    "bg_mcts",
)
DETERMINISTIC_POLICIES = frozenset({"greedy", "futs", "bg_mcts"})


def make_policy(
    name: str, *, epsilon: float = 0.1, c_puct: float = 1.0, adaptive=None
) -> Policy:
    if name in SWITCH_OPTIONS:
        return RootSwitch(**SWITCH_OPTIONS[name])
    adaptive = adaptive or {}
    factories = {
        "exts": lambda: AdaptivePolicy("exts", adaptive.get("exts")),
        "ab_mcts": lambda: AdaptivePolicy("ab_mcts", adaptive.get("ab_mcts")),
        "bg_mcts": lambda: AdaptivePolicy("bg_mcts", adaptive.get("bg_mcts")),
        "random": RandomPolicy,
        "greedy": GreedyPolicy,
        "epsilon_greedy": lambda: EpsilonGreedyPolicy(epsilon),
        "futs": lambda: FUTSPolicy(c_puct),
    }
    if name not in factories:
        raise ValueError(f"unknown policy: {name}")
    return factories[name]()
