"""Explicit policy registry; add new implementations here."""

from .base import Policy
from .epsilon_greedy import EpsilonGreedyPolicy
from .futs import FUTSPolicy
from .greedy import GreedyPolicy
from .random_policy import RandomPolicy

POLICY_NAMES = ("random", "greedy", "epsilon_greedy", "futs")
DETERMINISTIC_POLICIES = frozenset({"greedy", "futs"})


def make_policy(name: str, *, epsilon: float = 0.1, c_puct: float = 1.0) -> Policy:
    factories = {
        "random": RandomPolicy,
        "greedy": GreedyPolicy,
        "epsilon_greedy": lambda: EpsilonGreedyPolicy(epsilon),
        "futs": lambda: FUTSPolicy(c_puct),
    }
    if name not in factories:
        raise ValueError(f"unknown policy: {name}")
    return factories[name]()
