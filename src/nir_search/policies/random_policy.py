"""Uniform selection among eligible parents, not among hidden children."""

from .base import Policy, uniform


class RandomPolicy(Policy):
    def probabilities(self, state, candidates):
        return uniform(candidates)
