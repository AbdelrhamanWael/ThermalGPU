"""Feature 2 agents: rule-based baselines, tabular RL and ensembles."""

from .baselines import BASELINES, CoolestRack, GreedyBestFit, HeuristicAgent
from .ensemble import (ENSEMBLES, EnsembleAgent, MajorityVotingEnsemble,
                       QAverageEnsemble, performance_weights)
from .masking import (
    epsilon_greedy_probs,
    flat_action_mask,
    masked_argmax,
    masked_random,
    target_mask,
)
from .tabular import AGENTS, ExpectedSarsaAgent, QLearningAgent, SarsaAgent, TabularAgent

__all__ = [
    "AGENTS",
    "BASELINES",
    "ENSEMBLES",
    "CoolestRack",
    "EnsembleAgent",
    "ExpectedSarsaAgent",
    "GreedyBestFit",
    "HeuristicAgent",
    "MajorityVotingEnsemble",
    "QAverageEnsemble",
    "QLearningAgent",
    "SarsaAgent",
    "TabularAgent",
    "epsilon_greedy_probs",
    "performance_weights",
    "flat_action_mask",
    "masked_argmax",
    "masked_random",
    "target_mask",
]
