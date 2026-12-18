from .base import TabularAgent, TabularHyperparams
from .expected_sarsa import ExpectedSarsaAgent
from .q_learning import QLearningAgent
from .sarsa import SarsaAgent

AGENTS = {
    "q_learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "expected_sarsa": ExpectedSarsaAgent,
}

__all__ = [
    "AGENTS",
    "ExpectedSarsaAgent",
    "QLearningAgent",
    "SarsaAgent",
    "TabularAgent",
    "TabularHyperparams",
]
