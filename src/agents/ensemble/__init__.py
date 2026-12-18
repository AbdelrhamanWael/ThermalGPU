from .base import EnsembleAgent, performance_weights
from .majority_voting import MajorityVotingEnsemble
from .q_averaging import QAverageEnsemble

ENSEMBLES = {
    "q_averaging": QAverageEnsemble,
    "majority_voting": MajorityVotingEnsemble,
}

__all__ = [
    "ENSEMBLES",
    "EnsembleAgent",
    "MajorityVotingEnsemble",
    "QAverageEnsemble",
    "performance_weights",
]
