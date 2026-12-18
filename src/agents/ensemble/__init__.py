from .base import EnsembleAgent
from .majority_voting import MajorityVotingEnsemble
from .q_averaging import QAverageEnsemble

ENSEMBLES = {
    "q_averaging": QAverageEnsemble,
    "majority_voting": MajorityVotingEnsemble,
}

__all__ = ["ENSEMBLES", "EnsembleAgent", "MajorityVotingEnsemble", "QAverageEnsemble"]
