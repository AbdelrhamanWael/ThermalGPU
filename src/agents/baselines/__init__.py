from .base import REACTIVE_THRESHOLDS, HeuristicAgent
from .coolest_rack import CoolestRack
from .greedy_best_fit import GreedyBestFit

BASELINES = {
    "greedy_best_fit": GreedyBestFit,
    "coolest_rack": CoolestRack,
}

__all__ = ["BASELINES", "REACTIVE_THRESHOLDS", "CoolestRack", "GreedyBestFit", "HeuristicAgent"]
