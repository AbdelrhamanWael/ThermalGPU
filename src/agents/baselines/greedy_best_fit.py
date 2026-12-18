"""Greedy best-fit placement baseline (F2).

Places the head-of-queue job on the *tightest* rack that still has a free GPU:
fewest free GPUs first, then coolest, then lowest rack id. Packing a rack full
before opening the next one keeps large contiguous capacity free for the wide
jobs the Alibaba trace is full of.
"""

from __future__ import annotations

from typing import Mapping, Optional

from .base import HeuristicAgent


class GreedyBestFit(HeuristicAgent):
    name = "greedy_best_fit"
    description = "pack the fullest rack that still has room (fewest free GPUs)"

    def target(self, info: Optional[Mapping]) -> int:
        if self._queue_len(info) == 0:
            return self.defer_action
        racks = self._racks(info)
        candidates = self.free_targets(info)
        if not candidates:
            return self.defer_action
        return min(candidates, key=lambda i: (racks[i].get("free_gpus", 0),
                                              max(racks[i].get("temps") or [0.0]), i))
