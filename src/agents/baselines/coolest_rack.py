"""Coolest-rack placement baseline (F2).

Places the head-of-queue job on the valid rack whose hottest GPU is coolest.
Spreading load away from hot racks is the cheapest way to stay clear of the
83 degree throttle limit, and it is the baseline the tabular agents have to
beat on composite reward.
"""

from __future__ import annotations

from typing import Mapping, Optional

from .base import HeuristicAgent


class CoolestRack(HeuristicAgent):
    name = "coolest_rack"
    description = "place on the valid rack with the lowest peak GPU temperature"

    def target(self, info: Optional[Mapping]) -> int:
        if self._queue_len(info) == 0:
            return self.defer_action
        racks = self._racks(info)
        candidates = self.free_targets(info)
        if not candidates:
            return self.defer_action
        return min(candidates, key=lambda i: (max(racks[i].get("temps") or [0.0]), i))
