"""Load a run directory into a RunData."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from hmarket.events.writer import events_path, read_events


def mean(xs) -> float:
    """Mean of an iterable; NaN (no warning) when empty."""
    xs = list(xs)
    return sum(xs) / len(xs) if xs else math.nan


@dataclass
class RunData:
    events: pd.DataFrame
    config: dict
    agents: dict[str, dict]
    run_id: str
    by_type: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list), repr=False)

    def of(self, type: str) -> list[dict]:
        """Raw event dicts of one type, in log order."""
        return self.by_type.get(type, [])

    @property
    def ticks_per_minute(self) -> int:
        return int(self.config.get("ticks_per_minute", 12))

    @property
    def n_ticks(self) -> int:
        """Realized run length: from run_start, else the config's n_ticks."""
        start = self.of("run_start")
        if start and "n_ticks" in start[0]:
            return int(start[0]["n_ticks"])
        return int(self.config.get("n_ticks", 360))

    @property
    def buyers(self) -> list[str]:
        return sorted(a for a, s in self.agents.items() if s["role"] == "buyer")

    @property
    def sellers(self) -> list[str]:
        return sorted(a for a, s in self.agents.items() if s["role"] == "seller")

    def theta(self, buyer: str) -> float:
        return float(self.agents[buyer]["utility"]["theta"])


def load_run(run_dir) -> RunData:
    run_dir = Path(run_dir)
    records = list(read_events(events_path(run_dir)))
    by_type: dict[str, list[dict]] = defaultdict(list)
    for e in records:
        by_type[e["type"]].append(e)
    start = by_type["run_start"][0] if by_type["run_start"] else {}
    agents = {a["agent_id"]: a for a in start.get("agents", [])}
    return RunData(pd.DataFrame(records), start.get("config", {}), agents, run_dir.name, by_type)
