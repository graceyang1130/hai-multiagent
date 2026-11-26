from __future__ import annotations

import dataclasses
import json
import math
from enum import Enum
from pathlib import Path
from typing import Iterator


def _key(k) -> str:
    """Dict keys become str (as JSON would), so sort_keys never compares int with str."""
    if isinstance(k, Enum):
        k = k.value
    if isinstance(k, str):
        return k
    k = _clean(k)
    return k if isinstance(k, str) else json.dumps(k)


def _clean(x):
    if isinstance(x, Enum):
        return _clean(x.value)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _clean(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {_key(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):  # numpy scalar
        return _clean(x.item())
    return x


def dumps(event: dict) -> str:
    return json.dumps(_clean(event), sort_keys=True, separators=(",", ":"), allow_nan=False)


class EventWriter:
    def __init__(self, path):
        self.path = Path(path)
        self._f = None

    def __enter__(self) -> "EventWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8", newline="\n")
        return self

    def __exit__(self, *exc) -> None:
        self._f.close()
        self._f = None

    def write(self, event: dict) -> None:
        self._f.write(dumps(event) + "\n")


def read_events(path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
