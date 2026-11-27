from __future__ import annotations

import dataclasses
import gzip
import io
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
        if self.path.suffix == ".gz":
            # mtime=0 and an empty filename keep the gzip header, hence the bytes, deterministic
            self._raw = open(self.path, "wb")
            gz = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw, mtime=0)
            self._f = io.TextIOWrapper(gz, encoding="utf-8", newline="\n")
        else:
            self._raw = None
            self._f = open(self.path, "w", encoding="utf-8", newline="\n")
        return self

    def __exit__(self, *exc) -> None:
        self._f.close()  # closes the GzipFile, which leaves the fileobj it was given open
        if self._raw is not None:
            self._raw.close()
        self._f = self._raw = None

    def write(self, event: dict) -> None:
        self._f.write(dumps(event) + "\n")


def events_path(run_dir) -> Path:
    """The run's event log: `events.jsonl.gz` or `events.jsonl` (exactly one must exist)."""
    run_dir = Path(run_dir)
    gz, plain = run_dir / "events.jsonl.gz", run_dir / "events.jsonl"
    if gz.exists() and plain.exists():
        raise ValueError(f"{run_dir} has both events.jsonl and events.jsonl.gz")
    if gz.exists():
        return gz
    if plain.exists():
        return plain
    raise FileNotFoundError(f"no events.jsonl[.gz] in {run_dir}")


def read_events(path) -> Iterator[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
