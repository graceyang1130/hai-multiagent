"""Configuration for the fixed-price shopping-list experiment."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


CONDITIONS = ("no_reports", "ratings", "truthful_gossip", "deceptive_gossip")


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _interval(name: str, values: tuple, *, integral: bool = False) -> None:
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} must contain exactly two bounds")
    check = _integer if integral else _number
    for value in values:
        check(name, value)
    if values[0] > values[1]:
        raise ValueError(f"{name} must be ordered from low to high")


@dataclass(frozen=True)
class RewardConfig:
    B: float = 12.0
    alpha: float = 0.25

    def __post_init__(self) -> None:
        for name, value in (("B", self.B), ("alpha", self.alpha)):
            _number(f"reward.{name}", value)
            if value < 0:
                raise ValueError(f"reward.{name} must be nonnegative")


@dataclass(frozen=True)
class Supply:
    seller: str
    item: str
    price: float
    stock: int
    quality: dict

    def __post_init__(self) -> None:
        for name, value in (("seller", self.seller), ("item", self.item)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"supplier {name} must be a nonempty string")
        label = f"supplier {self.seller}/{self.item}"
        _number(f"{label} price", self.price)
        if self.price <= 0:
            raise ValueError(f"{label} price must be positive")
        _integer(f"{label} stock", self.stock, 1)
        if (not isinstance(self.quality, dict) or set(self.quality) != {"type", "mu", "sigma"}
                or self.quality["type"] != "normal"):
            raise ValueError(f"{label} quality must specify type: normal, mu, and sigma")
        for name in ("mu", "sigma"):
            _number(f"{label} quality.{name}", self.quality[name])
        if self.quality["sigma"] <= 0:
            raise ValueError(f"{label} quality.sigma must be positive")


@dataclass(frozen=True)
class ShopConfig:
    suppliers: tuple[Supply, ...]
    condition: str = "no_reports"
    n_buyers: int = 20
    item_types: tuple[str, ...] = tuple("ABCDEFGHIJ")
    needs_per_buyer: int = 5
    strict_needs_per_buyer: int = 2
    basic_minimum: tuple[int, int] = (6, 8)
    strict_minimum: tuple[int, int] = (13, 15)
    cycles: int = 6
    shopping_turns: int = 12
    report_turns: int = 3
    allowance: float = 30.0
    quality_range: tuple[float, float] = (0.0, 20.0)
    gossip_delay: int = 2
    gossip_neighbors: int = 4
    gossip_fanout: int = 2
    reward: RewardConfig = RewardConfig()

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown shopping condition {self.condition!r}; expected one of {CONDITIONS}")
        for name in ("n_buyers", "needs_per_buyer", "cycles", "shopping_turns", "report_turns", "gossip_delay"):
            _integer(name, getattr(self, name), 1)
        for name in ("strict_needs_per_buyer", "gossip_neighbors", "gossip_fanout"):
            _integer(name, getattr(self, name))
        if (not all(isinstance(item, str) and item.strip() for item in self.item_types)
                or len(set(self.item_types)) != len(self.item_types)):
            raise ValueError("item_types must contain distinct, nonempty strings")
        if not self.strict_needs_per_buyer <= self.needs_per_buyer <= len(self.item_types):
            raise ValueError("require strict_needs_per_buyer <= needs_per_buyer <= number of item types")
        if self.gossip_neighbors >= self.n_buyers or self.gossip_neighbors % 2:
            raise ValueError("gossip_neighbors must be an even degree below n_buyers")
        if self.gossip_fanout > self.gossip_neighbors:
            raise ValueError("gossip_fanout cannot exceed gossip_neighbors")
        if self.gossip_enabled and self.gossip_delay > self.report_turns:
            raise ValueError("report_turns must cover the gossip delay")
        _number("allowance", self.allowance)
        if self.allowance <= 0:
            raise ValueError("allowance must be positive")

        _interval("quality_range", self.quality_range)
        _interval("basic_minimum", self.basic_minimum, integral=True)
        _interval("strict_minimum", self.strict_minimum, integral=True)
        lo, hi = self.quality_range
        basic_lo, basic_hi = self.basic_minimum
        strict_lo, strict_hi = self.strict_minimum
        if not 0 <= lo <= basic_lo <= basic_hi < strict_lo <= strict_hi < hi:
            raise ValueError("minimum ranges must be disjoint and within a nonnegative quality_range")

        counts: Counter[str] = Counter()
        pairs: set[tuple[str, str]] = set()
        for supply in self.suppliers:
            pair = supply.seller, supply.item
            if supply.item not in self.item_types:
                raise ValueError(f"supplier {supply.seller!r} offers unknown item {supply.item!r}")
            if pair in pairs:
                raise ValueError(f"duplicate supplier pair {pair}")
            if not lo <= supply.quality["mu"] <= hi:
                raise ValueError(f"supplier {pair} quality.mu must be within quality_range")
            pairs.add(pair)
            counts[supply.item] += 1
        for item in self.item_types:
            if counts[item] != 2:
                raise ValueError(f"item {item!r} must have exactly two suppliers")

    @property
    def ratings_enabled(self) -> bool:
        return self.condition != "no_reports"

    @property
    def gossip_enabled(self) -> bool:
        return self.condition in ("truthful_gossip", "deceptive_gossip")

    @property
    def allow_gossip_lies(self) -> bool:
        return self.condition == "deceptive_gossip"

    @property
    def episode_turns(self) -> int:
        return self.cycles * (self.shopping_turns + self.report_turns)


def _set_dotted(raw: dict, path: str, value: object) -> None:
    parts = path.split(".")
    if not all(parts) or parts[0] == "condition":
        raise ValueError(f"invalid shopping config override {path!r}; select condition separately")
    node = raw
    for i, key in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(node, list):
            if not key.isascii() or not key.isdecimal() or int(key) >= len(node):
                raise ValueError(f"invalid list index in shopping config override {path!r}")
            key = int(key)
        elif not isinstance(node, dict):
            raise ValueError(f"cannot descend through a scalar in shopping config override {path!r}")
        if last:
            node[key] = value
        elif isinstance(node, dict):
            node = node.setdefault(key, {})
        else:
            node = node[key]


def load_config(path: str | Path, condition: str, overrides: dict[str, object] | None = None) -> ShopConfig:
    """Load the supplier grid and experiment settings, applying dotted overrides before validation."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("shopping config must be a YAML mapping")
    for key, value in (overrides or {}).items():
        _set_dotted(raw, key, value)
    # The caller selects the treatment, even when reusing a config saved for a different arm.
    raw["condition"] = condition
    for key in ("item_types", "basic_minimum", "strict_minimum", "quality_range"):
        if key in raw:
            if not isinstance(raw[key], (list, tuple)):
                raise ValueError(f"{key} must be a sequence")
            raw[key] = tuple(raw[key])
    suppliers = raw.get("suppliers")
    if not isinstance(suppliers, (list, tuple)):
        raise ValueError("suppliers must be a sequence of seller/item mappings")
    try:
        raw["suppliers"] = tuple(Supply(**supply) for supply in suppliers)
        if "reward" in raw:
            raw["reward"] = RewardConfig(**raw["reward"])
        return ShopConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"invalid shopping config: {exc}") from exc


def dump_config(cfg: ShopConfig) -> dict:
    """Serialize the resolved config as plain YAML/JSON-safe mappings and lists."""
    return json.loads(json.dumps(asdict(cfg)))
