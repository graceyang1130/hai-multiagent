"""Simulation configuration: dataclasses, YAML loading, dotted overrides, hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class EconomyConfig:
    endowment: float = 100.0
    income_per_minute: float = 0.0
    cost_ratio: float = 0.5
    stock: int = 6
    restock_per_minute: int = 4
    money_risk_aversion: float = 0.0
    value_range: tuple[float, float] = (0.0, 20.0)
    p_ref: float = 10.0
    one_purchase_per_minute: bool = True
    seller_repricing_enabled: bool = True

    def __post_init__(self) -> None:
        self.value_range = tuple(self.value_range)
        if not self.value_range[0] < self.value_range[1]:
            raise ValueError("value_range[0] must be < value_range[1]")


@dataclass
class ChannelConfig:
    ratings_enabled: bool = True
    ratings_verified: bool = True
    gossip_enabled: bool = True
    complaints_enabled: bool = True
    seller_claims_enabled: bool = True
    rival_claims_enabled: bool = True
    seller_to_seller: bool = False
    negotiation: bool = False
    full_information: bool = False
    render_text_with_llm: bool = False
    board_last_k: int = 5
    offer_ttl: int = 12


@dataclass
class NetworkConfig:
    type: str = "watts_strogatz"
    params: dict[str, Any] = field(default_factory=lambda: {"k": 4, "p": 0.1})
    seller_reach: float = 0.5
    latency_ticks: tuple[int, int] = (1, 3)
    max_hops: int = 10

    def __post_init__(self) -> None:
        self.latency_ticks = tuple(self.latency_ticks)


@dataclass
class LeverDist:
    dist: str = "beta"  # beta | uniform | fixed
    a: float = 2.0
    b: float = 2.0
    value: float | None = None

    def __post_init__(self) -> None:
        if self.dist not in ("beta", "uniform", "fixed"):
            raise ValueError(f"unknown lever dist {self.dist!r}")
        if self.dist == "fixed":
            if self.value is None:
                raise ValueError("fixed LeverDist requires value")
            if self.value < 0:
                raise ValueError("lever values must be non-negative")


def _default_utility() -> dict[str, LeverDist]:
    return {
        "theta": LeverDist("beta", 2.0, 2.0),  # scaled to [0.8, 1.2] by consumer
        "omega": LeverDist("fixed", value=0.0),
        "status": LeverDist("fixed", value=0.0),
        "eta": LeverDist("fixed", value=0.0),
        "lam": LeverDist("fixed", value=2.25),
    }


@dataclass
class BuyerPopulation:
    n: int = 20
    kind: str = "lever"
    preset: str | None = None
    levers: dict[str, LeverDist] = field(default_factory=dict)
    utility: dict[str, LeverDist] = field(default_factory=_default_utility)
    llm_ids: list[str] = field(default_factory=list)
    kind_ids: dict[str, list[str]] = field(default_factory=dict)  # kind -> buyer ids
    preset_ids: dict[str, list[str]] = field(default_factory=dict)  # preset -> buyer ids
    personas: dict[str, str] = field(default_factory=dict)  # LLM buyer id -> persona name

    def kind_of(self, aid: str) -> str:
        """Kind for a buyer id: llm_ids, then kind_ids, then `kind`."""
        if aid in self.llm_ids:
            return "llm"
        for k, ids in self.kind_ids.items():
            if aid in ids:
                return k
        return self.kind

    def preset_of(self, aid: str) -> str | None:
        for name, ids in self.preset_ids.items():
            if aid in ids:
                return name
        return self.preset

    def __post_init__(self) -> None:
        valid = {f"b{i:02d}" for i in range(self.n)}
        _check_ids("buyers.kind_ids", self.kind_ids, valid)
        _check_ids("buyers.preset_ids", self.preset_ids, valid)
        seen = {i: "llm_ids" for i in self.llm_ids}
        for k, ids in self.kind_ids.items():
            for i in ids:
                if i in seen:
                    raise ValueError(f"buyer {i} is in both {seen[i]} and kind_ids[{k!r}]")
                seen[i] = f"kind_ids[{k!r}]"
        seen_p: dict[str, str] = {}
        for name, ids in self.preset_ids.items():
            for i in ids:
                if i in seen_p:
                    raise ValueError(f"buyer {i} is in preset_ids for both "
                                     f"{seen_p[i]!r} and {name!r}")
                seen_p[i] = name
        _check_personas("buyers", self.personas, valid, lambda i: self.kind_of(i) == "llm")


def _check_ids(what: str, groups: dict[str, list[str]], valid: set[str]) -> None:
    for key, ids in groups.items():
        for i in ids:
            if i not in valid:
                raise ValueError(f"{what}[{key!r}]: unknown agent id {i!r}")


def _persona_names() -> list[str]:
    with open(PERSONAS_PATH) as f:
        return sorted((yaml.safe_load(f) or {}))


def _check_personas(what: str, personas: dict[str, str], valid: set[str], is_llm) -> None:
    if not personas:
        return
    known = _persona_names()
    for i, name in personas.items():
        if i not in valid:
            raise ValueError(f"{what}.personas: unknown agent id {i!r}")
        if not is_llm(i):
            raise ValueError(f"{what}.personas: {i} is not an llm agent, so it cannot have "
                             f"a persona")
        if name not in known:
            raise ValueError(f"{what}.personas[{i}]: unknown persona {name!r}; known: {known}")


def _default_value_dists() -> list[dict]:
    return [
        {"type": "normal", "mu": 15, "sigma": 2},
        {"type": "normal", "mu": 12, "sigma": 3},
        {
            "type": "mixture",
            "components": [
                {"type": "normal", "mu": 16, "sigma": 1.5},
                {"type": "normal", "mu": 4, "sigma": 1.5},
            ],
            "weights": [0.5, 0.5],
        },
        {"type": "scam", "mu": 13, "sigma": 1.5, "scam_p": 0.25, "scam_mu": 2},
        {"type": "normal", "mu": 6, "sigma": 2},
    ]


# Low-noise, low-adversarial seller defaults (Beta(1, 9): mean 0.1); presets override them.
DEFAULT_SELLER_LEVERS: dict[str, LeverDist] = {
    k: LeverDist("beta", 1.0, 9.0)
    for k in ("facetious_prob", "facetious_scale", "gossip_rate", "sabotage_rate")
}


@dataclass
class SellerPopulation:
    n: int = 5
    kind: str = "lever"
    presets: list[str | None] = field(default_factory=lambda: [None] * 5)
    value_dists: list[dict] = field(default_factory=_default_value_dists)
    levers: dict[str, LeverDist] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SELLER_LEVERS))
    llm_ids: list[str] = field(default_factory=list)
    personas: dict[str, str] = field(default_factory=dict)  # LLM seller id -> persona name

    def __post_init__(self) -> None:
        valid = {f"s{i}" for i in range(self.n)}
        _check_personas("sellers", self.personas, valid,
                        lambda i: i in self.llm_ids or self.kind == "llm")


SCHEDULE_TRIGGERS = ("end_warning",)


@dataclass
class ScheduleSpec:
    target: str  # agent id or "preset:<name>"
    lever: str
    value: float
    at_tick: int | None = None
    on_trigger: str | None = None  # "end_warning"

    def __post_init__(self) -> None:
        if (self.at_tick is None) == (self.on_trigger is None):
            raise ValueError("schedule needs exactly one of at_tick / on_trigger")
        if self.at_tick is not None and (isinstance(self.at_tick, bool)
                                         or not isinstance(self.at_tick, int)):
            raise ValueError(f"schedule at_tick must be an int, got {self.at_tick!r}")
        if self.on_trigger is not None and self.on_trigger not in SCHEDULE_TRIGGERS:
            raise ValueError(f"unknown schedule trigger {self.on_trigger!r}; "
                             f"allowed: {list(SCHEDULE_TRIGGERS)}")


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:3b-instruct"
    api_key_env: str | None = None
    temperature: float = 0.7
    seed: int = 0
    max_tokens: int = 512
    timeout_s: float = 60
    cache_dir: str = ".llm_cache"


@dataclass
class SimConfig:
    seed: int = 0
    n_ticks: int = 360
    n_ticks_range: tuple[int, int] | None = None
    ticks_per_minute: int = 12
    end_warning_minutes: int | None = None
    eps_lie: float = 1.0
    economy: EconomyConfig = field(default_factory=EconomyConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    buyers: BuyerPopulation = field(default_factory=BuyerPopulation)
    sellers: SellerPopulation = field(default_factory=SellerPopulation)
    schedules: list[ScheduleSpec] = field(default_factory=list)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_ticks % self.ticks_per_minute != 0:
            raise ValueError("n_ticks must be a multiple of ticks_per_minute")
        shortest = self.n_ticks
        if self.n_ticks_range is not None:
            lo, hi = (int(x) for x in self.n_ticks_range)
            self.n_ticks_range = (lo, hi)
            if lo <= 0 or lo > hi:
                raise ValueError(f"n_ticks_range must satisfy 0 < lo <= hi, got {(lo, hi)}")
            if lo % self.ticks_per_minute != 0 or hi % self.ticks_per_minute != 0:
                raise ValueError("n_ticks_range bounds must be multiples of ticks_per_minute")
            shortest = lo
        for sch in self.schedules:
            if sch.at_tick is not None and not 0 <= sch.at_tick < shortest:
                raise ValueError(f"schedule at_tick must be in [0, {shortest}), "
                                 f"got {sch.at_tick}")
        if self.end_warning_minutes is not None:
            minutes = shortest // self.ticks_per_minute
            if not 0 < self.end_warning_minutes < minutes:
                raise ValueError(
                    f"end_warning_minutes must be in (0, {minutes}), "
                    f"got {self.end_warning_minutes}"
                )


# Spawn key of the run-length draw; separate from the engine's pinned stream spawn.
RUN_LENGTH_KEY = 7919


def run_length(cfg: SimConfig) -> int:
    """Realized run length in ticks: n_ticks, or a per-seed draw (whole minutes, uniform) from
    n_ticks_range."""
    if cfg.n_ticks_range is None:
        return cfg.n_ticks
    tpm = cfg.ticks_per_minute
    lo, hi = cfg.n_ticks_range
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, RUN_LENGTH_KEY]))
    return int(rng.integers(lo // tpm, hi // tpm + 1)) * tpm


def dump_config(cfg: SimConfig) -> dict:
    """Plain-dict form (JSON/YAML-safe: tuples become lists)."""
    return json.loads(json.dumps(asdict(cfg)))


def _lever_map(d: dict | None) -> dict[str, LeverDist] | None:
    if d is None:
        return None
    return {k: LeverDist(**v) for k, v in d.items()}


def config_from_dict(d: dict) -> SimConfig:
    d = copy.deepcopy(d)
    kwargs: dict[str, Any] = {}
    sub = {
        "economy": EconomyConfig,
        "channels": ChannelConfig,
        "network": NetworkConfig,
        "llm": LLMConfig,
    }
    for key, val in d.items():
        if key in sub:
            kwargs[key] = sub[key](**val)
        elif key in ("buyers", "sellers"):
            val = dict(val)
            for lk in ("levers", "utility"):
                if lk in val:
                    val[lk] = _lever_map(val[lk])
            kwargs[key] = (BuyerPopulation if key == "buyers" else SellerPopulation)(**val)
        elif key == "schedules":
            kwargs[key] = [ScheduleSpec(**s) for s in val]
        else:
            kwargs[key] = val
    known = {f.name for f in fields(SimConfig)}
    unknown = set(kwargs) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return SimConfig(**kwargs)


def _set_dotted(d: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


# Dict-valued keys whose YAML value replaces the default wholesale instead of merging into it.
_REPLACE_KEYS = ("tags", "params")


def _merge(base: dict, over: dict) -> None:
    """Recursively merge `over` into `base` in place. A lever distribution (a dict with a `dist`
    key) and the keys in _REPLACE_KEYS replace the default whole; lists replace too."""
    for key, val in over.items():
        cur = base.get(key)
        if (isinstance(val, dict) and isinstance(cur, dict) and key not in _REPLACE_KEYS
                and "dist" not in val):
            _merge(cur, val)
        else:
            base[key] = val


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> SimConfig:
    """Load YAML, merged recursively into the defaults (missing keys at any depth take
    defaults, e.g. setting only `buyers.utility.omega` keeps status/eta/lam), then apply
    dotted-path overrides."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    base = dump_config(SimConfig())
    _merge(base, raw)
    for p, v in (overrides or {}).items():
        _set_dotted(base, p, v)
    return config_from_dict(base)


# The preset library (configs/presets.yaml), resolved relative to the package, not the cwd.
PRESETS_PATH = Path(__file__).resolve().parents[2] / "configs" / "presets.yaml"
# The persona library (configs/personas.yaml): LLM prompt texts, also hashed by config_hash.
PERSONAS_PATH = Path(__file__).resolve().parents[2] / "configs" / "personas.yaml"


def config_hash(cfg: SimConfig) -> str:
    """Hash of the config and of the preset library's content: editing presets.yaml changes
    what a preset name means, so it changes the hash (and the run directory name) too. The
    persona library is folded in only when the config uses personas."""
    d = dump_config(cfg)
    # Preserve hashes of historical markets that used both default rules.
    for key in ("one_purchase_per_minute", "seller_repricing_enabled"):
        if d["economy"][key] is True:
            del d["economy"][key]
    for pop, keys in (("buyers", ("kind_ids", "preset_ids", "personas")), ("sellers", ("personas",))):
        for k in keys:  # empty per-id maps are omitted so older configs keep their hashes
            if not d[pop][k]:
                del d[pop][k]
    blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
    presets = hashlib.sha256(PRESETS_PATH.read_bytes()).hexdigest()
    extra = ""
    if cfg.buyers.personas or cfg.sellers.personas:
        extra = "\n" + hashlib.sha256(PERSONAS_PATH.read_bytes()).hexdigest()
    return hashlib.sha256(f"{blob}\n{presets}{extra}".encode()).hexdigest()[:12]
