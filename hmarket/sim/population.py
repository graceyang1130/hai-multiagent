"""Population: lever ranges, presets, agent specs, and schedule resolution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from hmarket.sim import config as _config
from hmarket.sim.config import LeverDist, ScheduleSpec, SimConfig, _default_utility
from hmarket.sim.distributions import make_dist
from hmarket.sim.utility import BuyerUtility

_UNIT = (0.0, 1.0)

LEVER_RANGES: dict[str, tuple[float, float]] = {
    # buyer levers
    "activity": (0.05, 0.6),
    "gossip_rate": _UNIT,
    "truthfulness": _UNIT,
    "forward_rate": _UNIT,
    "novelty_boost": _UNIT,
    "rumor_susceptibility": _UNIT,
    "open_mindedness": _UNIT,
    "echo_dedup": _UNIT,
    "herding": _UNIT,
    "price_signal_reliance": _UNIT,
    "exploration": _UNIT,
    "rating_rate": _UNIT,
    "complain_rate": _UNIT,
    "claim_reliance": _UNIT,
    "rationality": (0.1, 5.0),
    "risk_aversion": (0.0, 0.5),
    "memory": (0.8, 1.0),
    # seller levers (activity, gossip_rate, truthfulness shared above)
    "markup": _UNIT,
    "unit_honesty": _UNIT,
    "facetious_prob": _UNIT,
    "facetious_scale": _UNIT,
    "facetious_up_bias": _UNIT,
    "rumor_reaction": _UNIT,
    "sabotage_rate": _UNIT,
    "responsiveness": (0.0, 0.5),
    "reprice_cooldown": (1.0, 12.0),
}

BUYER_LEVERS: tuple[str, ...] = (
    "activity", "gossip_rate", "truthfulness", "forward_rate", "novelty_boost",
    "rumor_susceptibility", "open_mindedness", "echo_dedup", "herding",
    "price_signal_reliance", "exploration", "rating_rate", "complain_rate",
    "claim_reliance", "rationality", "risk_aversion", "memory",
)
SELLER_LEVERS: tuple[str, ...] = (
    "activity", "gossip_rate", "truthfulness", "markup", "unit_honesty",
    "facetious_prob", "facetious_scale", "facetious_up_bias", "rumor_reaction",
    "sabotage_rate", "responsiveness", "reprice_cooldown",
)

UTILITY_RANGES: dict[str, tuple[float, float]] = {
    "theta": (0.8, 1.2),
    "omega": (0.0, 1.0),
    "status": (0.0, 2.0),
    "eta": (0.0, 1.0),
    "lam": (1.0, 3.0),
}

_DEFAULT_DIST = LeverDist("beta", 2.0, 2.0)


@dataclass
class AgentSpec:
    agent_id: str
    role: str
    kind: str
    levers: dict[str, float]
    preset: str | None
    utility: BuyerUtility | None = None
    value_dist: dict | None = None
    value_mean: float | None = None
    cost: float | None = None
    persona: str | None = None  # persona name (LLM agents)


def _draw(dist: LeverDist, rng: np.random.Generator, lo: float, hi: float) -> float:
    """Fixed values are returned as-is; beta/uniform draws are scaled to (lo, hi)."""
    if dist.dist == "fixed":
        return float(dist.value)
    u = rng.beta(dist.a, dist.b) if dist.dist == "beta" else rng.uniform()
    return float(lo + (hi - lo) * u)


def _check_keys(what: str, d: dict, allowed) -> None:
    """A typo'd lever name must fail loudly, not silently fall back to the default draw."""
    bad = sorted(set(d) - set(allowed))
    if bad:
        raise ValueError(f"unknown {what} key(s) {bad}; allowed: {sorted(allowed)}")


def sample_levers(
    role: str,
    dists: dict[str, LeverDist],
    preset: dict | None,
    rng: np.random.Generator,
) -> dict[str, float]:
    names = BUYER_LEVERS if role == "buyer" else SELLER_LEVERS
    _check_keys(f"{role} levers", dists, names)
    _check_keys(f"{role} preset", preset or {}, (*names, "value_dist"))
    out: dict[str, float] = {}
    for name in names:
        lo, hi = LEVER_RANGES[name]
        v = _draw(dists.get(name, _DEFAULT_DIST), rng, lo, hi)
        out[name] = float(round(v)) if name == "reprice_cooldown" else v
    for k, v in (preset or {}).items():
        if k != "value_dist":
            out[k] = float(v)
    return out


def load_presets(path: str | Path | None = None) -> dict[str, dict]:
    """The preset library (default: `config.PRESETS_PATH`, also hashed by config_hash)."""
    with open(path if path is not None else _config.PRESETS_PATH) as f:
        return yaml.safe_load(f) or {}


def load_personas(path: str | Path | None = None) -> dict[str, dict]:
    """The persona library (default: `config.PERSONAS_PATH`): {name: {"text", "advisor"}}."""
    with open(path if path is not None else _config.PERSONAS_PATH) as f:
        raw = yaml.safe_load(f) or {}
    return {n: {"text": str(e.get("text", "")).strip(), "advisor": bool(e.get("advisor", False))}
            for n, e in raw.items()}


def used_presets(cfg: SimConfig) -> dict[str, dict]:
    """{name: preset dict} of the presets this config's populations use."""
    presets = load_presets()
    names = [cfg.buyers.preset, *cfg.buyers.preset_ids, *cfg.sellers.presets[:cfg.sellers.n]]
    return {n: presets[n] for n in sorted({n for n in names if n})}


def _sample_utility(dists: dict[str, LeverDist], rng: np.random.Generator) -> BuyerUtility:
    """A missing utility key takes its default (`_default_utility`: channels off, λ = 2.25)."""
    _check_keys("buyer utility", dists, UTILITY_RANGES)
    default = _default_utility()
    vals = {k: _draw(dists.get(k, default[k]), rng, *UTILITY_RANGES[k]) for k in UTILITY_RANGES}
    return BuyerUtility(**vals)


def build_population(cfg: SimConfig, rng: np.random.Generator) -> list[AgentSpec]:
    presets = load_presets()
    specs: list[AgentSpec] = []

    b = cfg.buyers
    for i in range(b.n):
        aid = f"b{i:02d}"
        pname = b.preset_of(aid)
        levers = sample_levers("buyer", b.levers, presets[pname] if pname else None, rng)
        util = _sample_utility(b.utility, rng)
        specs.append(AgentSpec(
            aid, "buyer", b.kind_of(aid), levers, pname, utility=util,
            persona=b.personas.get(aid),
        ))

    s = cfg.sellers
    for i in range(s.n):
        aid = f"s{i}"
        pname = s.presets[i] if i < len(s.presets) else None
        preset = presets[pname] if pname else None
        levers = sample_levers("seller", s.levers, preset, rng)
        vd = (preset or {}).get("value_dist") or s.value_dists[i]
        mean = float(make_dist(vd, cfg.economy.value_range).mean())
        specs.append(AgentSpec(
            aid, "seller", "llm" if aid in s.llm_ids else s.kind, levers, pname,
            value_dist=vd, value_mean=mean, cost=cfg.economy.cost_ratio * mean,
            persona=s.personas.get(aid),
        ))
    return specs


def resolve_schedules(cfg: SimConfig, specs: list[AgentSpec]) -> list[tuple[str, ScheduleSpec]]:
    out: list[tuple[str, ScheduleSpec]] = []
    for sch in cfg.schedules:
        if sch.target.startswith("preset:"):
            name = sch.target.split(":", 1)[1]
            out.extend((sp.agent_id, sch) for sp in specs if sp.preset == name)
        else:
            out.append((sch.target, sch))
    return out
