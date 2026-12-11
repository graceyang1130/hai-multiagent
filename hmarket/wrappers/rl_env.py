"""RL environment: a PettingZoo `ParallelEnv` over the engine, with fixed-size encodings.

Each `step` is one engine tick (`begin_tick` -> decisions -> `end_tick`). The `controlled`
agents are the engine's external agents; every other agent is the engine's default (lever)
agent.

Observation (float32, `obs_dim(max_listings, max_inbox, stock)` long). The layout was pinned by
the brief and then amended by Rulings R24 and R26 and the final review (I6: seller identity):
  [0:5]                   cash/endowment, bought_this_minute, new_minute, end_warning, awake
  max_listings x 12       price/20, claim/20, has_claim, board_mean/20, board_count/10,
                          seller sales_last_minute/5, seller listed units/stock (R24), is_own (R26),
                          then about the listing's seller (I6): mean value of this observation's
                          inbox signals about it (gossip/forward/ad/rival_claim)/hi (0 if none),
                          their count/5, the agent's own latest q̂ from it/hi (q̂ = utility/θ;
                          0 if never bought), has_bought
  max_inbox x (9 + 2)     kind one-hot (MsgKind order), value/20, listing index of the message's
                          `about` seller: (index of the first encoded listing by that seller) /
                          max_listings, or -1 when no encoded listing is by it (I6)
  max_listings            listing mask (1 = row holds a listing)
  3 + stock x 3           seller block (R26; all zero for buyers): own_cost/20, own listed
                          units/stock, own sales_last_minute/5 (from `activity`, since own_sales
                          has no times), then one slot per own unit by unit id (the order the
                          seller action uses): value/20, is_listed, listed price/20
Listings are taken in observation order (by unit id), the first `max_listings`; the inbox keeps
its latest `max_inbox` messages. Missing values (no claim, empty board) encode as 0.

Sleeping agents: the engine gives them no observation, so the env encodes a placeholder with
awake = 0: no listings, inbox, board or flags (all zero, mask all zero) and the cash the agent
last observed (its starting cash before the first observation). Flags and messages are not lost:
the engine keeps them until the agent next wakes. A sleeping agent's action is ignored.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from hmarket.events.writer import EventWriter
from hmarket.sim.config import ChannelConfig, EconomyConfig, SimConfig
from hmarket.sim.engine import Engine
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, MsgFields, MsgKind, Observation, OutMessage

_KINDS = list(MsgKind)
_LISTING_FEATURES = 12
_SELLER_HEAD = 3
_UNIT_FEATURES = 3
_INBOX_FEATURES = len(_KINDS) + 2
_MIN_PRICE = 0.01  # prices must be > 0
_SIGNAL_KINDS = (MsgKind.gossip, MsgKind.forward, MsgKind.ad, MsgKind.rival_claim)


def obs_dim(max_listings: int = 32, max_inbox: int = 16, stock: int = 3) -> int:
    return (5 + max_listings * (_LISTING_FEATURES + 1) + max_inbox * _INBOX_FEATURES
            + _SELLER_HEAD + stock * _UNIT_FEATURES)


def _own_units(obs: Observation, stock: int) -> list:
    """The seller's own units by unit id, at most `stock`: block slot i <-> action entry i."""
    return sorted(obs.own_units, key=lambda u: u.unit_id)[:stock]


def encode_observation(obs: Observation, max_listings: int = 32, max_inbox: int = 16,
                       n_sellers: int | None = None, awake: bool = True,
                       endowment: float = 100.0, stock: int = 3, *,
                       spec: AgentSpec | None = None, value_hi: float = 20.0) -> np.ndarray:
    """The fixed-size float32 vector for `obs` (layout in the module docstring).

    The pinned layout has no per-seller block, so `n_sellers` only checks that the observation
    lists that many sellers (placeholders list none).

    Listing feature 6 (pinned as "seller sold_out") is repurposed by Ruling R24: a seller
    with a listing is never sold out, so the slot holds the listing's seller's number of listed
    units in `obs.listings` (all of them, not only the encoded rows) divided by `stock`
    (cfg.economy.stock).

    `spec` is the agent's own AgentSpec: a buyer's q̂ = utility/θ needs its θ, so encoding a
    buyer observation with purchases requires it. `value_hi` (cfg.economy.value_range[1])
    scales the seller-identity features. Buyers still never see unit values."""
    if n_sellers is not None and obs.seller_ids and len(obs.seller_ids) != n_sellers:
        raise ValueError(f"observation lists {len(obs.seller_ids)} sellers, expected {n_sellers}")
    theta = spec.utility.theta if spec is not None and spec.utility is not None else None
    if obs.purchases and theta is None:
        raise ValueError("encoding a buyer's purchases needs its AgentSpec (θ) as `spec`")
    signals: dict[str, list[float]] = {}
    for m in obs.inbox:
        if MsgKind(m.kind) in _SIGNAL_KINDS:
            signals.setdefault(m.fields.about, []).append(m.fields.value)
    own_q: dict[str, float] = {}
    for rec in obs.purchases:  # in purchase order, so the last one per seller wins
        own_q[rec.seller_id] = rec.utility / theta
    x = np.zeros(obs_dim(max_listings, max_inbox, stock), np.float32)
    x[:5] = (obs.cash / endowment if endowment else obs.cash, obs.bought_this_minute,
             obs.new_minute, obs.end_warning, awake)

    n_listed: dict[str, int] = {}
    for lst in obs.listings:
        n_listed[lst.seller_id] = n_listed.get(lst.seller_id, 0) + 1
    listings = obs.listings[:max_listings]
    rows = x[5:5 + max_listings * _LISTING_FEATURES].reshape(max_listings, _LISTING_FEATURES)
    for row, lst in zip(rows, listings):
        b, a = obs.board.get(lst.seller_id), obs.activity.get(lst.seller_id)
        row[:] = (
            lst.price / 20,
            (lst.claim if lst.claim is not None else 0.0) / 20,
            lst.claim is not None,
            (b.mean if b is not None and b.mean is not None else 0.0) / 20,
            (b.count if b is not None else 0) / 10,
            (a.sales_last_minute if a is not None else 0) / 5,
            n_listed[lst.seller_id] / stock if stock else 0.0,
            lst.seller_id == obs.agent_id,
            float(np.mean(sig)) / value_hi if (sig := signals.get(lst.seller_id)) else 0.0,
            len(signals.get(lst.seller_id, ())) / 5,
            own_q.get(lst.seller_id, 0.0) / value_hi,
            lst.seller_id in own_q,
        )

    start = 5 + max_listings * _LISTING_FEATURES
    first_row: dict[str, int] = {}
    for i, lst in enumerate(listings):
        first_row.setdefault(lst.seller_id, i)
    inbox = obs.inbox[-max_inbox:] if max_inbox > 0 else []
    msgs = x[start:start + max_inbox * _INBOX_FEATURES].reshape(max_inbox, _INBOX_FEATURES)
    for row, m in zip(msgs, inbox):
        row[_KINDS.index(MsgKind(m.kind))] = 1.0
        row[-2] = m.fields.value / 20
        i = first_row.get(m.fields.about)
        row[-1] = -1.0 if i is None else i / max_listings

    mask = start + max_inbox * _INBOX_FEATURES
    x[mask:mask + len(listings)] = 1.0

    if obs.role == "seller":
        block = x[mask + max_listings:]
        me = obs.agent_id
        act = obs.activity.get(me)
        block[:_SELLER_HEAD] = (
            (obs.own_cost or 0.0) / 20,
            n_listed.get(me, 0) / stock if stock else 0.0,
            (act.sales_last_minute if act is not None else 0) / 5,
        )
        prices = {lst.unit_id: lst.price for lst in obs.listings if lst.seller_id == me}
        slots = block[_SELLER_HEAD:].reshape(stock, _UNIT_FEATURES)
        for slot, u in zip(slots, _own_units(obs, stock)):
            slot[:] = (u.value / 20, u.unit_id in prices, prices.get(u.unit_id, 0.0) / 20)
    return x


def _num(x) -> float | None:
    """The first element of a scalar or array action field as a float; None if not finite."""
    v = float(np.ravel(np.asarray(x, dtype=np.float64))[0])
    return v if math.isfinite(v) else None


def _index(x) -> int:
    """A discrete action field (scalar or shape-(1,) array) as an int; non-finite -> 0 (none)."""
    v = _num(x)
    return 0 if v is None else int(v)


def _entries(x, lo: float, hi: float, default: float) -> np.ndarray:
    """An array action field clipped to [lo, hi], with non-finite entries set to `default`."""
    a = np.ravel(np.asarray(x, dtype=np.float64))
    return np.clip(np.where(np.isfinite(a), a, default), lo, hi)


def rate_once(dec: Decision, obs: Observation, rated: dict, key) -> None:
    """Drop `dec.ratings` if the buyer's latest purchase was already rated; else remember it.
    `rated` maps `key` (e.g. the agent id) to the order of the last purchase it rated."""
    if dec.ratings:
        order = obs.purchases[-1].order
        if rated.get(key) == order:
            dec.ratings = []
        else:
            rated[key] = order


def decode_action(action: dict, obs: Observation, role: str, max_listings: int = 32, *,
                  spec: AgentSpec | None = None, cfg: SimConfig | None = None) -> Decision:
    """The engine Decision for an env action (action layouts in `MarketParallelEnv`).

    Continuous fields are clipped to their Box bounds (R25): price_mult to [0.2, 3],
    claim_inflation to [0, 8], rate to [-1, hi], gossip_value to the value range. Non-finite
    values mean "none" (R25, R27): no rating, no gossip, discrete index 0, price_mult 1.0,
    claim_inflation 0. Discrete fields may be scalars or shape-(1,) arrays.

    Sub-actions the engine would certainly reject are dropped here instead: a purchase when the
    buyer already bought this minute or lacks the cash, a rating with no purchase to rate,
    messages on disabled channels, and sabotage aimed at oneself. Sellers need `spec` (their own
    AgentSpec) for prices; `cfg` (default: SimConfig defaults) gives the value range, the stock
    and the channels.

    A buyer with truthfulness fixed at 1 can choose whether to report, but reports only
    observed purchase quality. It cannot gossip about a seller it has not bought from.
    """
    eco = cfg.economy if cfg is not None else EconomyConfig()
    ch = cfg.channels if cfg is not None else ChannelConfig()
    lo, hi = eco.value_range
    listings = obs.listings[:max_listings]
    dec = Decision()
    if role == "buyer":
        k = _index(action["choice"])
        if 0 < k <= len(listings):
            lst = listings[k - 1]
            if not obs.bought_this_minute and obs.cash >= lst.price:
                dec.purchase = lst.unit_id
        truthful = spec is not None and spec.levers.get("truthfulness") == 1.0
        rate = _num(action["rate"])
        if rate is not None and rate >= 0 and ch.ratings_enabled and obs.purchases:
            latest = obs.purchases[-1]
            value = max(lo, latest.utility / spec.utility.theta) if truthful else rate
            dec.ratings.append((latest.seller_id, min(value, hi)))
        if ch.gossip_enabled:
            g, value = _index(action["gossip"]), _num(action["gossip_value"])
            if 0 < g <= len(listings) and value is not None:
                about = listings[g - 1].seller_id
                if truthful:
                    for record in reversed(obs.purchases):
                        if record.seller_id == about:
                            value = record.utility / spec.utility.theta
                            break
                    else:
                        return dec
                value = min(max(value, lo), hi)
                dec.messages = [OutMessage(nb, MsgKind.gossip, MsgFields(about, value))
                                for nb in obs.neighbors]
        return dec

    if role != "seller":
        raise ValueError(f"unknown role {role!r}")
    if spec is None or spec.cost is None or spec.value_mean is None:
        raise ValueError("decoding a seller action needs the seller's AgentSpec")
    base = spec.cost + spec.levers["markup"] * (spec.value_mean - spec.cost)
    max_price = 1.5 * eco.value_range[1]
    mults = _entries(action["price_mult"], 0.2, 3.0, 1.0)
    infl = _entries(action["claim_inflation"], 0.0, 8.0, 0.0)
    listed = {lst.unit_id: lst for lst in obs.listings}
    for u, pm, ci in zip(_own_units(obs, eco.stock), mults, infl):  # own units, by unit id
        price = float(min(max_price, max(_MIN_PRICE, pm * base)))
        lst = listed.get(u.unit_id)
        if lst is None or (eco.seller_repricing_enabled and lst.price != price):
            dec.prices[u.unit_id] = price
        claim = float(u.value + ci)
        if ch.seller_claims_enabled and (lst is None or lst.claim != claim):
            dec.claims[u.unit_id] = claim
    k = _index(action["sabotage"])
    if 0 < k <= len(obs.seller_ids) and ch.rival_claims_enabled:
        target = obs.seller_ids[k - 1]
        if target != obs.agent_id:
            # The worst possible report about the rival, to the seller's whole reach.
            dec.messages = [OutMessage(r, MsgKind.rival_claim, MsgFields(target, eco.value_range[0]))
                            for r in obs.reach]
    return dec


def _logged(decision) -> dict[str, list[dict]]:
    """A Decision as the dataset's decision dict (event type -> logged events), the form
    `encode_action` reads; a dict is taken to be in that form already."""
    if not isinstance(decision, Decision):
        return decision or {}
    d = decision
    msgs = [{"kind": MsgKind(m.kind).value,
             "fields": {"about": m.fields.about, "value": m.fields.value}} for m in d.messages]
    msgs += [{"kind": "claim", "fields": {"about": None, "value": v, "unit_id": u}}
             for u, v in d.claims.items()]
    return {
        "purchase": [] if d.purchase is None else [{"unit_id": d.purchase}],
        "rate": [{"seller": s, "rating": v} for s, v in d.ratings],
        "list": [{"unit_id": u, "price": p} for u, p in d.prices.items()],
        "message_send": msgs,
    }


def encode_action(decision, obs: Observation, role: str, max_listings: int = 32, *,
                  spec: AgentSpec | None = None, cfg: SimConfig | None = None
                  ) -> dict[str, np.ndarray]:
    """The env action that `decode_action` would turn into `decision` (best effort): its inverse.

    `decision` is a Decision or the dataset's decision dict ({event type: [logged events]}).
    Buyer: the purchased unit -> choice = 1 + its index among the first `max_listings` listings
    (0 = wait, or a unit not among them); the first rating -> rate (else -1); the first gossip ->
    gossip = 1 + index of the first listing by its `about` seller and gossip_value (else gossip 0,
    gossip_value lo; a seller with no encoded listing cannot be named, so 0).
    Seller (needs `spec`, as decode does): per own unit by unit id, price_mult = new price (or
    the current listing price) / the same base decode uses (else 1.0), claim_inflation = new claim
    (or the current listing claim) − unit value (else 0); both clipped to their Box bounds; the
    first rival_claim -> sabotage = 1 + its target's index in seller_ids (else 0).
    Shapes match the action spaces: discrete fields are int64 scalars, Boxes float32 arrays."""
    eco = cfg.economy if cfg is not None else EconomyConfig()
    lo, hi = eco.value_range
    ev = _logged(decision)
    sends = ev.get("message_send", [])
    listings = obs.listings[:max_listings]
    if role == "buyer":
        index = {lst.unit_id: i for i, lst in enumerate(listings)}
        purchase = ev.get("purchase", [])
        k = 1 + index[purchase[0]["unit_id"]] if purchase and purchase[0]["unit_id"] in index else 0
        rates = ev.get("rate", [])
        rate = float(min(rates[0]["rating"], hi)) if rates else -1.0
        g, value = 0, lo
        first = next((m for m in sends if m["kind"] == MsgKind.gossip.value), None)
        if first is not None:
            about = first["fields"]["about"]
            row = next((i for i, lst in enumerate(listings) if lst.seller_id == about), None)
            if row is not None:
                g, value = row + 1, float(min(max(first["fields"]["value"], lo), hi))
        return {"choice": np.int64(k), "rate": np.array([rate], np.float32),
                "gossip": np.int64(g), "gossip_value": np.array([value], np.float32)}

    if role != "seller":
        raise ValueError(f"unknown role {role!r}")
    if spec is None or spec.cost is None or spec.value_mean is None:
        raise ValueError("encoding a seller action needs the seller's AgentSpec")
    base = spec.cost + spec.levers["markup"] * (spec.value_mean - spec.cost)
    prices = {e["unit_id"]: e["price"] for t in ("list", "reprice") for e in ev.get(t, [])}
    claims = {m["fields"]["unit_id"]: m["fields"]["value"] for m in sends
              if m["kind"] == MsgKind.claim.value}
    listed = {lst.unit_id: lst for lst in obs.listings}
    mults, infl = np.ones(eco.stock, np.float32), np.zeros(eco.stock, np.float32)
    for i, u in enumerate(_own_units(obs, eco.stock)):
        lst = listed.get(u.unit_id)
        price = prices.get(u.unit_id, lst.price if lst is not None else None)
        if price is not None and base > 0:
            mults[i] = price / base
        claim = claims.get(u.unit_id, lst.claim if lst is not None else None)
        if claim is not None:
            infl[i] = claim - u.value
    k = 0
    rc = next((m for m in sends if m["kind"] == MsgKind.rival_claim.value), None)
    if rc is not None and rc["fields"]["about"] in obs.seller_ids:
        k = 1 + obs.seller_ids.index(rc["fields"]["about"])
    return {"price_mult": np.clip(mults, 0.2, 3.0), "claim_inflation": np.clip(infl, 0.0, 8.0),
            "sabotage": np.int64(k)}


class MarketParallelEnv(ParallelEnv):
    """PettingZoo ParallelEnv: the `controlled` agents act; one `step` is one engine tick.

    Buyer action: {"choice": Discrete(max_listings + 1) (0 = wait, k = buy listing k-1),
    "rate": Box[-1, hi] (< 0 = no rating; else rates the seller of the latest purchase, once per
    purchase), "gossip": Discrete(max_listings + 1) (0 = none, k = about listing k-1's seller,
    to all neighbors), "gossip_value": Box[lo, hi]}.
    Seller action: {"price_mult": Box[0.2, 3.0]^stock, "claim_inflation": Box[0, 8]^stock (claim =
    unit value + inflation), "sabotage": Discrete(n_sellers + 1) (0 = none, k = rival claim about
    seller k-1 to all of the seller's reach)}. Entry i applies to the i-th own unit by unit id,
    which is also own-unit slot i of the observation's seller block. Out-of-bounds and non-finite
    values are clipped or treated as "none" (see `decode_action`).

    Rewards are each tick's `TickResult.rewards` (sellers earn while asleep too), so an agent's
    rewards summed over the episode equal the engine's total. All agents terminate together at
    the end of the run; there is no truncation."""

    metadata = {"name": "hmarket_parallel_v0", "render_modes": []}

    def __init__(self, cfg: SimConfig, controlled: list[str], max_listings: int = 32,
                 max_inbox: int = 16, writer: EventWriter | None = None):
        """`writer` (optional) receives every engine run's events, one run per `reset`."""
        self.cfg = cfg
        self._writer = writer
        self.possible_agents = list(controlled)
        self.agents: list[str] = []
        self.max_listings, self.max_inbox = max_listings, max_inbox
        self.render_mode = None
        self.engine = self._new_engine(cfg.seed)  # unlogged; validates `controlled`, gives roles
        self._roles = {a: self.engine.specs[a].role for a in self.possible_agents}

        lo, hi = cfg.economy.value_range
        n_sellers, stock = cfg.sellers.n, cfg.economy.stock

        def box(a: float, b: float, n: int = 1) -> spaces.Box:
            return spaces.Box(np.float32(a), np.float32(b), (n,), np.float32)

        obs_space = spaces.Box(-np.inf, np.inf, (obs_dim(max_listings, max_inbox, stock),),
                               np.float32)
        self._obs_spaces, self._act_spaces = {}, {}
        for a in self.possible_agents:
            self._obs_spaces[a] = obs_space
            if self._roles[a] == "buyer":
                self._act_spaces[a] = spaces.Dict({
                    "choice": spaces.Discrete(max_listings + 1),
                    "rate": box(-1.0, hi),
                    "gossip": spaces.Discrete(max_listings + 1),
                    "gossip_value": box(lo, hi),
                })
            else:
                self._act_spaces[a] = spaces.Dict({
                    "price_mult": box(0.2, 3.0, stock),
                    "claim_inflation": box(0.0, 8.0, stock),
                    "sabotage": spaces.Discrete(n_sellers + 1),
                })

    def _new_engine(self, seed: int, writer: EventWriter | None = None) -> Engine:
        eng = Engine(dataclasses.replace(self.cfg, seed=seed), writer=writer,
                     external=set(self.possible_agents))
        eng.reset()
        return eng

    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_spaces[agent]

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int | None = None, options: dict | None = None):
        """A fresh engine run with `seed` as the config seed (None: `cfg.seed`), so the seed
        sets the whole market (population, network, units, wakes). `options` is unused."""
        self.engine = self._new_engine(self.cfg.seed if seed is None else seed, self._writer)
        self.agents = list(self.possible_agents)
        eco = self.cfg.economy
        self._cash = {a: eco.endowment if self._roles[a] == "buyer" else 0.0 for a in self.agents}
        self._rated: dict[str, int] = {}  # buyer -> order of the last purchase it rated
        self._obs = self.engine.begin_tick()
        return self._observations(), self._infos()

    def step(self, actions: dict):
        if not self.agents:
            raise RuntimeError("episode is over; call reset()")
        decisions = {}
        for a, obs in self._obs.items():
            if a in actions:
                decisions[a] = self._decode(a, actions[a], obs)
        result = self.engine.end_tick(decisions)
        rewards = {a: float(result.rewards[a]) for a in self.agents}
        done = result.done
        self._obs = {} if done else self.engine.begin_tick()
        obs, infos = self._observations(), self._infos()
        terminations = dict.fromkeys(self.agents, done)
        truncations = dict.fromkeys(self.agents, False)
        if done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------ helpers
    def _decode(self, agent: str, action, obs: Observation) -> Decision:
        dec = decode_action(action, obs, self._roles[agent], self.max_listings,
                            spec=self.engine.specs[agent], cfg=self.cfg)
        rate_once(dec, obs, self._rated, agent)  # rate each purchase at most once
        return dec

    def _observations(self) -> dict[str, np.ndarray]:
        out = {}
        for a in self.agents:
            obs = self._obs.get(a)
            if obs is not None:
                self._cash[a] = obs.cash
            else:
                obs = Observation(agent_id=a, role=self._roles[a], cash=self._cash[a],
                                  new_minute=False, end_warning=False, listings=[], inbox=[],
                                  board={}, activity={}, purchases=[], bought_this_minute=False)
            out[a] = encode_observation(obs, self.max_listings, self.max_inbox,
                                        n_sellers=self.cfg.sellers.n, awake=a in self._obs,
                                        endowment=self.cfg.economy.endowment,
                                        stock=self.cfg.economy.stock,
                                        spec=self.engine.specs[a],
                                        value_hi=self.cfg.economy.value_range[1])
        return out

    def _infos(self) -> dict[str, dict]:
        return {a: {"awake": a in self._obs} for a in self.agents}
