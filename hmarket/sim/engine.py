"""Engine: clock, wakes, delivery, end warning, schedules, observations, and applying decisions.

Tick order (pinned): new minute -> end warning -> tick schedules -> delivery -> wakes ->
observations -> decisions -> expire offers -> apply (random order) -> rewards -> tick += 1.

`begin_tick` runs everything up to observations and returns the observations of awake
external agents; `end_tick` takes their decisions and runs the rest. `step` does both.

Observe events are written in `end_tick` (after `act`) so each carries the observation
snapshot taken in `begin_tick` plus, if the agent has `belief_summary()`, its belief.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from hmarket.agents.base import Agent
from hmarket.agents.factory import make_agent
from hmarket.agents.text_render import TemplateRenderer
from hmarket.events.labels import label_forward, label_report, label_rival_claim
from hmarket.events.schema import SCHEMA_VERSION, make_event
from hmarket.events.writer import EventWriter, dumps
from hmarket.sim.config import ScheduleSpec, SimConfig, config_hash, dump_config, run_length
from hmarket.sim.network import Network, build_network
from hmarket.sim.population import AgentSpec, build_population, resolve_schedules
from hmarket.sim.reward import buyer_step_reward, seller_step_reward
from hmarket.sim.types import (
    Activity, BoardEntry, Decision, Listing, Message, MsgFields, MsgKind, Observation,
    OutMessage, PurchaseRecord, Unit,
)
from hmarket.sim.utility import experienced_utility
from hmarket.sim.world import World, build_world

AgentFactory = Callable[[AgentSpec, np.random.Generator], Agent]

# SeedSequence children, in pinned order; per-agent children follow in sorted-id order.
_STREAMS = ("population", "network", "world_units", "wake", "order", "latency_misc")

_TRIGGERS = ("end_warning",)

# Channel switch (ChannelConfig attribute) gating each message kind; can_send gates the rest.
_CHANNEL_SWITCH = {
    MsgKind.gossip: "gossip_enabled",
    MsgKind.forward: "gossip_enabled",
    MsgKind.complaint: "complaints_enabled",
    MsgKind.claim: "seller_claims_enabled",
    MsgKind.rival_claim: "rival_claims_enabled",
    MsgKind.offer: "negotiation",
    MsgKind.offer_reply: "negotiation",
}


class _Invalid(Exception):
    """A rejected sub-action: `reason` is a short code, `detail` says what was wrong."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail or reason


@dataclass
class _Offer:
    msg_id: str
    buyer: str
    seller: str
    unit_id: int
    price: float
    tick: int  # tick sent
    status: str = "pending"  # pending | closed | expired


def _real(x) -> float | None:
    """x as a finite float, or None (bools, non-numbers, NaN and inf are rejected)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _unit_id(x) -> int | None:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        return None
    return int(x)


def _clean_fields(f) -> MsgFields | None:
    """A validated copy of message fields with plain-float numbers, or None if malformed."""
    if not isinstance(f, MsgFields) or not isinstance(f.about, str):
        return None
    value, sentiment = _real(f.value), _real(f.sentiment)
    unit_id = None if f.unit_id is None else _unit_id(f.unit_id)
    if (value is None or sentiment is None or (f.unit_id is not None and unit_id is None)
            or not (f.recommend is None or isinstance(f.recommend, bool))):
        return None
    return dataclasses.replace(f, value=value, sentiment=sentiment, unit_id=unit_id)


@dataclass
class TickResult:
    tick: int
    rewards: dict[str, float]  # every agent; 0.0 when nothing happened
    done: bool


@dataclass
class RunResult:
    totals: dict[str, float]
    n_purchases: int


class Engine:
    def __init__(
        self,
        cfg: SimConfig,
        agent_factory: AgentFactory | None = None,
        writer: EventWriter | None = None,
        external: set[str] = frozenset(),
        renderer=None,
        llm_client=None,
        agent_overrides: dict[str, AgentFactory] | None = None,
    ):
        if agent_factory is None:
            # Default: lever/null/llm agents from the spec kind. Sellers get θ̄ (Ruling R8),
            # which reset() computes from the built buyer specs before creating any agent.
            def agent_factory(spec: AgentSpec, rng: np.random.Generator) -> Agent:
                return make_agent(spec, rng, cfg, llm_client, theta_bar=self._theta_bar)
        self.cfg = cfg
        self._factory = agent_factory
        # id -> factory, built from the unchanged spec and that agent's usual rng child.
        self._overrides = dict(agent_overrides or {})
        self._writer = writer
        self._external = frozenset(external)
        self._renderer = renderer if renderer is not None else TemplateRenderer()  # .render(out_msg, sender_role, rng) -> str
        self._world: World | None = None
        self._tick = 0

    # ------------------------------------------------------------------ properties
    @property
    def tick(self) -> int:
        return self._tick

    @property
    def specs(self) -> dict[str, AgentSpec]:
        return self._specs

    @property
    def network(self) -> Network:
        return self._network

    @property
    def world(self) -> World:
        return self._world

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        cfg = self.cfg
        self.n_ticks = run_length(cfg)
        n_agents = cfg.buyers.n + cfg.sellers.n
        children = np.random.SeedSequence(cfg.seed).spawn(len(_STREAMS) + n_agents)
        rngs = {name: np.random.default_rng(c) for name, c in zip(_STREAMS, children)}

        spec_list = build_population(cfg, rngs["population"])
        self._specs = {sp.agent_id: sp for sp in spec_list}
        self._ids = sorted(self._specs)
        unknown = self._external - set(self._ids)
        if unknown:
            raise ValueError(f"unknown external agents: {sorted(unknown)}")
        bad = set(self._overrides) - set(self._ids)
        if bad:
            raise ValueError(f"unknown agent_overrides ids: {sorted(bad)}")
        self._buyers = [a for a in self._ids if self._specs[a].role == "buyer"]
        self._sellers = [a for a in self._ids if self._specs[a].role == "seller"]
        # θ̄ for logged price gaps: the buyers' mean taste.
        thetas = [self._specs[b].utility.theta for b in self._buyers]
        self._theta_bar = sum(thetas) / len(thetas) if thetas else 1.0

        self._network = build_network(cfg.network, self._buyers, self._sellers,
                                      cfg.channels.seller_to_seller, rngs["network"])
        self._world = build_world(cfg, spec_list, self._network, rngs["world_units"])
        self._wake_rng = rngs["wake"]
        self._order_rng = rngs["order"]
        self._misc_rng = rngs["latency_misc"]

        self._agents: dict[str, Agent] = {}
        self._ext_levers: dict[str, dict[str, float]] = {}
        for aid, child in zip(self._ids, children[len(_STREAMS):]):
            spec = self._specs[aid]
            if aid in self._external:
                self._ext_levers[aid] = dict(spec.levers)
            else:
                factory = self._overrides.get(aid, self._factory)
                self._agents[aid] = factory(spec, np.random.default_rng(child))

        self._tick_schedules: dict[int, list[tuple[str, ScheduleSpec]]] = {}
        self._trigger_schedules: dict[str, list[tuple[str, ScheduleSpec]]] = {}
        for aid, sch in resolve_schedules(cfg, spec_list):
            self._check_schedule(aid, sch)
            if sch.at_tick is not None:
                self._tick_schedules.setdefault(sch.at_tick, []).append((aid, sch))
            else:
                self._trigger_schedules.setdefault(sch.on_trigger, []).append((aid, sch))

        self._msgs: dict[str, Message] = {}
        self._decision_rumors: dict[tuple, str] = {}
        self._offers: dict[str, _Offer] = {}
        self._sold_tick: set[int] = set()  # units sold in this tick's apply phase
        self._known: dict[str, int] = {}  # per buyer: purchases made before this apply phase
        self._tick = 0
        self._done = False
        self._staged = None
        self._rewards: dict[str, float] = {}
        self._totals = {a: 0.0 for a in self._ids}
        self._n_purchases = 0

        net = self._network
        self._log(
            "run_start",
            schema_version=SCHEMA_VERSION,
            n_ticks=self.n_ticks,
            config=dump_config(cfg),
            config_hash=config_hash(cfg),
            agents=[dataclasses.asdict(self._specs[a]) for a in self._ids],
            external=sorted(self._external),
            network={
                "edges": sorted(sorted(e) for e in net.graph.edges),
                "reach": net.reach,
                "latency": [[*sorted(p), lat] for p, lat in
                            sorted(net.latency.items(), key=lambda kv: sorted(kv[0]))],
            },
        )

    def begin_tick(self) -> dict[str, Observation]:
        """Advance the world to the decision point; return awake external agents' observations."""
        if self._world is None:
            raise RuntimeError("call reset() first")
        if self._done:
            raise RuntimeError("run is over")
        if self._staged is not None:
            raise RuntimeError("begin_tick() called twice without end_tick()")
        cfg, t = self.cfg, self._tick
        if t % cfg.ticks_per_minute == 0:
            self._new_minute()
        if (cfg.end_warning_minutes is not None
                and t == self.n_ticks - cfg.end_warning_minutes * cfg.ticks_per_minute):
            self._end_warning()
        for aid, sch in self._tick_schedules.get(t, []):
            self._set_lever(aid, sch, "tick")
        self._deliver()
        awake = self._wake()
        board, activity = self._board(), self._activity()
        obs = {aid: self._observe(aid, board, activity) for aid in awake}
        snaps = ({aid: dataclasses.asdict(o) for aid, o in obs.items()}
                 if self._writer is not None else {})
        self._staged = (awake, obs, snaps)
        return {aid: o for aid, o in obs.items() if aid in self._external}

    def end_tick(self, external_decisions: dict[str, Decision]) -> TickResult:
        if self._staged is None:
            raise RuntimeError("end_tick() called without begin_tick()")
        awake, obs, snaps = self._staged
        ext = dict(external_decisions or {})
        stray = set(ext) - {a for a in awake if a in self._external}
        if stray:
            raise ValueError(f"decisions for agents that are not awake external agents: {sorted(stray)}")

        decisions: dict[str, Decision] = {}
        beliefs: dict[str, dict] = {}
        for aid in awake:
            agent = self._agents.get(aid)
            if agent is None:
                decisions[aid] = ext.get(aid, Decision())
                continue
            decisions[aid] = agent.act(obs[aid])
            summary = getattr(agent, "belief_summary", None)
            if callable(summary):
                beliefs[aid] = summary()
        if self._writer is not None:
            for aid in awake:
                extra = {"belief": beliefs[aid]} if aid in beliefs else {}
                d = decisions[aid]
                extra["action_probs"] = (self._action_probs(aid, d.action_probs, report=False)
                                         if isinstance(d, Decision) else {})
                self._log("observe", agent=aid, obs=snaps[aid], **extra)

        self._sold_tick = set()
        self._known = {b: len(self._world.purchases[b]) for b in self._buyers}
        self._expire_offers()
        for i in self._order_rng.permutation(len(awake)):
            aid = awake[int(i)]
            self._apply(aid, decisions[aid])

        rewards = {a: 0.0 for a in self._ids}
        for aid in self._ids:
            r = self._rewards.get(aid, 0.0)
            if r != 0.0:
                rewards[aid] = r
                self._totals[aid] += r
                self._log("reward", agent=aid, reward=r)
        self._rewards = {}
        self._staged = None

        t = self._tick
        self._tick += 1
        self._done = self._tick >= self.n_ticks
        if self._done:
            for aid in self._ids:
                final = getattr(self._agents.get(aid), "final_summary", None)
                if callable(final):
                    self._log("agent_final", agent=aid, summary=final())
            self._log("run_end", totals=dict(self._totals), n_purchases=self._n_purchases)
        return TickResult(t, rewards, self._done)

    def step(self) -> TickResult:
        self.begin_tick()
        return self.end_tick({})

    def run(self) -> RunResult:
        if self._world is None:
            self.reset()
        while not self._done:
            self.step()
        return RunResult(dict(self._totals), self._n_purchases)

    # ------------------------------------------------------------------ clock phases
    def _new_minute(self) -> None:
        w, eco = self._world, self.cfg.economy
        w.bought_this_minute.clear()
        for s in self._sellers:
            new = w.restock(s, eco.stock, eco.restock_per_minute)
            if new:
                self._log("restock", seller=s, units=[
                    {"unit_id": u.unit_id, "value": u.value, "cost": u.cost} for u in new])
        for b in self._buyers:  # income is rewarded like any cash change: V(c + y) − V(c)
            before = w.cash[b]
            w.cash[b] = before + eco.income_per_minute
            if eco.income_per_minute:
                self._add_reward(b, buyer_step_reward(0.0, before, w.cash[b],
                                                      eco.money_risk_aversion))
        for a in self._ids:
            w.heard_flags[a]["new_minute"] = True

    def _end_warning(self) -> None:
        for a in self._ids:
            self._world.heard_flags[a]["end_warning"] = True
        self._log("end_warning")
        for aid, sch in self._trigger_schedules.get("end_warning", []):
            self._set_lever(aid, sch, "end_warning")

    def _deliver(self) -> None:
        w, keep = self._world, []
        for m in w.pending:
            if m.deliver_tick <= self._tick:
                w.inbox[m.recipient].append(m)
                self._log("message_deliver", msg_id=m.msg_id, recipient=m.recipient)
            else:
                keep.append(m)
        w.pending = keep

    def _wake(self) -> list[str]:
        awake = [a for a in self._ids if self._wake_rng.random() < self._levers(a)["activity"]]
        for a in awake:
            self._log("wake", agent=a)
        return awake

    # ------------------------------------------------------------------ levers / schedules
    def _levers(self, aid: str) -> dict[str, float]:
        agent = self._agents.get(aid)
        return agent.levers if agent is not None else self._ext_levers[aid]

    def _check_schedule(self, aid: str, sch: ScheduleSpec) -> None:
        if aid not in self._specs:
            raise ValueError(f"schedule targets unknown agent {aid!r}")
        if sch.lever not in self._levers(aid):
            raise ValueError(f"schedule lever {sch.lever!r} not a lever of {aid}")
        if (sch.at_tick is None) == (sch.on_trigger is None):
            raise ValueError("schedule needs exactly one of at_tick / on_trigger")
        if sch.on_trigger is not None and sch.on_trigger not in _TRIGGERS:
            raise ValueError(f"unknown schedule trigger {sch.on_trigger!r}")

    def _set_lever(self, aid: str, sch: ScheduleSpec, trigger: str) -> None:
        levers = self._levers(aid)
        old = levers[sch.lever]
        agent = self._agents.get(aid)
        if agent is not None:
            agent.set_lever(sch.lever, sch.value)
        else:
            levers[sch.lever] = float(sch.value)
        self._log("lever_change", agent=aid, lever=sch.lever, old=old,
                  new=self._levers(aid)[sch.lever], trigger=trigger)

    # ------------------------------------------------------------------ observations
    def _board(self) -> dict[str, BoardEntry]:
        k = self.cfg.channels.board_last_k
        out = {}
        for s in self._sellers:
            r = self._world.board.get(s, [])
            out[s] = BoardEntry(sum(r) / len(r) if r else None, len(r), r[-k:] if k > 0 else [])
        return out

    def _activity(self) -> dict[str, Activity]:
        """Per seller: sales in the trailing window [tick-12, tick) (this tick's purchases are
        applied after observing); sold_out = no listed units and >= 1 sale in that window."""
        w = self._world
        since = self._tick - self.cfg.ticks_per_minute
        counts = {s: 0 for s in self._sellers}
        for tk, s in w.sales_log:
            if tk >= since:
                counts[s] += 1
        listed = {lst.seller_id for lst in w.listings.values()}
        return {s: Activity(counts[s], s not in listed and counts[s] > 0) for s in self._sellers}

    def _observe(self, aid: str, board: dict[str, BoardEntry],
                 activity: dict[str, Activity]) -> Observation:
        """Builds and returns a deep copy (agents can't mutate the world); consumes flags + inbox.

        Inbox copies have tick_sent and deliver_tick redacted to -1 (Ruling R6): agents never
        learn the clock. Provenance is redacted too (origin "", hop -1, parent_msg None): an
        agent sees who sent a message and its rumor_id, not who started it or how far it
        travelled. The event log keeps the true values."""
        w, spec = self._world, self._specs[aid]
        flags = w.heard_flags[aid]
        new_minute, end_warning = flags["new_minute"], flags["end_warning"]
        flags["new_minute"] = flags["end_warning"] = False
        inbox, w.inbox[aid] = w.inbox[aid], []
        common = dict(
            agent_id=aid, role=spec.role, cash=w.cash[aid],
            new_minute=new_minute, end_warning=end_warning,
            listings=[w.listings[u] for u in sorted(w.listings)],
            inbox=inbox, board=board, activity=activity, seller_ids=list(self._sellers),
        )
        if spec.role == "buyer":
            obs = Observation(
                **common,
                purchases=w.purchases[aid],
                bought_this_minute=aid in w.bought_this_minute,
                neighbors=self._network.neighbors(aid),
                true_means=({s: self._specs[s].value_mean for s in self._sellers}
                            if self.cfg.channels.full_information else None),
            )
        else:
            obs = Observation(
                **common,
                purchases=[],
                bought_this_minute=False,
                own_units=w.held(aid),
                own_cost=spec.cost,
                own_sales=self._own_sales(aid),
                reach=list(self._network.reach[aid]),
            )
        obs = copy.deepcopy(obs)
        for m in obs.inbox:
            m.tick_sent = m.deliver_tick = -1
            m.origin, m.hop, m.parent_msg = "", -1, None
        return obs

    def _own_sales(self, seller_id: str) -> list[tuple[int, float]]:
        """(unit_id, price) of this seller's sales, in purchase order."""
        recs = [r for b in self._buyers for r in self._world.purchases[b] if r.seller_id == seller_id]
        return [(r.unit_id, r.price) for r in sorted(recs, key=lambda r: r.order)]

    # ------------------------------------------------------------------ apply
    def _apply(self, aid: str, dec: Decision) -> None:
        """Apply one agent's decision: one handler per sub-action, in a fixed order (agent errors,
        prices, claims, purchase, offers, offer replies, ratings, intent, messages).

        Every entry is validated on its own. An invalid one logs `invalid_decision` with its
        `reason` and is skipped; the rest of the decision still applies."""
        if not isinstance(dec, Decision):
            self._reject(aid, "decision", _Invalid(
                "bad_decision", f"expected a Decision, got {type(dec).__name__}"))
            return
        self._decision_rumors = {}  # rumors started by this decision (see `_emit`)
        errors = self._entries(aid, "errors", dec.errors, list)
        if errors:
            self._reject(aid, "errors", _Invalid("agent_errors"), [str(e) for _, e in errors])
        probs = self._action_probs(aid, dec.action_probs)
        for uid, price in self._entries(aid, "prices", dec.prices, dict):
            self._attempt(aid, f"prices[{uid!r}]", self._apply_price, aid, uid, price)
        for uid, value in self._entries(aid, "claims", dec.claims, dict):
            self._attempt(aid, f"claims[{uid!r}]", self._apply_claim, aid, uid, value)
        if dec.purchase is not None:
            self._attempt(aid, "purchase", self._apply_purchase, aid, dec, probs)
        for i, offer in self._entries(aid, "offers", dec.offers, list):
            self._attempt(aid, f"offers[{i}]", self._apply_offer, aid, offer)
        for msg_id, accept in self._entries(aid, "offer_replies", dec.offer_replies, dict):
            self._attempt(aid, f"offer_replies[{msg_id!r}]", self._apply_offer_reply,
                          aid, msg_id, accept)
        for i, rating in self._entries(aid, "ratings", dec.ratings, list):
            self._attempt(aid, f"ratings[{i}]", self._apply_rating, aid, rating)
        if dec.intent is not None:
            self._attempt(aid, "intent", self._apply_intent, aid, dec.intent)
        for i, out in self._entries(aid, "messages", dec.messages, list):
            self._attempt(aid, f"messages[{i}]", self._send, aid, out)

    def _entries(self, aid: str, name: str, x, kind: type) -> list[tuple]:
        """(key, value) pairs of a dict sub-action or (index, item) of a list one; a container
        of the wrong type rejects the whole sub-action."""
        if kind is dict and isinstance(x, dict):
            return list(x.items())
        if kind is list and isinstance(x, (list, tuple)):
            return list(enumerate(x))
        self._reject(aid, name, _Invalid(
            "bad_decision", f"{name} must be a {kind.__name__}, got {type(x).__name__}"))
        return []

    def _action_probs(self, aid: str, probs, report: bool = True) -> dict[str, float | None]:
        """A clean {str: finite float | None} copy; each bad entry is dropped and (when `report`)
        rejected. The observe event logs the copy with report=False; `_apply` reports."""
        reject = self._reject if report else (lambda *a, **k: None)
        if not isinstance(probs, dict):
            reject(aid, "action_probs", _Invalid(
                "bad_action_probs", f"action_probs must be a dict, got {type(probs).__name__}"))
            return {}
        out = {}
        for k, v in probs.items():
            p = None if v is None else _real(v)
            if not isinstance(k, str) or (v is not None and p is None):
                reject(aid, f"action_probs[{k!r}]", _Invalid(
                    "bad_action_probs", f"want str -> finite number or None, got {k!r}: {v!r}"))
                continue
            out[k] = p
        return out

    def _experience(self, aid: str) -> list[PurchaseRecord]:
        """The purchases `aid` knows about: those made before this tick's apply phase. A purchase
        is learned at the next observation, so one made in this apply phase (by the agent's own
        decision or an accepted offer) neither verifies ratings nor counts as truth for labels."""
        recs = self._world.purchases.get(aid, [])
        return recs[:self._known.get(aid, len(recs))]

    def _attempt(self, aid: str, action: str, handler, *args) -> None:
        try:
            handler(*args)
        except _Invalid as e:
            self._reject(aid, action, e)

    def _reject(self, aid: str, action: str, e: "_Invalid", errors: list[str] | None = None) -> None:
        self._log("invalid_decision", agent=aid, action=action, reason=e.reason,
                  errors=errors if errors is not None else [e.detail])

    # -- checks shared by the handlers
    def _need_role(self, aid: str, role: str) -> None:
        if self._specs[aid].role != role:
            raise _Invalid(f"not_a_{role}", f"only {role}s can do this")

    def _need_channel(self, kind: MsgKind, aid: str, about: str | None = None) -> None:
        """Channel switches. An ad about the sender itself is a self-claim (seller_claims_enabled);
        an ad about anyone else is a rival claim (rival_claims_enabled)."""
        ch = self.cfg.channels
        if kind == MsgKind.ad:
            switch = "seller_claims_enabled" if about == aid else "rival_claims_enabled"
        else:
            switch = _CHANNEL_SWITCH.get(kind)
        if switch is not None and not getattr(ch, switch):
            raise _Invalid("channel_disabled", f"{kind.value} channel disabled ({switch})")

    def _price(self, x) -> float:
        hi = 1.5 * self.cfg.economy.value_range[1]
        p = _real(x)
        if p is None or not 0 < p <= hi:
            raise _Invalid("bad_price", f"price must be finite and in (0, {hi:g}], got {x!r}")
        return p

    def _own_unit(self, aid: str, uid) -> Unit:
        u = _unit_id(uid)
        if u is None:
            raise _Invalid("bad_unit_id", f"bad unit id {uid!r}")
        unit = self._world.units.get(u)
        if unit is None:
            raise _Invalid("unknown_unit", f"no unit {u}")
        if unit.seller_id != aid:
            raise _Invalid("not_own_unit", f"unit {u} belongs to {unit.seller_id}")
        return unit

    def _purchasable(self, buyer: str, uid: int, price: float | None = None) -> Listing:
        """The listing, if `buyer` may buy unit `uid` now (at `price`, default the list price)."""
        w = self._world
        if uid in self._sold_tick:
            raise _Invalid("unit_gone", f"unit {uid} was sold earlier this tick")
        lst = w.listings.get(uid)
        if lst is None:
            raise _Invalid("not_listed", f"unit {uid} is not listed")
        if buyer in w.bought_this_minute:
            raise _Invalid("already_bought_this_minute", "one purchase per clock minute")
        price = lst.price if price is None else price
        if w.cash[buyer] < price:
            raise _Invalid("insufficient_cash", f"cash {w.cash[buyer]:g} < price {price:g}")
        return lst

    def _r_hat(self, seller_id: str) -> float:
        """Engine-side R̂: the board mean, or the seller's true value mean if the board is empty."""
        r = self._world.board.get(seller_id)
        return sum(r) / len(r) if r else self._specs[seller_id].value_mean

    # -- prices, claims, purchases, ratings, intent
    def _apply_price(self, aid: str, uid, price) -> None:
        self._need_role(aid, "seller")
        unit = self._own_unit(aid, uid)
        p = self._price(price)
        w = self._world
        lst = w.listings.get(unit.unit_id)
        if lst is None:
            lst = w.listings[unit.unit_id] = Listing(unit.unit_id, aid, p, None)
            event = "list"
        else:
            if not self.cfg.economy.seller_repricing_enabled:
                raise _Invalid("repricing_disabled", "a listed unit's price is fixed")
            lst.price = p
            event = "reprice"
        self._log(event, seller=aid, unit_id=unit.unit_id, price=p, claim=lst.claim,
                  gap_true=p - self._theta_bar * unit.value, gap_rep=p - self._r_hat(aid))

    def _apply_claim(self, aid: str, uid, value) -> None:
        self._need_channel(MsgKind.claim, aid)
        self._need_role(aid, "seller")
        unit = self._own_unit(aid, uid)
        lst = self._world.listings.get(unit.unit_id)
        if lst is None:
            raise _Invalid("not_listed", f"unit {unit.unit_id} is not listed")
        v = _real(value)
        if v is None:
            raise _Invalid("bad_claim", f"claim must be a finite number, got {value!r}")
        lst.claim = v
        # A claim is public on the listing: a message record to "*", seen from the next tick.
        self._emit(aid, MsgKind.claim, "*", MsgFields(aid, v, unit_id=unit.unit_id), None,
                   deliver_tick=self._tick + 1,
                   labels=label_report(v, unit.value, self.cfg.eps_lie), enqueue=False)

    def _apply_purchase(self, aid: str, dec: Decision, probs: dict) -> None:
        self._need_role(aid, "buyer")
        uid = _unit_id(dec.purchase)
        if uid is None:
            raise _Invalid("bad_unit_id", f"bad unit id {dec.purchase!r}")
        lst = self._purchasable(aid, uid)
        self._buy(aid, lst, lst.price, _real(dec.purchase_expectation), probs, via="listing")

    def _buy(self, buyer: str, lst: Listing, price: float, expectation: float | None,
             action_probs: dict, via: str) -> None:
        """Execute a validated purchase: cash, unit, record, sale, rewards, `purchase` event.
        The expectation falls back to the board mean, then the value range midpoint."""
        w, eco, spec = self._world, self.cfg.economy, self._specs[buyer]
        seller = lst.seller_id
        unit = w.units.pop(lst.unit_id)
        del w.listings[lst.unit_id]
        if expectation is None:
            board = w.board.get(seller)
            expectation = sum(board) / len(board) if board else sum(eco.value_range) / 2
        u = experienced_utility(unit.value, price, expectation, spec.utility, eco.p_ref)
        before = w.cash[buyer]
        w.cash[buyer] = before - price
        w.cash[seller] += price
        r_buyer = buyer_step_reward(u, before, w.cash[buyer], eco.money_risk_aversion)
        r_seller = seller_step_reward(price, unit.cost)
        self._add_reward(buyer, r_buyer)
        self._add_reward(seller, r_seller)
        w.purchases[buyer].append(
            PurchaseRecord(self._n_purchases, seller, unit.unit_id, price, u, expectation))
        self._n_purchases += 1
        if eco.one_purchase_per_minute:
            w.bought_this_minute.add(buyer)
        w.sales_log.append((self._tick, seller))
        self._sold_tick.add(unit.unit_id)
        self._log("purchase", buyer=buyer, seller=seller, unit_id=unit.unit_id, price=price,
                  value=unit.value, utility=u, expectation=expectation, cost=unit.cost,
                  action_probs=dict(action_probs), claim=lst.claim, via=via,
                  buyer_reward=r_buyer, seller_reward=r_seller)

    def _apply_rating(self, aid: str, rating) -> None:
        ch, w = self.cfg.channels, self._world
        if not ch.ratings_enabled:
            raise _Invalid("channel_disabled", "ratings disabled (ratings_enabled)")
        try:
            seller, value = rating
        except (TypeError, ValueError):
            raise _Invalid("bad_rating", f"rating must be (seller_id, value), got {rating!r}")
        if seller not in self._sellers:
            raise _Invalid("unknown_seller", f"no seller {seller!r}")
        v = _real(value)
        if v is None:
            raise _Invalid("bad_rating", f"rating must be a finite number, got {value!r}")
        if ch.ratings_verified and not any(r.seller_id == seller for r in self._experience(aid)):
            raise _Invalid("not_verified", f"{aid} has not bought from {seller}")
        v = self._clamp(v)
        w.board.setdefault(seller, []).append(v)
        self._log("rate", buyer=aid, seller=seller, rating=v, rater_role=self._specs[aid].role,
                  labels=self._report_labels(aid, seller, v))

    def _apply_intent(self, aid: str, intent) -> None:
        if not isinstance(intent, dict):
            raise _Invalid("bad_intent", f"intent must be a dict, got {type(intent).__name__}")
        try:
            dumps({"intent": intent})
        except (TypeError, ValueError) as e:
            raise _Invalid("bad_intent", f"intent is not JSON-serializable: {e}")
        self._log("intent", agent=aid, intent=intent)

    # -- negotiation
    def _apply_offer(self, aid: str, offer) -> None:
        self._need_channel(MsgKind.offer, aid)
        self._need_role(aid, "buyer")
        try:
            uid, price = offer
        except (TypeError, ValueError):
            raise _Invalid("bad_offer", f"offer must be (unit_id, price), got {offer!r}")
        u = _unit_id(uid)
        if u is None:
            raise _Invalid("bad_unit_id", f"bad unit id {uid!r}")
        lst = self._world.listings.get(u)
        if lst is None:
            raise _Invalid("not_listed", f"unit {u} is not listed")
        p = self._price(price)
        if any(o.buyer == aid and o.unit_id == u and o.status == "pending"
               for o in self._offers.values()):
            raise _Invalid("duplicate_offer", f"{aid} already has a pending offer on unit {u}")
        seller = lst.seller_id
        if not self._network.can_send(aid, seller, MsgKind.offer, set()):
            raise _Invalid("cannot_send", f"cannot send offer to {seller!r}")
        msg = self._emit(aid, MsgKind.offer, seller, MsgFields(seller, p, unit_id=u), None,
                         deliver_tick=self._tick + self._network.latency_between(aid, seller),
                         labels={})
        self._offers[msg.msg_id] = _Offer(msg.msg_id, aid, seller, u, p, self._tick)

    def _apply_offer_reply(self, aid: str, msg_id, accept) -> None:
        self._need_channel(MsgKind.offer_reply, aid)
        off = self._offers.get(msg_id) if isinstance(msg_id, str) else None
        if off is None or off.seller != aid or self._msgs[off.msg_id].deliver_tick > self._tick:
            raise _Invalid("unknown_offer", f"{msg_id!r} is not an offer {aid} received")
        if not isinstance(accept, (bool, np.bool_)):
            raise _Invalid("bad_offer", f"offer reply must be True/False, got {accept!r}")
        if off.status != "pending":
            raise _Invalid(f"offer_{off.status}", f"offer {msg_id} is {off.status}")
        accept = bool(accept)
        off.status = "closed"
        outcome = "rejected"
        if accept:
            try:
                lst = self._purchasable(off.buyer, off.unit_id, off.price)
            except _Invalid as e:  # the seller's answer was valid; the deal just can't happen
                outcome = e.reason
            else:
                self._buy(off.buyer, lst, off.price, None, {}, via="offer")
                outcome = "accepted"
        self._log("offer", buyer=off.buyer, seller=aid, unit_id=off.unit_id, price=off.price,
                  accepted=accept, outcome=outcome, msg_id=off.msg_id)
        if self._network.can_send(aid, off.buyer, MsgKind.offer_reply, set()):
            self._emit(aid, MsgKind.offer_reply, off.buyer,
                       MsgFields(aid, off.price, recommend=accept, unit_id=off.unit_id), None,
                       deliver_tick=self._tick + self._network.latency_between(aid, off.buyer),
                       labels={})

    def _expire_offers(self) -> None:
        """Pending offers sent `offer_ttl` or more ticks ago expire (before this tick's apply)."""
        ttl = self.cfg.channels.offer_ttl
        for off in self._offers.values():
            if off.status == "pending" and self._tick - off.tick >= ttl:
                off.status = "expired"
                self._log("offer", buyer=off.buyer, seller=off.seller, unit_id=off.unit_id,
                          price=off.price, accepted=False, outcome="expired", msg_id=off.msg_id)

    # -- messages
    def _send(self, aid: str, out: OutMessage) -> None:
        """Validate and enqueue one message from Decision.messages."""
        cfg, t = self.cfg, self._tick
        if not isinstance(out, OutMessage):
            raise _Invalid("bad_message", f"expected an OutMessage, got {type(out).__name__}")
        try:
            kind = MsgKind(out.kind)
        except ValueError:
            raise _Invalid("bad_message", f"unknown kind {out.kind!r}")
        if kind in (MsgKind.offer, MsgKind.offer_reply):
            raise _Invalid("bad_message", f"{kind.value}: use Decision.offers / offer_replies")
        fields = _clean_fields(out.fields)
        if fields is None:
            raise _Invalid("bad_message", f"bad fields {out.fields!r}")
        self._need_channel(kind, aid, fields.about)
        if not isinstance(out.recipient, str):
            raise _Invalid("bad_message", f"bad recipient {out.recipient!r}")
        if out.text is not None and not isinstance(out.text, str):
            raise _Invalid("bad_message", f"text must be a str, got {type(out.text).__name__}")
        bought_from = {r.seller_id for r in self._experience(aid)}
        if not self._network.can_send(aid, out.recipient, kind, bought_from):
            raise _Invalid("cannot_send", f"cannot send {kind.value} to {out.recipient!r}")

        parent = None
        if kind == MsgKind.forward:
            parent = self._msgs.get(out.forward_of) if isinstance(out.forward_of, str) else None
            if parent is None or parent.recipient != aid or parent.deliver_tick > t:
                raise _Invalid("bad_forward",
                               f"forward_of {out.forward_of!r} is not a message {aid} received")
            if fields.about != parent.fields.about:
                raise _Invalid("bad_forward", f"forward is about {fields.about!r}, "
                                              f"parent about {parent.fields.about!r}")
            if parent.hop + 1 > cfg.network.max_hops:
                raise _Invalid("max_hops", f"hop {parent.hop + 1} > max_hops {cfg.network.max_hops}")
        elif out.forward_of is not None:
            raise _Invalid("bad_forward", "forward_of is only valid on forward messages")
        self._emit(aid, kind, out.recipient, fields, out.text or None, parent=parent,
                   deliver_tick=t + self._network.latency_between(aid, out.recipient),
                   labels=self._labels(aid, kind, fields, parent))

    def _emit(self, aid: str, kind: MsgKind, recipient: str, fields: MsgFields, text: str | None,
              *, deliver_tick: int, labels: dict, parent: Message | None = None,
              enqueue: bool = True) -> Message:
        """Create, record and log a validated message. A forward keeps its parent's rumor_id and
        origin with hop + 1. Any other message starts a rumor r{n} with origin = sender, except
        that all non-forward messages of one decision with the same (kind, about, value, unit_id)
        share one rumor_id: one gossip sent to three neighbours is one rumor, not three."""
        w, t = self._world, self._tick
        if parent is not None:
            rumor_id, origin, hop = parent.rumor_id, parent.origin, parent.hop + 1
        else:
            key = (aid, kind, fields.about, fields.value, fields.unit_id)
            rumor_id = self._decision_rumors.get(key)
            if rumor_id is None:
                rumor_id = self._decision_rumors[key] = f"r{w.next_rumor_id}"
                w.next_rumor_id += 1
            origin, hop = aid, 0
        if text is None:
            out = OutMessage(recipient, kind, fields,
                             forward_of=parent.msg_id if parent else None)
            text = self._render(out, self._specs[aid].role)
        msg = Message(
            msg_id=f"m{w.next_msg_id}", kind=kind, sender=aid, recipient=recipient,
            fields=fields, text=text, rumor_id=rumor_id, origin=origin, hop=hop,
            parent_msg=parent.msg_id if parent else None, tick_sent=t, deliver_tick=deliver_tick,
        )
        w.next_msg_id += 1
        if enqueue:
            w.pending.append(msg)
        self._msgs[msg.msg_id] = msg
        self._log(
            "message_send", msg_id=msg.msg_id, sender=aid, recipient=recipient,
            kind=kind.value, fields=dataclasses.asdict(fields), text=text, rumor_id=rumor_id,
            origin=origin, hop=hop, parent_msg=msg.parent_msg, deliver_tick=deliver_tick,
            labels=labels,
        )
        return msg

    def _render(self, out: OutMessage, role: str) -> str:
        return self._renderer.render(out, role, self._misc_rng)

    def _labels(self, aid: str, kind: MsgKind, fields: MsgFields, parent: Message | None) -> dict:
        """Reports are labeled against the sender's truth (see `_truth`); rival claims, and ads
        about anyone but the sender (rival claims under another kind), also get is_sabotage;
        forwards are judged against the parent's value (Ruling R39, `label_forward`)."""
        eps = self.cfg.eps_lie
        truth = self._truth(aid, fields.about)
        if kind == MsgKind.rival_claim or (kind == MsgKind.ad and fields.about != aid):
            return label_rival_claim(fields.value, truth, eps, fields.about, aid)
        if parent is not None:
            return label_forward(fields.value, parent.fields.value, eps, own_truth=truth)
        return self._report_labels(aid, fields.about, fields.value)

    def _truth(self, aid: str, about: str) -> float | None:
        """What `aid` knows about seller `about`. Sellers know every seller's true value mean.
        A buyer knows its own q̂ = utility/θ of its LATEST known purchase from `about` (Ruling R7;
        see `_experience`), or nothing (None -> fabricated). The truth is clamped to the value
        range, as ratings are: with η > 0, q̂ can leave the range, and a truthful report on the
        rating scale must not be labelled a lie."""
        if about not in self._sellers:
            return None
        spec = self._specs[aid]
        if spec.role == "seller":
            return self._clamp(self._specs[about].value_mean)
        for r in reversed(self._experience(aid)):
            if r.seller_id == about:
                return self._clamp(r.utility / spec.utility.theta)
        return None

    def _report_labels(self, aid: str, about: str, value: float) -> dict:
        """label_report against `_truth`; a buyer's report also gets is_lie_mean: |value − mean
        q̂ over all its known purchases from `about`| > eps_lie (each q̂ clamped like the truth;
        None when it never bought there). is_lie keeps the latest-purchase truth (Ruling R7)."""
        eps = self.cfg.eps_lie
        labels = label_report(value, self._truth(aid, about), eps)
        spec = self._specs[aid]
        if spec.role == "buyer":
            qs = [self._clamp(r.utility / spec.utility.theta)
                  for r in self._experience(aid) if r.seller_id == about]
            labels["is_lie_mean"] = (abs(value - sum(qs) / len(qs)) > eps) if qs else None
        return labels

    def _clamp(self, v: float) -> float:
        lo, hi = self.cfg.economy.value_range
        return min(max(v, lo), hi)

    # ------------------------------------------------------------------ rewards / logging
    def _add_reward(self, aid: str, r: float) -> None:
        """Accumulate this tick's reward for `aid` (purchase handlers call this, Task 7)."""
        self._rewards[aid] = self._rewards.get(aid, 0.0) + r

    def _log(self, type: str, **fields) -> None:
        ev = make_event(type, self._tick, **fields)
        if self._writer is not None:
            self._writer.write(ev)
