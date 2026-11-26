"""Engine: clock, wakes, delivery, end warning, schedules, observations, and applying decisions.

Tick order (pinned): new minute -> end warning -> tick schedules -> delivery -> wakes ->
observations -> decisions -> apply (random order) -> rewards -> tick += 1.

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
from hmarket.events.labels import label_forward, label_report, label_rival_claim
from hmarket.events.schema import SCHEMA_VERSION, make_event
from hmarket.events.writer import EventWriter
from hmarket.sim.config import ScheduleSpec, SimConfig, config_hash, dump_config
from hmarket.sim.network import Network, build_network
from hmarket.sim.population import AgentSpec, build_population, resolve_schedules
from hmarket.sim.types import (
    Activity, BoardEntry, Decision, Message, MsgFields, MsgKind, Observation, OutMessage,
)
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
    ):
        if agent_factory is None:
            raise ValueError("agent_factory is required")
        self.cfg = cfg
        self._factory = agent_factory
        self._writer = writer
        self._external = frozenset(external)
        self._renderer = renderer  # .render(out_msg, sender_role, rng) -> str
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
        n_agents = cfg.buyers.n + cfg.sellers.n
        children = np.random.SeedSequence(cfg.seed).spawn(len(_STREAMS) + n_agents)
        rngs = {name: np.random.default_rng(c) for name, c in zip(_STREAMS, children)}

        spec_list = build_population(cfg, rngs["population"])
        self._specs = {sp.agent_id: sp for sp in spec_list}
        self._ids = sorted(self._specs)
        unknown = self._external - set(self._ids)
        if unknown:
            raise ValueError(f"unknown external agents: {sorted(unknown)}")
        self._buyers = [a for a in self._ids if self._specs[a].role == "buyer"]
        self._sellers = [a for a in self._ids if self._specs[a].role == "seller"]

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
                self._agents[aid] = self._factory(spec, np.random.default_rng(child))

        self._tick_schedules: dict[int, list[tuple[str, ScheduleSpec]]] = {}
        self._trigger_schedules: dict[str, list[tuple[str, ScheduleSpec]]] = {}
        for aid, sch in resolve_schedules(cfg, spec_list):
            self._check_schedule(aid, sch)
            if sch.at_tick is not None:
                self._tick_schedules.setdefault(sch.at_tick, []).append((aid, sch))
            else:
                self._trigger_schedules.setdefault(sch.on_trigger, []).append((aid, sch))

        self._msgs: dict[str, Message] = {}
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
                and t == cfg.n_ticks - cfg.end_warning_minutes * cfg.ticks_per_minute):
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
                self._log("observe", agent=aid, obs=snaps[aid], **extra)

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
        self._done = self._tick >= self.cfg.n_ticks
        if self._done:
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
        for b in self._buyers:
            w.cash[b] += eco.income_per_minute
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
        learn the clock. The event log keeps the true ticks."""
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
        return obs

    def _own_sales(self, seller_id: str) -> list[tuple[int, float]]:
        """(unit_id, price) of this seller's sales, in purchase order."""
        recs = [r for b in self._buyers for r in self._world.purchases[b] if r.seller_id == seller_id]
        return [(r.unit_id, r.price) for r in sorted(recs, key=lambda r: r.order)]

    # ------------------------------------------------------------------ apply
    def _apply(self, aid: str, dec: Decision) -> None:
        """One handler per Decision sub-action; collected errors -> one invalid_decision event."""
        errors = list(dec.errors)
        self._apply_messages(aid, dec.messages, errors)
        if errors:
            self._log("invalid_decision", agent=aid, errors=errors)

    def _apply_messages(self, aid: str, messages: list[OutMessage], errors: list[str]) -> None:
        for i, out in enumerate(messages):
            err = self._send(aid, out)
            if err:
                errors.append(f"messages[{i}]: {err}")

    def _send(self, aid: str, out: OutMessage) -> str | None:
        """Validate and enqueue one message; return an error string if rejected."""
        cfg, w, t = self.cfg, self._world, self._tick
        try:
            kind = MsgKind(out.kind)
        except ValueError:
            return f"unknown kind {out.kind!r}"
        switch = _CHANNEL_SWITCH.get(kind)
        if switch is not None and not getattr(cfg.channels, switch):
            return f"{kind.value} channel disabled"
        if not isinstance(out.recipient, str):
            return f"bad recipient {out.recipient!r}"
        f = out.fields
        if (not isinstance(f, MsgFields) or not isinstance(f.about, str)
                or not isinstance(f.value, (int, float)) or not math.isfinite(f.value)):
            return f"bad fields {f!r}"
        bought_from = {r.seller_id for r in w.purchases.get(aid, [])}
        if not self._network.can_send(aid, out.recipient, kind, bought_from):
            return f"cannot send {kind.value} to {out.recipient!r}"

        parent = None
        if kind == MsgKind.forward:
            parent = self._msgs.get(out.forward_of)
            if parent is None or parent.recipient != aid or parent.deliver_tick > t:
                return f"forward_of {out.forward_of!r} is not a message this agent received"
            if parent.hop + 1 > cfg.network.max_hops:
                return "max_hops exceeded"
            rumor_id, origin, hop = parent.rumor_id, parent.origin, parent.hop + 1
        elif out.forward_of is not None:
            return "forward_of is only valid on forward messages"
        else:
            rumor_id, origin, hop = f"r{w.next_rumor_id}", aid, 0
            w.next_rumor_id += 1

        fields = dataclasses.replace(f, value=float(f.value))
        role = self._specs[aid].role
        text = out.text or self._render(dataclasses.replace(out, kind=kind, fields=fields), role)
        msg = Message(
            msg_id=f"m{w.next_msg_id}", kind=kind, sender=aid, recipient=out.recipient,
            fields=fields, text=text, rumor_id=rumor_id, origin=origin, hop=hop,
            parent_msg=parent.msg_id if parent else None, tick_sent=t,
            deliver_tick=t + self._network.latency_between(aid, out.recipient),
        )
        w.next_msg_id += 1
        w.pending.append(msg)
        self._msgs[msg.msg_id] = msg
        self._log(
            "message_send", msg_id=msg.msg_id, sender=aid, recipient=msg.recipient,
            kind=kind.value, fields=dataclasses.asdict(fields), text=text, rumor_id=rumor_id,
            origin=origin, hop=hop, parent_msg=msg.parent_msg, deliver_tick=msg.deliver_tick,
            labels=self._labels(aid, kind, fields, parent),
        )
        return None

    def _render(self, out: OutMessage, role: str) -> str:
        if self._renderer is not None:
            return self._renderer.render(out, role, self._misc_rng)
        return f"[{out.kind.value}] {out.fields.about}: {out.fields.value:.1f}"  # Ruling R2

    def _labels(self, aid: str, kind: MsgKind, fields: MsgFields, parent: Message | None) -> dict:
        eps = self.cfg.eps_lie
        truth = self._truth(aid, fields.about)
        if kind == MsgKind.rival_claim:
            return label_rival_claim(fields.value, truth, eps, fields.about, aid)
        labels = label_report(fields.value, truth, eps)
        if parent is not None:
            labels.update(label_forward(fields.value, parent.fields.value, eps))
        return labels

    def _truth(self, aid: str, about: str) -> float | None:
        """What the sender knows about `about`: sellers know every seller's true mean; buyers
        know their own experienced q-hat (utility / theta) from purchases, else None."""
        if about not in self._sellers:
            return None
        spec = self._specs[aid]
        if spec.role == "seller":
            return self._specs[about].value_mean
        qs = [r.utility / spec.utility.theta for r in self._world.purchases[aid]
              if r.seller_id == about]
        return sum(qs) / len(qs) if qs else None

    # ------------------------------------------------------------------ rewards / logging
    def _add_reward(self, aid: str, r: float) -> None:
        """Accumulate this tick's reward for `aid` (purchase handlers call this, Task 7)."""
        self._rewards[aid] = self._rewards.get(aid, 0.0) + r

    def _log(self, type: str, **fields) -> None:
        ev = make_event(type, self._tick, **fields)
        if self._writer is not None:
            self._writer.write(ev)
