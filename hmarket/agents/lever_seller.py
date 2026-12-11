"""The lever seller (spec 5.2): pricing, facetious pricing, adaptation, claims, ads, sabotage,
counter-gossip and offer replies, all set by levers.

Each `act` runs, in order: perceived reputation R̂, the negative signal, adaptation (when the
cooldown has passed), pricing, claims on new listings, ads, sabotage, counter-gossip, offer
replies, and finally the intent for the planned messages and the new listing claims (Ruling
R14: the same decision's intent covers them). With `channels` given, disabled
channels are not used (Ruling R11).

Agents never see ticks, so time is counted in wakes and observed minutes:
- The reprice cooldown counts wakes since the last reprice, starting from the first listing
  (before anything is listed there is no market feedback to adapt to).
- "Ratings in the last minute": each wake, ratings that newly appeared on the board since the
  previous wake (count increase, read off the tail of `last`) and complaints in the inbox are
  added to a window. The window holds everything since the last wake that carried `new_minute`;
  on such a wake it is read (it then covers the minute just ended) and reset afterwards.
- Counter-gossip fires at most once per observed minute.
- Share changes (retaliation target) compare sales shares with those at the previous wake that
  saw any sales.
- The sales target is `max(1, restock_per_minute)`, so a no-restock run never divides by zero.

`Decision.action_probs` holds the probability of each discrete draw made this wake, multiplied
per key: "facetious" (per priced unit: whether it moved and which way), "inflation" (claim and
ad inflation), "ad", "sabotage", "recipients" (the random half of the reach, per plan).
"""
from __future__ import annotations

import math

import numpy as np

from hmarket.agents.base import BaseAgent
from hmarket.sim.config import ChannelConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Listing, MsgFields, MsgKind, Observation, OutMessage

# Constants (call).
PSI = 0.5  # price push when a rival sold out
NEG_EPS = 2.0  # a rating this far below R̂ counts as negative
SABOTAGE_DEPTH = 4.0  # how far below the rival's mean a rival claim goes, per unit sabotage_rate
LOG_M_BOUNDS = (math.log(0.25), math.log(4.0))  # adaptation moves prices 0.25x..4x (Ruling R13)

_INFLATION_GRID = np.arange(0.0, 9.0)  # claim inflation i ∈ {0..8}
_MIN_PRICE = 0.01
_MAX_PRICE = 30.0


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class LeverSeller(BaseAgent):
    def __init__(self, spec: AgentSpec, rng: np.random.Generator,
                 value_range: tuple[float, float], theta_bar: float = 1.0,
                 restock_per_minute: int = 2, channels: ChannelConfig | None = None, *,
                 seller_repricing_enabled: bool = True):
        super().__init__(spec, rng)
        ch = channels if channels is not None else ChannelConfig()  # None: all enabled
        self._can_claim = ch.seller_claims_enabled  # listing claims and ads about self
        self._can_rival = ch.rival_claims_enabled  # sabotage and retaliation
        self._can_offer = ch.negotiation
        self._can_reprice = seller_repricing_enabled
        self.lo, self.hi = float(value_range[0]), float(value_range[1])
        self.span = self.hi - self.lo
        self.max_price = min(_MAX_PRICE, 1.5 * self.hi)
        self.theta_bar = float(theta_bar)
        self.target = max(1.0, float(restock_per_minute))  # sales target per minute
        self.value_mean = (spec.value_mean if spec.value_mean is not None
                           else (self.lo + self.hi) / 2)
        self.log_m = 0.0  # log price multiplier, moved by adaptation
        self._listed_any = False
        self._since_reprice = 0  # wakes since the last reprice (or the first listing)
        self._board_seen = 0  # own rating count already seen
        self._neg_events = 0  # complaints + low ratings in the current window
        self._countered = False  # counter-gossip already sent this observed minute
        self._ad_sent = False  # an ad (or defend) already planned this observed minute
        self._rival_sent = False  # a rival claim (or retaliation) already planned this minute
        self._prev_shares: dict[str, float] | None = None
        self._r_hat = self.value_mean
        self._neg = 0.0
        self._probs: dict[str, float] = {}

    # ------------------------------------------------------------------ act
    def act(self, obs: Observation) -> Decision:
        dec = Decision()
        self._probs = dec.action_probs  # probabilities of this wake's realized draws (`_p`)
        me, act = self.agent_id, obs.activity
        rivals = sorted(s for s in obs.seller_ids if s != me)
        sales = act[me].sales_last_minute if me in act else 0
        if obs.new_minute:
            self._countered = False
            self._ad_sent = self._rival_sent = False
        self._r_hat = r_hat = self._reputation(obs, sales)
        self._neg = neg = self._negative_signal(obs, r_hat, sales)
        reprice = self._can_reprice and self._adapt(obs, rivals, sales, neg)

        listed = {lst.unit_id: lst for lst in obs.listings if lst.seller_id == me}
        for u in obs.own_units:
            if reprice or u.unit_id not in listed:
                dec.prices[u.unit_id] = self._price(u.value, r_hat, self._cost(obs))
                self._listed_any = True
                if self._can_claim and u.unit_id not in listed:
                    dec.claims[u.unit_id] = float(u.value + self._inflation())

        plans: list[tuple[str, MsgKind, str, float]] = []  # (label, kind, about, value)
        lv = self.levers
        if self._can_claim and not self._ad_sent and self._bernoulli("ad", lv["gossip_rate"]):
            self._ad_sent = True
            plans.append(("ad", MsgKind.ad, me, self._ad_value()))
        if (self._can_rival and rivals and not self._rival_sent
                and self._bernoulli("sabotage", lv["sabotage_rate"])):
            self._rival_sent = True
            top = min(rivals, key=lambda r: (-act[r].sales_last_minute if r in act else 0, r))
            plans.append(("rival_claim", MsgKind.rival_claim, top, self._rival_value(obs, top)))
        if neg > 0.5 and not self._countered:
            self._countered = True
            target = (self._retaliation_target(obs, rivals)
                      if self._can_rival and lv["sabotage_rate"] > 0.5
                      and not self._rival_sent else None)
            if target is not None:
                self._rival_sent = True
                plans.append(("retaliate", MsgKind.rival_claim, target,
                              self._rival_value(obs, target)))
            elif self._can_claim and not self._ad_sent:
                self._ad_sent = True
                plans.append(("defend", MsgKind.ad, me, self._ad_value()))
        self._note_shares(obs)

        if self._can_offer:
            self._reply_offers(obs, listed, dec)
        if obs.new_minute:
            self._neg_events = 0  # the window just read covered the minute that ended

        entries: list[dict] = []
        reach = sorted(obs.reach)
        if plans and reach:
            entries += [{"kind": p[0], "about": p[2], "planned_value": p[3]} for p in plans]
            for _, kind, about, value in plans:
                dec.messages += [OutMessage(r, kind, MsgFields(about, value))
                                 for r in self._recipients(reach)]
        entries += [{"kind": "claim", "about": me, "unit_id": uid, "planned_value": v}
                    for uid, v in dec.claims.items()]
        if entries:
            dec.intent = {
                "kind": "+".join(dict.fromkeys(e["kind"] for e in entries)),
                "about": entries[0]["about"], "planned_value": entries[0]["planned_value"],
                "plans": entries,
            }
        return dec

    def _p(self, key: str, p: float) -> None:
        """Multiply the probability of a realized draw into action_probs[key] (Ruling R28: the
        product of all values is the probability of the wake's discrete outcomes; continuous
        draws (facetious size, rival-claim noise) have densities and are not included)."""
        self._probs[key] = self._probs.get(key, 1.0) * float(p)

    def _bernoulli(self, key: str, p: float) -> bool:
        hit = bool(self.rng.random() < p)
        self._p(key, p if hit else 1.0 - p)
        return hit

    def belief_summary(self) -> dict:
        """{"r_hat", "log_m", "neg"} for the observe event (JSON-safe floats)."""
        return {"r_hat": float(self._r_hat), "log_m": float(self.log_m), "neg": float(self._neg)}

    # ------------------------------------------------------------------ signals
    def _reputation(self, obs: Observation, sales: int) -> float:
        """R̂ = (board mean, or value_mean if empty) × (0.8 + 0.4·min(1, sales/target))."""
        e = obs.board.get(self.agent_id)
        base = e.mean if e is not None and e.mean is not None else self.value_mean
        return float(base * (0.8 + 0.4 * min(1.0, sales / self.target)))

    def _negative_signal(self, obs: Observation, r_hat: float, sales: int) -> float:
        """neg = min(1, (#complaints + #ratings below R̂ − NEG_EPS in the window)
        / max(1, sales))."""
        e = obs.board.get(self.agent_id)
        if e is not None:
            new = e.count - self._board_seen
            self._board_seen = e.count
            if new > 0:
                fresh = e.last[-new:] if new < len(e.last) else e.last
                self._neg_events += sum(v < r_hat - NEG_EPS for v in fresh)
        self._neg_events += sum(m.kind == MsgKind.complaint for m in obs.inbox)
        return min(1.0, self._neg_events / max(1, sales))

    def _adapt(self, obs: Observation, rivals: list[str], sales: int, neg: float) -> bool:
        """logM += responsiveness·[(sales − target)/target + PSI·rival_sold_out
        − rumor_reaction·neg], clamped to LOG_M_BOUNDS, once `reprice_cooldown` wakes have
        passed. True = reprice."""
        if not self._listed_any:
            return False
        self._since_reprice += 1
        lv = self.levers
        if self._since_reprice < lv["reprice_cooldown"]:
            return False
        self._since_reprice = 0
        rival_out = any(obs.activity[r].sold_out for r in rivals if r in obs.activity)
        self.log_m += lv["responsiveness"] * ((sales - self.target) / self.target
                                              + PSI * rival_out - lv["rumor_reaction"] * neg)
        self.log_m = min(LOG_M_BOUNDS[1], max(LOG_M_BOUNDS[0], self.log_m))
        return True

    # ------------------------------------------------------------------ pricing
    def _cost(self, obs: Observation) -> float:
        if obs.own_cost is not None:
            return float(obs.own_cost)
        return float(self.spec.cost) if self.spec.cost is not None else 0.0

    def _price(self, q: float, r_hat: float, c: float) -> float:
        """p* = c + markup·[unit_honesty·θ̄·q + (1 − unit_honesty)·R̂ − c], p = p*·exp(logM),
        then a facetious move ±|N(0, facetious_scale·span)|, clamped to [0.01, max price]."""
        lv = self.levers
        h = lv["unit_honesty"]
        p = c + lv["markup"] * (h * self.theta_bar * q + (1 - h) * r_hat - c)
        p = max(c, p * math.exp(self.log_m))  # adaptation never prices below cost
        if self._bernoulli("facetious", lv["facetious_prob"]):
            d = abs(self.rng.normal(0.0, lv["facetious_scale"] * self.span))
            p += d if self._bernoulli("facetious", lv["facetious_up_bias"]) else -d
        return float(min(self.max_price, max(_MIN_PRICE, p)))

    # ------------------------------------------------------------------ talk
    def _inflation(self) -> float:
        """i ∈ {0..8} by softmax of U(i) = i − i/(1 − truthfulness + 1e-3) (temperature 1)."""
        i = _INFLATION_GRID
        probs = _softmax(i - i / (1 - self.levers["truthfulness"] + 1e-3))
        k = int(self.rng.choice(len(i), p=probs))
        self._p("inflation", probs[k])
        return float(i[k])

    def _ad_value(self) -> float:
        return float(self.value_mean + self._inflation())

    def _rival_value(self, obs: Observation, rival: str) -> float:
        """max(lo, (rival board mean, or the range midpoint) − SABOTAGE_DEPTH·sabotage_rate
        − |N(0,1)|)."""
        e = obs.board.get(rival)
        base = e.mean if e is not None and e.mean is not None else (self.lo + self.hi) / 2
        depth = SABOTAGE_DEPTH * self.levers["sabotage_rate"]
        return float(max(self.lo, base - depth - abs(self.rng.standard_normal())))

    def _shares(self, obs: Observation) -> dict[str, float] | None:
        total = sum(a.sales_last_minute for a in obs.activity.values())
        if total <= 0:
            return None
        return {s: a.sales_last_minute / total for s, a in obs.activity.items()}

    def _note_shares(self, obs: Observation) -> None:
        shares = self._shares(obs)
        if shares is not None:
            self._prev_shares = shares

    def _retaliation_target(self, obs: Observation, rivals: list[str]) -> str | None:
        """The rival whose share rose most while this seller's fell (ties: lowest id)."""
        now, before = self._shares(obs), self._prev_shares
        if now is None or before is None:
            return None
        me = self.agent_id
        if now.get(me, 0.0) >= before.get(me, 0.0):
            return None
        rises = {r: now.get(r, 0.0) - before.get(r, 0.0) for r in rivals}
        best = min(rivals, key=lambda r: (-rises[r], r)) if rivals else None
        return best if best is not None and rises[best] > 0 else None

    def _recipients(self, reach: list[str]) -> list[str]:
        """⌈|reach|/2⌉ random reach buyers, in reach order (each subset equally likely)."""
        k = math.ceil(len(reach) / 2)
        idx = self.rng.choice(len(reach), size=k, replace=False)
        self._p("recipients", 1 / math.comb(len(reach), k))
        return [reach[int(i)] for i in sorted(idx)]

    # ------------------------------------------------------------------ offers
    def _reply_offers(self, obs: Observation, listed: dict[int, Listing],
                      dec: Decision) -> None:
        """Accept an offer ≥ c + 0.5·(listing price − c); reject offers on unlisted units."""
        c = self._cost(obs)
        for m in obs.inbox:
            if m.kind != MsgKind.offer:
                continue
            lst = listed.get(m.fields.unit_id)
            dec.offer_replies[m.msg_id] = (lst is not None
                                           and m.fields.value >= c + 0.5 * (lst.price - c))
