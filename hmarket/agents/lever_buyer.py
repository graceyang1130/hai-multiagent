"""The lever buyer (spec 5.1): the default bounded-rational buyer, whose behavior is set by levers.

Each `act` runs, in order: forgetting on a new minute, learning from new purchases (and scoring
the sources that reported on that seller), the rating board, the inbox, herding on activity,
price as signal, the logit choice, reports about the latest new purchase, and forwarding.
Herding and price signal are applied once per observed minute, on the observation carrying
`new_minute` (Ruling R10). With `channels` given, disabled channels are not used (Ruling R11).
Under full information (`obs.true_means` given), the first such observation sets each seller's
belief to μ = true mean, τ = 1/SIGMA_E².
The purchase expectation is E[q | p, info] (Ruling R16): μ plus the claim shift, plus, once the
own-purchase price line q̂ ≈ a + b·p is fitted, price_signal_reliance·((a + b·p) − μ) at the
chosen listing's price. The line is used only when own-purchase prices span ≥ MIN_PRICE_SPREAD,
and its prediction is clipped to the value range, here and in the price signal (Ruling R17).
The final expectation is clipped to the value range too (Ruling R18).

A purchase is reported when its PurchaseRecord is first seen (the next observation after the
purchase), since the engine only counts it as experience from then on.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Callable

import numpy as np

from hmarket.agents.base import BaseAgent
from hmarket.agents.beliefs import BeliefBook, TrustBook, certainty_equivalent
from hmarket.sim.config import ChannelConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import (
    Decision, Listing, MsgFields, MsgKind, Observation, OutMessage, PurchaseRecord,
)

# Constants (call).
SIGMA_E = 3.0  # sd of one experience around the seller's mean, q̂ scale
TAU_RATING = TAU_GOSSIP = 1 / 9
TAU_HERD = TAU_PRICE = 1 / 16
TRUST_EPS = 2.0  # a report within this of own q̂ counts as accurate
EXPLORE_C = 2.0
LIE_GAIN = 2.0
N_CE_SAMPLES = 64

BOARD = "board"  # trust source id of the rating board
_SIGNAL_KINDS = (MsgKind.gossip, MsgKind.forward, MsgKind.ad, MsgKind.rival_claim)
_RUMOR_KINDS = (MsgKind.gossip, MsgKind.forward)
_REPORT_GRID = np.arange(-6.0, 7.0)  # report offsets from q̂
_SCARCITY_MINUTES = 5
MIN_PRICE_SPREAD = 1.0  # own-purchase prices must span this much to fit a price line (R17)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class LeverBuyer(BaseAgent):
    def __init__(self, spec: AgentSpec, rng: np.random.Generator,
                 value_range: tuple[float, float], n_sellers: int,
                 channels: ChannelConfig | None = None):
        super().__init__(spec, rng)
        ch = channels if channels is not None else ChannelConfig()  # None: all enabled
        self._can_rate = ch.ratings_enabled
        self._can_gossip = ch.gossip_enabled
        self._can_complain = ch.complaints_enabled
        self._seller_ids: list[str] = []
        lo, hi = value_range
        self.lo, self.hi = float(lo), float(hi)
        self.span = float(hi - lo)
        self.n_sellers = int(n_sellers)
        self.theta = spec.utility.theta if spec.utility is not None else 1.0
        self.beliefs = BeliefBook(prior_mu=(lo + hi) / 2)
        self.trust = TrustBook()
        self._n_seen = 0  # purchase records already learned from
        self._residuals: dict[str, list[float]] = {}  # per seller: q̂ − μ before the update
        # per seller: source -> its latest report since the last purchase from that seller
        self._pending: dict[str, dict[str, float]] = {}
        self._board_seen: dict[str, int] = {}  # per seller: rating count already used
        self._heard: set[str] = set()  # rumor ids received
        self._hearers: dict[str, set[str]] = {}  # rumor id -> neighbors that sent it to us
        self._forwarded: set[str] = set()  # rumor ids already decided on
        self._sold_out: deque[set[str]] = deque(maxlen=_SCARCITY_MINUTES)  # per observed minute
        self._informed = False  # beliefs set from true means (full information)

    # ------------------------------------------------------------------ act
    def act(self, obs: Observation) -> Decision:
        dec = Decision()
        self._seller_ids = list(obs.seller_ids)
        if obs.true_means is not None and not self._informed:
            self._informed = True
            for s, mean in obs.true_means.items():
                self.beliefs.set(s, mean, 1 / SIGMA_E**2)
        for s in obs.seller_ids:
            self.beliefs.mu(s)  # every seller starts at the prior, so decay covers them all
        if obs.new_minute:
            m = self.levers["memory"]
            self.beliefs.decay(m)
            self.trust.decay(m)
        self._note_scarcity(obs)
        latest = self._learn_purchases(obs)
        self._read_board(obs)
        self._read_inbox(obs)
        if obs.new_minute:
            self._herd(obs)
            self._price_signal(obs)
        if not obs.bought_this_minute:
            self._choose(obs, dec)
        if latest is not None:
            self._report(obs, *latest, dec)
        if self._can_gossip:
            self._forward(obs, dec)
        return dec

    def belief_summary(self) -> dict:
        """{"beliefs": {seller: [mu, tau]}} for the observe event (JSON-safe floats)."""
        return {"beliefs": {s: [float(self.beliefs.mu(s)), float(self.beliefs.tau(s))]
                            for s in self._seller_ids}}

    def final_summary(self) -> dict:
        """The `agent_final` event payload: beliefs plus trust in every source with evidence."""
        return {**self.belief_summary(),
                "trust": {s: float(t) for s, t in self.trust.with_evidence().items()}}

    # ------------------------------------------------------------------ learning
    def _note_scarcity(self, obs: Observation) -> None:
        if obs.new_minute or not self._sold_out:
            self._sold_out.append(set())
        self._sold_out[-1].update(s for s, a in obs.activity.items() if a.sold_out)

    def _scarcity(self, seller: str) -> float:
        if not self._sold_out:
            return 0.0
        return sum(seller in m for m in self._sold_out) / len(self._sold_out)

    def _learn_purchases(self, obs: Observation) -> tuple[PurchaseRecord, float] | None:
        new = obs.purchases[self._n_seen:]
        self._n_seen = len(obs.purchases)
        latest = None
        for rec in new:
            s, q = rec.seller_id, rec.utility / self.theta
            self._residuals.setdefault(s, []).append(q - self.beliefs.mu(s))
            self.beliefs.update(s, q, 1 / SIGMA_E**2, 1.0)
            for src, v in self._pending.pop(s, {}).items():
                self.trust.score(src, abs(v - q) <= TRUST_EPS)
            latest = (rec, q)
        return latest

    def _read_board(self, obs: Observation) -> None:
        tr = self.trust.trust(BOARD)
        for s, e in obs.board.items():
            new = e.count - self._board_seen.get(s, 0)
            self._board_seen[s] = e.count
            if new > 0 and e.mean is not None:
                self.beliefs.update(s, e.mean, TAU_RATING, new * tr)
                self._pending.setdefault(s, {})[BOARD] = e.mean

    def _read_inbox(self, obs: Observation) -> None:
        lv, sellers = self.levers, set(obs.seller_ids)
        for m in obs.inbox:
            rid = m.rumor_id
            heard = rid in self._heard
            self._heard.add(rid)
            if m.kind in _RUMOR_KINDS:
                self._hearers.setdefault(rid, set()).add(m.sender)
            about, v = m.fields.about, m.fields.value
            if m.kind not in _SIGNAL_KINDS or about not in sellers:
                continue
            # Recorded for trust scoring before the open-mindedness filter: a lie too big to
            # believe still counts against its sender once experience shows it was wrong.
            self._pending.setdefault(about, {})[m.sender] = v
            if abs(v - self.beliefs.mu(about)) > lv["open_mindedness"] * self.span:
                continue
            w = (lv["rumor_susceptibility"] * self.trust.trust(m.sender)
                 * (1 - lv["echo_dedup"] * heard))
            self.beliefs.update(about, v, TAU_GOSSIP, w)

    def _herd(self, obs: Observation) -> None:
        h = self.levers["herding"]
        total = sum(a.sales_last_minute for a in obs.activity.values())
        if h <= 0 or total <= 0:
            return
        mu_market = float(np.mean([self.beliefs.mu(s) for s in obs.activity]))
        for s, a in obs.activity.items():
            share = a.sales_last_minute / total
            self.beliefs.update(s, mu_market + (share - 1 / self.n_sellers) * self.span,
                                TAU_HERD, h)

    def _price_model(self, obs: Observation) -> Callable[[float], float] | None:
        """p -> q̂ predicted by the least-squares line q̂ ≈ a + b·p over own purchases, clipped
        to the value range (Ruling R17). None when price_signal_reliance is 0, with fewer than
        3 own purchases, or when their prices span less than MIN_PRICE_SPREAD."""
        if self.levers["price_signal_reliance"] <= 0 or len(obs.purchases) < 3:
            return None
        p = np.array([rec.price for rec in obs.purchases])
        if np.ptp(p) < MIN_PRICE_SPREAD:
            return None
        q = np.array([rec.utility for rec in obs.purchases]) / self.theta
        (a, b), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(p), p]), q, rcond=None)
        lo, hi = self.lo, self.hi
        return lambda price: float(min(hi, max(lo, a + b * price)))

    def _price_signal(self, obs: Observation) -> None:
        predict = self._price_model(obs)
        if predict is None:
            return
        r = self.levers["price_signal_reliance"]
        prices: dict[str, list[float]] = {}
        for lst in obs.listings:
            prices.setdefault(lst.seller_id, []).append(lst.price)
        for s, ps in prices.items():  # one update per seller, at its mean listed price (R12)
            self.beliefs.update(s, predict(float(np.mean(ps))), TAU_PRICE, r)

    # ------------------------------------------------------------------ choice
    def _wtp(self, seller: str) -> float:
        """θ·CE over predictive samples around a Thompson draw μ̃, plus an exploration bonus."""
        lv = self.levers
        mu, tau = self.beliefs.mu(seller), self.beliefs.tau(seller)
        sd = 1 / math.sqrt(tau)
        mu_t = mu + lv["exploration"] * self.rng.standard_normal() * sd
        res = self._residuals.get(seller, [])
        if len(res) >= 3:
            samples = mu_t + self.rng.choice(np.asarray(res), size=N_CE_SAMPLES)
        else:
            samples = mu_t + self.rng.normal(0.0, math.sqrt(1 / tau + SIGMA_E**2), N_CE_SAMPLES)
        return (self.theta * certainty_equivalent(samples, lv["risk_aversion"])
                + lv["exploration"] * EXPLORE_C * sd)

    def _claim_shift(self, lst: Listing) -> float:
        """claim_reliance·T(seller)·θ·(claim − μ), in utility units (0 without a claim)."""
        if lst.claim is None:
            return 0.0
        s = lst.seller_id
        return (self.levers["claim_reliance"] * self.trust.trust(s) * self.theta
                * (lst.claim - self.beliefs.mu(s)))

    def _choose(self, obs: Observation, dec: Decision) -> None:
        """Logit choice over affordable listings plus waiting (score 0)."""
        options = [lst for lst in obs.listings if lst.price <= obs.cash]
        wtp: dict[str, float] = {}
        scores = [0.0]
        for lst in options:
            if lst.seller_id not in wtp:
                wtp[lst.seller_id] = self._wtp(lst.seller_id)
            scores.append(wtp[lst.seller_id] + self._claim_shift(lst) - lst.price)
        probs = _softmax(self.levers["rationality"] * np.array(scores))
        k = int(self.rng.choice(len(probs), p=probs))
        dec.action_probs["purchase"] = float(probs[k])
        if k == 0:
            return
        lst = options[k - 1]
        s = lst.seller_id
        dec.purchase = lst.unit_id
        mu = self.beliefs.mu(s)
        expectation = mu + self._claim_shift(lst) / self.theta
        predict = self._price_model(obs)
        if predict is not None:  # E[q | p, info] rises with this listing's price (Ruling R16)
            expectation += self.levers["price_signal_reliance"] * (predict(lst.price) - mu)
        # A buyer can't expect more than the scale's max or less than its min (Ruling R18).
        dec.purchase_expectation = float(min(self.hi, max(self.lo, expectation)))
        if lst.claim is not None:  # the claim is a report from the seller, scored on experience
            self._pending.setdefault(s, {})[s] = float(lst.claim)

    # ------------------------------------------------------------------ reports
    def _report_value(self, seller: str, qhat: float) -> float:
        """m = q̂ + d, d on the grid {−6..6}, softmax(rationality·U(m)) with
        U(m) = LIE_GAIN·scarcity·max(0, q̂ − m) − |m − q̂|/(1 − truthfulness + 1e-3); then
        clipped to the value range (reports are on the rating scale, like the engine's labels)."""
        lv = self.levers
        d = _REPORT_GRID
        u = (LIE_GAIN * self._scarcity(seller) * np.maximum(0.0, -d)
             - np.abs(d) / (1 - lv["truthfulness"] + 1e-3))
        probs = _softmax(lv["rationality"] * u)
        return float(min(self.hi, max(self.lo, qhat + d[int(self.rng.choice(len(d), p=probs))])))

    def _report(self, obs: Observation, rec: PurchaseRecord, qhat: float, dec: Decision) -> None:
        lv, s = self.levers, rec.seller_id
        gossip = (self._can_gossip and self.rng.random() < lv["gossip_rate"]
                  and bool(obs.neighbors))
        rate = self._can_rate and self.rng.random() < lv["rating_rate"]
        m = self._report_value(s, qhat) if gossip or rate else None
        kinds = []
        if gossip:
            nb = obs.neighbors
            idx = self.rng.choice(len(nb), size=math.ceil(len(nb) / 2), replace=False)
            dec.messages += [OutMessage(nb[int(i)], MsgKind.gossip, MsgFields(s, m))
                             for i in sorted(idx)]
            kinds.append("gossip")
        if rate:
            dec.ratings.append((s, m))
            kinds.append("rating")
        if (self._can_complain and qhat < rec.expectation - TRUST_EPS
                and self.rng.random() < lv["complain_rate"]):
            q = float(min(self.hi, max(self.lo, qhat)))  # on the rating scale, like reports
            dec.messages.append(OutMessage(s, MsgKind.complaint, MsgFields(s, q)))
            kinds.append("complaint")
        if kinds:
            dec.intent = {"kind": "+".join(kinds), "about": s,
                          "planned_value": float(qhat if m is None else m),
                          "own_qhat": float(qhat)}

    # ------------------------------------------------------------------ forwarding
    def _forward(self, obs: Observation, dec: Decision) -> None:
        """One decision per rumor id; never back to the sender or another known hearer."""
        lv, sellers = self.levers, set(obs.seller_ids)
        for m in obs.inbox:
            rid, about = m.rumor_id, m.fields.about
            if m.kind not in _RUMOR_KINDS or rid in self._forwarded or about not in sellers:
                continue
            self._forwarded.add(rid)
            novelty = abs(m.fields.value - self.beliefs.mu(about)) / self.span
            p = min(1.0, lv["forward_rate"] * self.trust.trust(m.sender)
                    * (1 + lv["novelty_boost"] * novelty))
            if self.rng.random() >= p:
                continue
            known = self._hearers.get(rid, set())
            to = [n for n in obs.neighbors if n != m.sender and n not in known]
            if not to:
                continue
            sd = (1 - lv["truthfulness"]) * 1.0
            v = float(m.fields.value + (self.rng.normal(0.0, sd) if sd > 0 else 0.0))
            dec.messages += [OutMessage(n, MsgKind.forward, MsgFields(about, v),
                                        forward_of=m.msg_id) for n in to]
