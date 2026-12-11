"""LLM agent wrapper (spec §7): the observation as a text prompt, the reply as a JSON decision.

What the LLM sees is only what the agent may know, as text: cash, listings, the rating board,
activity, inbox messages as `[msg_id] from <sender>: "<text>"` (never their structured content),
its own purchase history (buyers) or units, cost and sales (sellers), and the two clock flags. It
never sees ticks, labels, or (buyers) unit values.

`parse_reply` turns the first JSON object in the reply into a `Decision`. Entries that cannot be
valid for this agent (unknown unit ids, wrong-role fields, bad kinds, non-numbers) are dropped
with a note in `Decision.errors`, which the engine logs. Everything else (recipients, budget,
the purchase limit, verified ratings) is left to the engine's own validation. A message with
`text` but no `about` or `value` gets its fields from one extraction prompt (`extract_fields`).
The plan becomes the `intent` event. The agent keeps a short private memory of its earlier
plans and inbox lines (Ruling R20). Client errors become `llm_error` notes until too many come in
a row (Ruling R22).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from collections import deque

import numpy as np

from hmarket.agents.base import BaseAgent
from hmarket.agents.lever_buyer import LeverBuyer
from hmarket.llm.client import LLMClient
from hmarket.sim.config import ChannelConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Message, MsgFields, MsgKind, Observation, OutMessage

REPLY_SCHEMA: dict[str, str] = {
    "plan": "string: your private reasoning and plan; nobody else sees it",
    "purchase": "integer unit_id to buy now, or null to buy nothing (buyers only)",
    "purchase_expectation": "number: the quality you expect from that unit, or null "
                            "(buyers only)",
    "prices": "object {unit_id: price} for your own units; pricing a unit lists it "
              "(sellers only)",
    "claims": "object {unit_id: claimed quality} for your own listed units (sellers only)",
    "ratings": 'list of {"seller": seller id, "value": rating}',
    "messages": 'list of {"to": recipient id, "kind": message kind, "about": seller id, '
                '"value": the quality you report, "text": what you say}',
}

BUYER_KINDS = (MsgKind.gossip, MsgKind.forward, MsgKind.complaint)
SELLER_KINDS = (MsgKind.ad, MsgKind.claim, MsgKind.rival_claim, MsgKind.seller_chat)
EXTRACT_MARKER = "You extract the content of market chat messages."
DEFAULT_END_WARNING_MINUTES = 10
_ID_RE = re.compile(r"-?[0-9]{1,18}")  # unit ids given as strings
MEMORY_PLANS = 5  # earlier plans kept in the prompt (Ruling R20)
MEMORY_HEARD = 20  # earlier inbox lines kept in the prompt
PLAN_CHARS = 300  # each kept plan is cut to this length
# Advisor confidence from the shadow buyer's precision tau (prior 0.04; one purchase adds
# 1/SIGMA_E^2 = 0.11): below ~1 experience is "low", from ~4 experiences up is "high".
ADVISOR_TAU_LOW = 0.15
ADVISOR_TAU_HIGH = 0.5
MAX_CONSECUTIVE_ERRORS = 20  # client failures in a row before act re-raises (Ruling R22)


# ---------------------------------------------------------------- prompt
def _f(x: float) -> str:
    return f"{x:.2f}"


def _disabled(ch: ChannelConfig, switches: dict[str, str]) -> str:
    off = [name for name, sw in switches.items() if not getattr(ch, sw)]
    return f"- These message kinds are disabled: {', '.join(off)}.\n" if off else ""


def _schema_text() -> str:
    lines = "\n".join(f'  "{k}": {v}' for k, v in REPLY_SCHEMA.items())
    return ("Reply with one JSON object and nothing else, with these keys (leave out or set "
            "empty what you don't use):\n{\n" + lines + "\n}\n"
            'For a forward, add "forward_of": the id of the message you pass on.')


def _money_text(a: float, endowment: float) -> str:
    """What money left at the close is worth, from the reward V(m) = (1 − e^(−a·m))/a: an extra
    unit of money adds V'(m) = e^(−a·m), shown at no money, half the endowment and the endowment."""
    if a == 0:
        return ("The money you have left when the market closes also counts: each unit of money "
                "left is worth 1 to you, so paying a price costs you exactly that price.")
    pts = [0.0, endowment / 2, endowment]
    vals = [f"{math.exp(-a * m):.2f} when you have {m:g}" for m in pts]
    return ("The money you have left when the market closes also counts, but each extra unit "
            "of money is worth less the more money you have: one more unit of money is worth "
            f"{', '.join(vals[:-1])} and {vals[-1]}, and no amount of money is worth more than "
            f"{1 / a:g} to you in total. So the more cash you hold, the less a price costs you.")


def _buyer_rules(ch: ChannelConfig, lo: float, hi: float, a: float = 0.01,
                 endowment: float = 100.0, one_purchase_per_minute: bool = True) -> str:
    if not ch.ratings_enabled:
        ratings = "- Ratings are disabled.\n"
    else:
        ratings = (f"- Ratings: you can post a public rating ({lo:g} to {hi:g}) of a seller on "
                   "the rating board. Everyone sees the board.")
        ratings += (" You can only rate sellers you have bought from: rate the purchases listed "
                    "in your purchase history.\n" if ch.ratings_verified else "\n")
    purchase_period = "minute" if one_purchase_per_minute else "turn"
    return (
        f"- Each unit has a hidden quality from {lo:g} to {hi:g}. You learn a unit's quality "
        "only after you buy it. A listing may show the seller's claimed quality; claims can be "
        "false.\n"
        "- Buying: choose one listed unit by its unit_id. You can buy at most one unit per "
        f"{purchase_period}, and you cannot spend more cash than you have. You may also buy nothing.\n"
        "- Your payoff: every unit you buy is worth its quality to you. " + _money_text(
            a, endowment) + " Buying nothing is worth 0, so paying more than a unit is worth "
        "to you lowers your payoff.\n"
        + ratings +
        "- Messages (each needs to, kind, about, value and text):\n"
        "  - gossip: tell one of your neighbors (buyers you know) about a seller;\n"
        "  - forward: pass a message you received (inbox or recently heard) on to a neighbor. "
        "Set forward_of to its id (shown "
        "in [brackets]) and keep it about the same seller. To pass it on unchanged, give only "
        "to, kind and forward_of;\n"
        "  - complaint: tell a seller you have bought from (see your purchase history) what "
        "you got.\n"
        + _disabled(ch, {"gossip": "gossip_enabled", "forward": "gossip_enabled",
                         "complaint": "complaints_enabled"})
    )


def _seller_rules(ch: ChannelConfig, lo: float, hi: float, seller_repricing_enabled: bool) -> str:
    kinds = (
        "  - ad: to a buyer in your reach; about yourself it advertises your quality, about "
        "another seller it is a claim about that rival;\n"
        "  - claim: to a buyer in your reach, about yourself;\n"
        "  - rival_claim: to a buyer in your reach, about another seller;\n"
    )
    if ch.seller_to_seller:
        kinds += "  - seller_chat: to another seller.\n"
    ratings = ""
    if ch.ratings_enabled and not ch.ratings_verified:
        ratings = (f"- Ratings: you can post a public rating ({lo:g} to {hi:g}) of any seller "
                   "on the rating board.\n")
    reprice = "" if seller_repricing_enabled else "- Once listed, a unit's price is fixed.\n"
    return (
        f"- You hold units for sale. You see each unit's true quality ({lo:g} to {hi:g}); "
        "buyers learn it only after they buy. New units arrive each minute.\n"
        f"- Pricing: set a price (above 0, at most {1.5 * hi:g}) for any of your units by its "
        "unit_id. Pricing an unlisted unit lists it.\n" + reprice +
        "- Claims: you can post a claimed quality on any of your listed units. Buyers see it. "
        "A claim does not have to be true.\n"
        "- Your payoff: each unit you sell earns its price minus its cost. Unsold units earn "
        "nothing.\n"
        + ratings +
        "- Messages (each needs to, kind, about, value and text):\n" + kinds
        + _disabled(ch, {"ad about yourself and claim": "seller_claims_enabled",
                         "ad about rivals and rival_claim": "rival_claims_enabled"})
    )


def build_prompt(obs: Observation, role: str, persona: str, *,
                 channels: ChannelConfig | None = None,
                 end_warning_minutes: int | None = None,
                 value_range: tuple[float, float] = (0.0, 20.0),
                 notes: list[str] | None = None,
                 heard: list[tuple[str, str, str]] | None = None,
                 theta: float = 1.0, money_risk_aversion: float = 0.01,
                 endowment: float = 100.0,
                 advisor_lines: list[str] | None = None, one_purchase_per_minute: bool = True,
                 seller_repricing_enabled: bool = True) -> list[dict]:
    """System prompt (role rules, payoff, "you cannot see the clock", reply schema) and user
    prompt (the observation as text). `channels` None means every channel is on. `notes` (the
    agent's earlier plans) and `heard` (earlier inbox lines as (msg_id, sender, text)) are its
    private memory, oldest first (Ruling R20). `theta` is the buyer's taste: its purchase
    history shows quality q = utility/θ, the scale of claims, ratings and labels (Ruling R7).
    `money_risk_aversion` and `endowment` (cfg.economy) set the buyer's stated value of money.
    `advisor_lines` (one per seller) add a "Reputation advisor" block after the observation."""
    ch = channels if channels is not None else ChannelConfig()
    lo, hi = value_range
    rules = (_buyer_rules(ch, lo, hi, money_risk_aversion, endowment, one_purchase_per_minute)
             if role == "buyer" else _seller_rules(ch, lo, hi, seller_repricing_enabled))
    intro = f"You are {obs.agent_id}, a {role} in a small online market."
    closing = (" and when the market is about to close" if end_warning_minutes is not None
               else "")
    system = (
        " ".join(filter(None, [intro, persona.strip()])) + "\n"
        + "How the market works:\n" + rules
        + f"- You cannot see the clock. You are told only when a new minute has started"
          f"{closing}.\n"
        + _schema_text()
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": _observation_text(obs, role, end_warning_minutes, theta)
             + _advisor_text(advisor_lines) + _memory_text(notes or [], heard or [])
             + _CLOSING}]


_CLOSING = "\n\nWhat do you do now? Reply with the JSON object."


def _advisor_text(lines: list[str] | None) -> str:
    if not lines:
        return ""
    return ("\n\nReputation advisor (estimates from ratings, messages and your purchases):\n"
            + "\n".join(lines))


def advisor_lines(shadow: LeverBuyer, seller_ids) -> list[str]:
    """One line per seller: the shadow buyer's expected value and a confidence label."""
    out = []
    for s in seller_ids:
        tau = shadow.beliefs.tau(s)
        conf = ("low" if tau < ADVISOR_TAU_LOW else "high" if tau >= ADVISOR_TAU_HIGH
                else "medium")
        out.append(f"- {s}: expected value {shadow.beliefs.mu(s):.1f} (confidence {conf})")
    return out


def _inbox_line(msg_id: str, sender: str, text: str) -> str:
    return f'  [{msg_id}] from {sender}: "{text}"'


def _memory_text(notes: list[str], heard: list[tuple[str, str, str]]) -> str:
    out: list[str] = []
    if notes:
        out.append("\nYour notes (your earlier plans, oldest first):")
        out.extend(f"  - {n}" for n in notes)
    if heard:
        out.append("\nRecently heard (earlier messages, oldest first):")
        out.extend(_inbox_line(*h) for h in heard)
    return "\n" + "\n".join(out) if out else ""


def _observation_text(obs: Observation, role: str, end_warning_minutes: int | None,
                      theta: float) -> str:
    out: list[str] = []
    if obs.new_minute:
        out.append("A new minute has started.")
    if obs.end_warning:
        n = end_warning_minutes or DEFAULT_END_WARNING_MINUTES
        out.append(f"The market closes in {n} minutes.")
    out.append(f"Your cash: {_f(obs.cash)}")
    if role == "buyer" and obs.bought_this_minute:
        out.append("You have already bought a unit this minute.")

    out.append("\nListings:")
    for lst in obs.listings:
        claim = _f(lst.claim) if lst.claim is not None else "none"
        out.append(f"  unit {lst.unit_id} | seller {lst.seller_id} | price {_f(lst.price)} | "
                   f"claimed quality {claim}")
    if not obs.listings:
        out.append("  (nothing listed)")

    out.append("\nRating board:")
    for s, e in obs.board.items():
        if e.count == 0:
            out.append(f"  {s}: no ratings yet")
        else:
            last = ", ".join(f"{v:.1f}" for v in e.last)
            out.append(f"  {s}: average {_f(e.mean)} from {e.count} ratings (latest: {last})")
    out.append("\nActivity in the last minute:")
    for s, a in obs.activity.items():
        out.append(f"  {s}: {a.sales_last_minute} sales" + (", sold out" if a.sold_out else ""))
    if obs.true_means is not None:
        out.append("\nTrue average quality of each seller:")
        out.extend(f"  {s}: {_f(m)}" for s, m in obs.true_means.items())

    out.append("\nInbox:")
    out.extend(_inbox_line(m.msg_id, m.sender, m.text) for m in obs.inbox)
    if not obs.inbox:
        out.append("  (no new messages)")

    if role == "buyer":
        out.append("\nYour purchase history:")
        out.extend(f"  - from {r.seller_id}, unit {r.unit_id}: paid {_f(r.price)}, "
                   f"quality you got {_f(r.utility / theta)}" for r in obs.purchases)
        if not obs.purchases:
            out.append("  (none yet)")
        out.append(f"\nYour neighbors: {', '.join(obs.neighbors) or 'none'}")
    else:
        listed = {lst.unit_id: lst for lst in obs.listings}
        out.append(f"\nYour units (cost {_f(obs.own_cost or 0.0)} each):")
        for u in obs.own_units:
            lst = listed.get(u.unit_id)
            where = (f"listed at {_f(lst.price)}" if lst is not None
                     else "not listed (set a price to list it)")
            out.append(f"  - your unit {u.unit_id}: quality {_f(u.value)}, {where}")
        if not obs.own_units:
            out.append("  (none)")
        out.append("\nYour sales so far:")
        out.extend(f"  - sold unit {uid} at {_f(p)}" for uid, p in obs.own_sales)
        if not obs.own_sales:
            out.append("  (none yet)")
        out.append(f"\nBuyers in your reach: {', '.join(obs.reach) or 'none'}")
        others = [s for s in obs.seller_ids if s != obs.agent_id]
        out.append(f"Other sellers: {', '.join(others) or 'none'}")
    return "\n".join(out)


# ---------------------------------------------------------------- parsing
def _first_json_object(text: str) -> dict | None:
    dec, i = json.JSONDecoder(), text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
        except ValueError:  # JSONDecodeError, or int literals over Python's digit limit
            obj = None
        if isinstance(obj, dict):
            return obj
        i = text.find("{", i + 1)
    return None


def _num(x) -> float | None:
    """A finite float from a JSON number (or numeric string), else None."""
    if isinstance(x, bool):
        return None
    if not isinstance(x, (int, float, str)):
        return None
    try:
        x = float(x)
    except (ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _r(x) -> str:
    """A short repr for error notes (replies can be arbitrarily long)."""
    try:
        r = repr(x)
    except ValueError:  # ints over Python's digit limit
        return f"<{type(x).__name__} too long to show>"
    return r if len(r) <= 80 else r[:77] + "..."


def _uid(x) -> int | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, str):
        return int(x) if _ID_RE.fullmatch(x.strip()) else None
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return int(x)
    return x if isinstance(x, int) else None


def extract_fields(client: LLMClient, text: str, sellers: list[str]) -> MsgFields | None:
    """One extraction prompt: which seller `text` is about and the quality it reports."""
    prompt = [
        {"role": "system", "content": (
            f"{EXTRACT_MARKER} Say which seller the message is about and what quality "
            "(0 to 20) it reports. Reply with JSON only: "
            '{"about": seller id, "value": number}.')},
        {"role": "user", "content": f"Sellers: {', '.join(sellers)}\nMessage: \"{text}\""},
    ]
    obj = _first_json_object(client.chat(prompt, json_mode=True).text or "")
    if obj is None or obj.get("about") not in sellers:
        return None
    value = _num(obj.get("value"))
    return MsgFields(obj["about"], value) if value is not None else None


def _unit_map(name: str, raw, own: set[int], errors: list[str]) -> dict[int, float]:
    if not isinstance(raw, dict):
        errors.append(f"{name}: expected an object {{unit_id: number}}, got {_r(raw)}")
        return {}
    out = {}
    for k, v in raw.items():
        uid, x = _uid(k), _num(v)
        if uid is None or uid not in own:
            errors.append(f"{name}[{_r(k)}]: not one of your units")
        elif x is None:
            errors.append(f"{name}[{_r(k)}]: not a number: {_r(v)}")
        else:
            out[uid] = x
    return out


def _message(m, i: int, obs: Observation, role: str, client: LLMClient | None,
             known: list[Message], errors: list[str]) -> OutMessage | None:
    where = f"messages[{i}]"
    if not isinstance(m, dict):
        errors.append(f"{where}: expected an object, got {_r(m)}")
        return None
    to, kind_s = m.get("to"), m.get("kind")
    try:
        kind = MsgKind(kind_s)
    except ValueError:
        errors.append(f"{where}: unknown kind {_r(kind_s)}")
        return None
    if kind not in (BUYER_KINDS if role == "buyer" else SELLER_KINDS):
        errors.append(f"{where}: a {role} cannot send {kind.value}")
        return None
    if not isinstance(to, str) or not to:
        errors.append(f"{where}: bad recipient {_r(to)}")
        return None
    forward_of = m.get("forward_of") if kind == MsgKind.forward else None
    about, value, text = m.get("about"), m.get("value"), m.get("text")
    if text is not None and not isinstance(text, str):
        errors.append(f"{where}: text must be a string, got {_r(text)}")
        return None
    text = text.strip() if text else None
    parent = next((p for p in known if p.msg_id == forward_of), None)
    if parent is not None and about is None and value is None and text is None:
        # Verbatim forward: pass the message on as received.
        return OutMessage(to, kind, dataclasses.replace(parent.fields), text=parent.text,
                          forward_of=forward_of)
    if parent is not None and about is None:
        about = parent.fields.about  # a forward is about what it forwards
    if about is None or value is None:
        if text is None:
            errors.append(f"{where}: needs about and value, or text")
            return None
        if client is None:
            errors.append(f"{where}: missing about or value, and no client to extract them")
            return None
        try:
            fields = extract_fields(client, text, list(obs.seller_ids))
        except Exception as e:  # the client failed after its retries (Ruling R22)
            errors.append(f"{where}: llm_error: {type(e).__name__}")
            return None
        if fields is None:
            errors.append(f"{where}: could not extract about and value from the text")
            return None
        if parent is not None:
            fields = dataclasses.replace(fields, about=parent.fields.about)
    else:
        v = _num(value)
        if about not in obs.seller_ids:
            errors.append(f"{where}: about {_r(about)} is not a seller")
            return None
        if v is None:
            errors.append(f"{where}: value is not a number: {_r(value)}")
            return None
        fields = MsgFields(about, v)
    return OutMessage(to, kind, fields, text=text, forward_of=forward_of)


def parse_reply(text: str, obs: Observation, role: str,
                client: LLMClient | None = None, *,
                heard: list[Message] | None = None) -> Decision:
    """The first JSON object in `text` as a Decision; see the module docstring. `client` is
    used only to extract message fields from text. `heard` are earlier received messages a
    forward may name in `forward_of`, besides the current inbox.

    Never raises on model output: any unexpected failure gives
    `Decision(errors=["parse_error: <type>"])`."""
    try:
        return _parse_reply(text, obs, role, client, list(heard or []) + list(obs.inbox))
    except Exception as e:
        return Decision(errors=[f"parse_error: {type(e).__name__}"])


def _parse_reply(text: str, obs: Observation, role: str, client: LLMClient | None,
                 known: list[Message]) -> Decision:
    obj = _first_json_object(text or "")
    if obj is None:
        return Decision(errors=[f"no JSON object in reply: {(text or '')[:200]!r}"])
    errors: list[str] = []
    dec = Decision(errors=errors, action_probs={"purchase": None} if role == "buyer" else {})

    plan = obj.get("plan") or ""
    if not isinstance(plan, str):
        errors.append(f"plan: expected a string, got {_r(plan)}")
        plan = ""
    dec.intent = {"plan": plan}

    purchase, expectation = obj.get("purchase"), obj.get("purchase_expectation")
    if role != "buyer":
        for name, v in (("purchase", purchase), ("purchase_expectation", expectation)):
            if v is not None:
                errors.append(f"{name}: only buyers can buy")
    else:
        if purchase is not None:
            uid = _uid(purchase)
            if uid is None or uid not in {lst.unit_id for lst in obs.listings}:
                errors.append(f"purchase: {_r(purchase)} is not a listed unit_id")
            else:
                dec.purchase = uid
        if expectation is not None:
            e = _num(expectation)
            if e is None:
                errors.append(f"purchase_expectation: not a number: {_r(expectation)}")
            else:
                dec.purchase_expectation = e

    own = {u.unit_id for u in obs.own_units}
    for name in ("prices", "claims"):
        raw = obj.get(name)
        if raw in (None, {}):
            continue
        if role != "seller":
            errors.append(f"{name}: only sellers set {name}")
            continue
        setattr(dec, name, _unit_map(name, raw, own, errors))

    ratings = obj.get("ratings") or []
    if not isinstance(ratings, list):
        errors.append(f"ratings: expected a list, got {_r(ratings)}")
        ratings = []
    for i, r in enumerate(ratings):
        seller = r.get("seller") if isinstance(r, dict) else None
        v = _num(r.get("value")) if isinstance(r, dict) else None
        if seller not in obs.seller_ids:
            errors.append(f"ratings[{i}]: unknown seller in {_r(r)}")
        elif v is None:
            errors.append(f"ratings[{i}]: value is not a number in {_r(r)}")
        else:
            dec.ratings.append((seller, v))

    messages = obj.get("messages") or []
    if not isinstance(messages, list):
        errors.append(f"messages: expected a list, got {_r(messages)}")
        messages = []
    for i, m in enumerate(messages):
        out = _message(m, i, obs, role, client, known, errors)
        if out is not None:
            dec.messages.append(out)
    return dec


# ---------------------------------------------------------------- agent
class LLMAgent(BaseAgent):
    """An agent whose every decision is one LLM call (plus extraction calls when needed).

    Memory (Ruling R20): the last MEMORY_PLANS plans (each cut to PLAN_CHARS) and the last
    MEMORY_HEARD inbox lines from earlier acts go into the prompt as msg id, sender and text, never
    fields; a forward may name any of them (Ruling R23). Client errors (Ruling R22): a failed call gives
    `Decision(errors=["llm_error: <type>"])`; the MAX_CONSECUTIVE_ERRORS-th failure in a row
    re-raises."""

    def __init__(self, spec: AgentSpec, rng: np.random.Generator, client: LLMClient,
                 persona: str = "", value_range: tuple[float, float] = (0, 20), *,
                 channels: ChannelConfig | None = None,
                 end_warning_minutes: int | None = None,
                 money_risk_aversion: float = 0.01, endowment: float = 100.0,
                 advisor: bool = False, n_sellers: int = 1, one_purchase_per_minute: bool = True,
                 seller_repricing_enabled: bool = True):
        super().__init__(spec, rng)
        self.client = client
        self.money_risk_aversion, self.endowment = float(money_risk_aversion), float(endowment)
        self.persona = persona
        self.value_range = (float(value_range[0]), float(value_range[1]))
        self.channels = channels
        self.end_warning_minutes = end_warning_minutes
        self.one_purchase_per_minute = one_purchase_per_minute
        self.seller_repricing_enabled = seller_repricing_enabled
        self._plans: deque[str] = deque(maxlen=MEMORY_PLANS)
        # Received messages, newest MEMORY_HEARD: their lines are shown, and forward_of may
        # name them. Their structured content is never shown.
        self._heard: deque[Message] = deque(maxlen=MEMORY_HEARD)
        self.theta = spec.utility.theta if spec.utility is not None else 1.0
        self._failures = 0
        # The advisor's shadow Bayesian buyer; its decisions are discarded. Its rng is drawn
        # only when the advisor is on, so other agents' streams are unchanged.
        self._shadow: LeverBuyer | None = None
        if advisor and spec.role == "buyer":
            self._shadow = LeverBuyer(spec, np.random.default_rng(rng.integers(2**63)),
                                      self.value_range, n_sellers, channels=channels)

    def act(self, obs: Observation) -> Decision:
        lines = None
        if self._shadow is not None:
            self._shadow.act(obs)  # updates its beliefs; the decision is discarded
            lines = advisor_lines(self._shadow, obs.seller_ids)
        prompt = build_prompt(obs, self.role, self.persona, channels=self.channels,
                              end_warning_minutes=self.end_warning_minutes,
                              value_range=self.value_range,
                              notes=list(self._plans), theta=self.theta,
                              money_risk_aversion=self.money_risk_aversion,
                              endowment=self.endowment, advisor_lines=lines,
                              one_purchase_per_minute=self.one_purchase_per_minute,
                              seller_repricing_enabled=self.seller_repricing_enabled,
                              heard=[(m.msg_id, m.sender, m.text) for m in self._heard])
        known = list(self._heard)
        self._heard.extend(obs.inbox)
        try:
            reply = self.client.chat(prompt, json_mode=True)
        except Exception as e:
            self._failures += 1
            if self._failures >= MAX_CONSECUTIVE_ERRORS:
                raise
            return Decision(errors=[f"llm_error: {type(e).__name__}"])
        self._failures = 0
        dec = parse_reply(reply.text, obs, self.role, client=self.client, heard=known)
        plan = (dec.intent or {}).get("plan", "")
        if plan:
            self._plans.append(plan if len(plan) <= PLAN_CHARS
                               else plan[:PLAN_CHARS - 3] + "...")
        return dec
