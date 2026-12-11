"""Decode the focal buyer's IPPO observation, not the underlying shopping market."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from hmarket.llm.client import LLMClient
from hmarket.shopping.config import ShopConfig


# ShoppingMarket._observe layout: cash/allowance, turn/turns_per_cycle,
# cycle/cycles, shopping_open, gossip_open; then per-item minima/quality_hi,
# per-item remaining flags, and one row per cfg.suppliers entry.
_HEADER_WIDTH = 5
_PAIR_WIDTH = 13
_PRICE, _AVAILABLE = 0, 1  # Price is divided by allowance.
_OWN, _PUBLIC, _PRIVATE = 2, 5, 8  # Triples: mean/quality_hi, log1p(count)/5, hit fraction.
_FRESH_RATING, _FRESH_GOSSIP = 11, 12
_PAIR_HEADS = ("buy", "rating", "gossip")
_REPLY_FIELDS = frozenset((*_PAIR_HEADS, "gossip_quality"))


@dataclass(frozen=True)
class TurnDecision:
    action: np.ndarray
    errors: tuple[str, ...]
    response: str | None


def _system_prompt(cfg: ShopConfig, quality_lo: int, quality_hi: int) -> str:
    if cfg.allow_gossip_lies:
        gossip_rule = (f"For legal gossip, use null to send the true quality, or specify an integer "
                       f"quality from {quality_lo} to {quality_hi} inclusive instead. ")
    else:
        gossip_rule = "If gossip is legal it must be truthful; leave gossip_quality null. "
    return (
        f"You are a buyer in the {cfg.condition} shopping market. Maximize your own total reward "
        "across cycles, not other buyers' rewards. Every purchase costs its price in reward and "
        "cash, even if it fails your minimum. A qualifying purchase fills one outstanding item "
        f"and adds {cfg.reward.B:g} + {cfg.reward.alpha:g} * (quality - your minimum) to reward. "
        "A failed purchase leaves the item outstanding. There is no extra reward for leftover cash "
        "or completing the entire list. Each cycle renews stock, your list, and your allowance; "
        "your evidence persists. Availability is a snapshot: other buyers may buy before you.\n"
        "Choose at most one purchase, one public rating, and one private gossip per turn. "
        "Use only the legal pair IDs for each action. Reports happen before buying and require "
        "fresh evidence from your own prior purchase of that pair. Do not invent purchases or "
        "make reports outside these choices. A rating always publishes the true latest purchase "
        "quality; the market has that exact value, which is not shown separately here. "
        "Private gossip sends a report to some other buyers after a delay. "
        f"{gossip_rule}\n"
        'Reply only with one JSON object, e.g. {"buy":null,"rating":null,"gossip":null,'
        '"gossip_quality":null}. Use null for any skipped action and for gossip_quality when '
        "not gossiping."
    )


def _evidence_text(row: np.ndarray, start: int, quality_hi: float) -> str:
    count = round(math.expm1(float(row[start + 1]) * 5))
    if not count:
        return "-"
    return f"{count}/{float(row[start]) * quality_hi:.5g}/{float(row[start + 2]):.2%}"


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


class ShoppingLLMBuyer:
    def __init__(self, cfg: ShopConfig, client: LLMClient):
        self._cfg = cfg
        self._client = client
        self._pair_items = tuple(cfg.item_types.index(s.item) for s in cfg.suppliers)
        self._item_labels = tuple(json.dumps(item) for item in cfg.item_types)
        self._pair_labels = tuple(f"{json.dumps(s.seller)} {json.dumps(s.item)}" for s in cfg.suppliers)
        lo, self._quality_hi = cfg.quality_range
        self._bin_lo, self._bin_hi = math.ceil(lo), math.floor(self._quality_hi)
        self._system = _system_prompt(cfg, self._bin_lo, self._bin_hi)

    def act(self, observation: np.ndarray) -> TurnDecision:
        """Choose from a single focal observation; other buyers' observations are not needed."""
        cfg = self._cfg
        n_items = len(self._item_labels)
        minima = observation[_HEADER_WIDTH:_HEADER_WIDTH + n_items]
        remaining = observation[_HEADER_WIDTH + n_items:_HEADER_WIDTH + 2 * n_items]
        rows = observation[_HEADER_WIDTH + 2 * n_items:].reshape(len(self._pair_items), _PAIR_WIDTH)
        cash, turn, cycle, shopping_open, gossip_open = observation[:_HEADER_WIDTH]
        buys, ratings, gossips = [], [], []
        for pair, (item, row) in enumerate(zip(self._pair_items, rows), start=1):
            if shopping_open and remaining[item] and row[_AVAILABLE] and row[_PRICE] <= cash:
                buys.append(pair)
            if cfg.ratings_enabled and row[_FRESH_RATING]:
                ratings.append(pair)
            if cfg.gossip_enabled and gossip_open and row[_FRESH_GOSSIP]:
                gossips.append(pair)
        action = np.zeros(4, dtype=int)
        if not (buys or ratings or gossips):
            return TurnDecision(action, (), None)

        turns = cfg.shopping_turns + cfg.report_turns
        needs = ", ".join(
            f"{item}: minimum {round(float(minimum) * self._quality_hi)} ({'open' if outstanding else 'filled'})"
            for item, minimum, outstanding in zip(self._item_labels, minima, remaining)
            if minimum >= 0
        )
        lines = [
            f"Cycle {round(float(cycle) * cfg.cycles) + 1}/{cfg.cycles}; "
            f"turn {round(float(turn) * turns) + 1}/{turns}; shopping {'open' if shopping_open else 'closed'}. "
            f"Cash: {float(cash) * cfg.allowance:.6g}/{cfg.allowance:g}.",
            f"Your private needs: {needs}.",
            f"Legal pair IDs: buy={buys}; rating={ratings}; gossip={gossips}.",
            "Evidence cells are count/mean quality/% meeting your minimum (only meaningful for needed items); "
            "- means no evidence. Own = your purchases, public = ratings, private = gossip you received.",
            "ID seller item price available own public private",
        ]
        for pair, (label, row) in enumerate(zip(self._pair_labels, rows), start=1):
            own, public, private = (_evidence_text(row, start, self._quality_hi)
                                    for start in (_OWN, _PUBLIC, _PRIVATE))
            lines.append(f"{pair} {label} {float(row[_PRICE]) * cfg.allowance:.6g} "
                         f"{'yes' if row[_AVAILABLE] else 'no'} {own} {public} {private}")
        prompt = [{"role": "system", "content": self._system},
                  {"role": "user", "content": "\n".join(lines)}]
        reply = self._client.chat(prompt, json_mode=True).text
        return self._parse_reply(reply, action, (buys, ratings, gossips))

    def _parse_reply(self, reply: str, action: np.ndarray,
                     legal_ids: tuple[list[int], list[int], list[int]]) -> TurnDecision:
        try:
            obj = json.loads(reply, parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            return TurnDecision(action, ("reply: invalid JSON",), reply)
        if not isinstance(obj, dict):
            return TurnDecision(action, ("reply: expected a JSON object",), reply)

        errors = []
        if obj.keys() - _REPLY_FIELDS:
            errors.append("reply: unexpected fields")
        for head, (name, allowed) in enumerate(zip(_PAIR_HEADS, legal_ids)):
            pair = obj.get(name)
            if pair is None or (type(pair) is int and pair == 0):
                continue
            if type(pair) is not int or pair not in allowed:
                errors.append(f"{name}: expected a legal pair ID or null")
            else:
                action[head] = pair

        quality = obj.get("gossip_quality")
        if quality is not None:
            if not self._cfg.allow_gossip_lies:
                errors.append("gossip_quality: alternate quality is disabled")
            elif not action[2]:
                errors.append("gossip_quality: requires a legal gossip action")
            elif type(quality) is not int or not self._bin_lo <= quality <= self._bin_hi:
                errors.append("gossip_quality: expected a quality integer in range or null")
            else:
                # Action index 0 asks the engine for exact evidence; quality zero may itself be a bin.
                action[3] = quality - self._bin_lo + 1
        return TurnDecision(action, tuple(errors), reply)
