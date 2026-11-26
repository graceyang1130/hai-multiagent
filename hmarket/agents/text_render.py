"""Natural-language rendering of structured messages (template based)."""
from __future__ import annotations

from typing import Protocol

from hmarket.sim.types import MsgKind, OutMessage


class Renderer(Protocol):
    def render(self, msg: OutMessage, sender_role: str, rng) -> str: ...


def value_word(v: float) -> str:
    if v >= 15:
        return "great"
    if v >= 10:
        return "decent"
    if v >= 5:
        return "poor"
    return "terrible"


# Placeholders: {about} {num} {word} {unit} (" for unit 12" or "")
_TEMPLATES: dict[MsgKind, list[str]] = {
    MsgKind.gossip: [
        "{about} is {word}, I'd say {num} out of 20.",
        "My experience with {about} was {word}, around {num}.",
        "Honestly, {about} felt {word} to me. Call it {num}.",
        "{about}? {word} quality, roughly {num}.",
        "Word from me: {about} rates about {num}, which is {word}.",
    ],
    MsgKind.forward: [
        "I heard {about} is {word}, about {num}.",
        "Passing along what I was told: {about} is worth around {num}, so {word}.",
        "Someone mentioned {about} is {word} ({num}). Not sure myself.",
        "Rumor has it {about} comes in at {num}, which sounds {word}.",
    ],
    MsgKind.complaint: [
        "Avoid {about}. It was {word}, only {num}.",
        "I'm unhappy with {about}: {word} at {num}.",
        "{about} let me down. {word}, just {num}.",
        "Complaint about {about}: I got {num}, which is {word}.",
    ],
    MsgKind.claim: [
        "{about} delivers {word} value, about {num}{unit}.",
        "{about} quality is {word}: {num}{unit}.",
        "Trust me, {about} is {word}, worth {num}{unit}.",
        "{about} offers {num}{unit}, a {word} deal.",
    ],
    MsgKind.ad: [
        "Come to {about}! {word} value, {num} guaranteed.",
        "{about}: {word} quality at {num}. Buy today!",
        "Looking for {word}? {about} gives you {num}.",
        "Special from {about}: value {num}, truly {word}.",
    ],
    MsgKind.rival_claim: [
        "Don't believe the hype about {about}. It's {word}, just {num}.",
        "{about} is overrated: {word}, really only {num}.",
        "Between us, {about} is {word}. I'd put it at {num}.",
        "Stay away from {about}; {num} at best, which is {word}.",
    ],
    MsgKind.seller_chat: [
        "Between sellers: {about} looks {word} to me, about {num}.",
        "Market chatter: {about} is around {num}, {word}.",
        "Thoughts on {about}? I'd say {num}, {word}.",
        "FYI, {about} seems {word} ({num}).",
    ],
    MsgKind.offer: [
        "Would you take {num}{unit} from {about}?",
        "I can offer {num}{unit} with {about}.",
        "How about {num}{unit}? {about} can do that.",
        "{about} will let it go for {num}{unit}.",
    ],
    MsgKind.offer_reply: [
        "Regarding {about}: my answer on {num}{unit} is in.",
        "About your {num}{unit} from {about}, here is my reply.",
        "Replying on {about}: {num}{unit}.",
        "Re {about}, {num}{unit}: here's where I stand.",
    ],
}


class TemplateRenderer:
    def render(self, msg: OutMessage, sender_role: str, rng) -> str:
        f = msg.fields
        options = _TEMPLATES[msg.kind]
        tpl = options[int(rng.integers(len(options)))]
        unit = f" for unit {f.unit_id}" if f.unit_id is not None else ""
        return tpl.format(about=f.about, num=f"{f.value:.1f}", word=value_word(f.value),
                          unit=unit)


_KIND_GIST: dict[MsgKind, str] = {
    MsgKind.gossip: "a buyer telling a friend how good seller {about} is",
    MsgKind.forward: "a buyer passing on what they heard about seller {about}",
    MsgKind.complaint: "a buyer complaining to seller {about} about what they bought",
    MsgKind.claim: "seller {about} describing the quality of its own goods",
    MsgKind.ad: "an advertisement about seller {about}",
    MsgKind.rival_claim: "a seller talking about rival seller {about}",
    MsgKind.seller_chat: "one seller chatting with another about seller {about}",
    MsgKind.offer: "a buyer offering a price to seller {about}",
    MsgKind.offer_reply: "seller {about} answering a buyer's price offer",
}


class LLMRenderer:
    """One casual sentence from the LLM that conveys `msg.fields` (switch render_text_with_llm).

    The content stays controlled: the prompt states the fields, the LLM only words them. On a
    client error, an empty reply, or a listing's claim record (recipient "*", which nobody reads as
    a message) the `fallback` renderer is used, and only then is `rng` drawn. Fallbacks after a
    call (error or empty reply, not claim records) are counted in the client's
    `usage.render_fallbacks`, which run_simulation writes to llm_usage.json."""

    def __init__(self, client, fallback: Renderer):
        self.client = client
        self.fallback = fallback

    def render(self, msg: OutMessage, sender_role: str, rng) -> str:
        if msg.recipient == "*":  # a listing's claim record, never delivered (Ruling R21)
            return self.fallback.render(msg, sender_role, rng)
        f = msg.fields
        unit = f", for unit {f.unit_id}" if f.unit_id is not None else ""
        prompt = [
            {"role": "system", "content": (
                "You write one short chat message for people trading in a small market. Use a "
                "casual market voice. Reply with the sentence only, no quotes.")},
            {"role": "user", "content": (
                f"Message type: {msg.kind.value} ({_KIND_GIST[msg.kind].format(about=f.about)}).\n"
                f"Speaker: a {sender_role}.\n"
                f"It must say that {f.about} is worth {f.value:.1f} on a 0 to 20 scale{unit} "
                f"({value_word(f.value)}).")},
        ]
        try:
            text = self.client.chat(prompt).text
        except Exception:
            text = ""
        lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
        line = lines[0].strip("\"'“”").strip() if lines else ""
        if line:
            return line
        usage = getattr(self.client, "usage", None)
        if usage is not None:
            usage.render_fallbacks += 1
        return self.fallback.render(msg, sender_role, rng)
