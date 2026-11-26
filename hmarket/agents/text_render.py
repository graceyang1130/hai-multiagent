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
