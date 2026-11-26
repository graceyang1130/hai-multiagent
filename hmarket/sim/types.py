from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class MsgKind(str, Enum):
    gossip = "gossip"
    forward = "forward"
    complaint = "complaint"
    claim = "claim"
    ad = "ad"
    rival_claim = "rival_claim"
    seller_chat = "seller_chat"
    offer = "offer"
    offer_reply = "offer_reply"


@dataclass
class MsgFields:
    about: str
    value: float
    sentiment: float = 0.0
    recommend: bool | None = None
    # The unit a claim, offer or offer reply is about (None for other messages).
    unit_id: int | None = None


@dataclass
class OutMessage:
    recipient: str
    kind: MsgKind
    fields: MsgFields
    text: str | None = None
    forward_of: str | None = None


@dataclass
class Message:
    msg_id: str
    kind: MsgKind
    sender: str
    recipient: str
    fields: MsgFields
    text: str
    rumor_id: str
    origin: str
    hop: int
    parent_msg: str | None
    tick_sent: int
    deliver_tick: int


@dataclass
class Unit:
    unit_id: int
    seller_id: str
    value: float
    cost: float


@dataclass
class Listing:
    unit_id: int
    seller_id: str
    price: float
    claim: float | None


@dataclass
class BoardEntry:
    mean: float | None
    count: int
    last: list[float]


@dataclass
class Activity:
    sales_last_minute: int
    sold_out: bool


@dataclass
class PurchaseRecord:
    order: int
    seller_id: str
    unit_id: int
    price: float
    utility: float
    expectation: float


@dataclass
class Observation:
    agent_id: str
    role: str
    cash: float
    new_minute: bool
    end_warning: bool
    listings: list[Listing]
    inbox: list[Message]
    board: dict[str, BoardEntry]
    activity: dict[str, Activity]
    purchases: list[PurchaseRecord]
    bought_this_minute: bool
    # Sellers only.
    own_units: list[Unit] = field(default_factory=list)
    own_cost: float | None = None
    own_sales: list[tuple[int, float]] = field(default_factory=list)
    neighbors: list[str] = field(default_factory=list)
    reach: list[str] = field(default_factory=list)
    seller_ids: list[str] = field(default_factory=list)
    # Only when channels.full_information is on.
    true_means: dict[str, float] | None = None


@dataclass
class Decision:
    purchase: int | None = None
    purchase_expectation: float | None = None
    prices: dict[int, float] = field(default_factory=dict)
    claims: dict[int, float] = field(default_factory=dict)
    ratings: list[tuple[str, float]] = field(default_factory=list)
    messages: list[OutMessage] = field(default_factory=list)
    offers: list[tuple[int, float]] = field(default_factory=list)
    offer_replies: dict[str, bool] = field(default_factory=dict)
    action_probs: dict[str, float | None] = field(default_factory=dict)
    intent: dict | None = None
    errors: list[str] = field(default_factory=list)
