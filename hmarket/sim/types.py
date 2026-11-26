from __future__ import annotations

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
