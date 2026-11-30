from __future__ import annotations

SCHEMA_VERSION = "1.0"

REQUIRED: dict[str, set[str]] = {
    "run_start": {"schema_version", "config", "config_hash", "agents"},
    "run_end": {"totals", "n_purchases"},
    "agent_final": {"agent", "summary"},
    "wake": {"agent"},
    "observe": {"agent", "obs"},
    "list": {"seller", "unit_id", "price", "claim"},
    "reprice": {"seller", "unit_id", "price", "claim"},
    "restock": {"seller", "units"},
    "message_send": {
        "msg_id", "sender", "recipient", "kind", "fields", "text", "rumor_id",
        "origin", "hop", "parent_msg", "deliver_tick", "labels",
    },
    "message_deliver": {"msg_id", "recipient"},
    "purchase": {
        "buyer", "seller", "unit_id", "price", "value", "utility",
        "expectation", "cost", "action_probs",
    },
    "rate": {"buyer", "seller", "rating"},
    "offer": {"buyer", "unit_id", "price", "accepted"},
    "lever_change": {"agent", "lever", "old", "new"},
    "intent": {"agent", "intent"},
    "end_warning": set(),
    "reward": {"agent", "reward"},
    "invalid_decision": {"agent", "action", "reason", "errors"},
}


def make_event(type: str, tick: int, **fields) -> dict:
    if type not in REQUIRED:
        raise ValueError(f"unknown event type: {type!r}")
    missing = REQUIRED[type] - fields.keys()
    if missing:
        raise ValueError(f"event {type!r} missing keys: {sorted(missing)}")
    return {"type": type, "tick": tick, **fields}
