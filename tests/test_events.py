import dataclasses
import math

import pytest

from hmarket.events.schema import REQUIRED, SCHEMA_VERSION, make_event
from hmarket.events.writer import EventWriter, read_events
from hmarket.sim.types import MsgFields, MsgKind, Observation, OutMessage


def test_make_event_requires_keys():
    with pytest.raises(ValueError):
        make_event("purchase", 3, buyer="b0")
    ev = make_event("end_warning", 5)
    assert ev == {"type": "end_warning", "tick": 5}
    assert SCHEMA_VERSION == "1.0"
    assert "labels" in REQUIRED["message_send"]


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        make_event("nope", 0)


def _events():
    return [
        {"type": "wake", "tick": 1, "agent": "b0"},
        {"type": "observe", "tick": 1, "agent": "b0", "z": 2, "a": (1, 2)},
    ]


def test_writer_byte_identical(tmp_path):
    for name in ("a.jsonl", "b.jsonl"):
        with EventWriter(tmp_path / name) as w:
            for e in _events():
                w.write(e)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    back = list(read_events(tmp_path / "a.jsonl"))
    assert back[1]["a"] == [1, 2]


def test_nan_serialized_as_null(tmp_path):
    p = tmp_path / "e.jsonl"
    with EventWriter(p) as w:
        w.write({"type": "wake", "tick": 0, "x": math.nan, "y": [math.inf, -math.inf]})
    assert list(read_events(p))[0]["x"] is None
    assert list(read_events(p))[0]["y"] == [None, None]


def test_enums_and_dataclasses_serialized(tmp_path):
    p = tmp_path / "e.jsonl"
    om = OutMessage("s0", MsgKind.gossip, MsgFields("s0", 5.0))
    obs = Observation("b0", "buyer", 100.0, True, False, [], [], {}, {}, [], False)
    with EventWriter(p) as w:
        w.write({"type": "observe", "tick": 0, "obs": dataclasses.asdict(obs),
                 "kind": MsgKind.ad, "m": dataclasses.asdict(om)})
    ev = next(read_events(p))
    assert ev["kind"] == "ad"
    assert ev["m"]["kind"] == "gossip"
    assert ev["obs"]["agent_id"] == "b0"


def test_mixed_dict_keys_normalized_to_str(tmp_path):
    p = tmp_path / "e.jsonl"
    with EventWriter(p) as w:
        w.write({"type": "wake", "tick": 0, "d": {3: "a", "x": "b", MsgKind.ad: 1, 10: "c"}})
    ev = next(read_events(p))
    assert ev["d"] == {"3": "a", "x": "b", "ad": 1, "10": "c"}
    assert list(ev["d"]) == sorted(ev["d"])


def _small_cfg(seed=3):
    from hmarket.sim.config import (BuyerPopulation, NetworkConfig, SellerPopulation,
                                    SimConfig)
    return SimConfig(buyers=BuyerPopulation(n=4),
                     sellers=SellerPopulation(n=2, presets=[None, None],
                                              value_dists=SellerPopulation().value_dists[:2]),
                     network=NetworkConfig(type="ring"), n_ticks=24, seed=seed)


def test_gzip_byte_identical(tmp_path):
    from hmarket.run import run_simulation
    a = run_simulation(_small_cfg(), tmp_path / "a", compress=True)
    b = run_simulation(_small_cfg(), tmp_path / "b", compress=True)
    assert (a / "events.jsonl.gz").read_bytes() == (b / "events.jsonl.gz").read_bytes()
    assert not (a / "events.jsonl").exists()


def test_gzip_roundtrip_matches_plain(tmp_path):
    from hmarket.metrics.load import load_run
    from hmarket.run import run_simulation
    plain = run_simulation(_small_cfg(), tmp_path / "p")
    gz = run_simulation(_small_cfg(), tmp_path / "g", compress=True)
    assert load_run(plain).events.equals(load_run(gz).events)
    assert list(read_events(plain / "events.jsonl")) == list(read_events(gz / "events.jsonl.gz"))


def test_events_path_errors(tmp_path):
    from hmarket.events.writer import events_path
    with pytest.raises(FileNotFoundError):
        events_path(tmp_path)
    (tmp_path / "events.jsonl").write_text("")
    assert events_path(tmp_path) == tmp_path / "events.jsonl"
    (tmp_path / "events.jsonl.gz").write_bytes(b"")
    with pytest.raises(ValueError):
        events_path(tmp_path)
