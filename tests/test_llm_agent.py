"""Task 15: the LLM agent wrapper (prompt rendering, JSON reply parsing, field extraction) and
LLM text rendering. Only FakeLLMClient is used; no model is ever called."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from hmarket.agents.factory import make_agent
from hmarket.agents.text_render import LLMRenderer, TemplateRenderer
from hmarket.events.writer import dumps
from hmarket.llm.client import FakeLLMClient
from hmarket.run import run_simulation
from hmarket.sim.config import (
    BuyerPopulation, ChannelConfig, LeverDist, NetworkConfig, SellerPopulation, SimConfig,
)
from hmarket.sim.engine import Engine
from hmarket.sim.population import AgentSpec
from hmarket.sim.utility import BuyerUtility
from hmarket.sim.types import (
    Activity, BoardEntry, Listing, Message, MsgFields, MsgKind, Observation, OutMessage,
    PurchaseRecord, Unit,
)
from hmarket.wrappers.llm_agent import (
    EXTRACT_MARKER, LLMAgent, REPLY_SCHEMA, build_prompt, extract_fields, parse_reply,
)

ALWAYS = {"activity": LeverDist("fixed", value=1.0)}


def _msg(msg_id, sender, about, value, text, kind=MsgKind.gossip):
    return Message(msg_id=msg_id, kind=kind, sender=sender, recipient="b00",
                   fields=MsgFields(about, value, sentiment=-0.25), text=text,
                   rumor_id="r2", origin=sender, hop=0, parent_msg=None,
                   tick_sent=-1, deliver_tick=-1)


def buyer_obs(**kw) -> Observation:
    base = dict(
        agent_id="b00", role="buyer", cash=88.5, new_minute=False, end_warning=False,
        listings=[Listing(12, "s0", 9.25, 14.0), Listing(13, "s1", 7.5, None)],
        # fields value 3.7 differs from what the text says.
        inbox=[_msg("m7", "b01", "s1", 3.7, "s1 is great, trust me")],
        board={"s0": BoardEntry(12.5, 3, [11.0, 13.0, 13.5]), "s1": BoardEntry(None, 0, [])},
        activity={"s0": Activity(2, False), "s1": Activity(0, True)},
        # utility 18.6 = θ·q with θ = 1.2, q = 15.5
        purchases=[PurchaseRecord(0, "s0", 4, 8.0, 18.6, 10.0)],
        bought_this_minute=False, neighbors=["b01", "b02"], seller_ids=["s0", "s1"],
    )
    base.update(kw)
    return Observation(**base)


def seller_obs(**kw) -> Observation:
    base = dict(
        agent_id="s0", role="seller", cash=104.0, new_minute=True, end_warning=False,
        listings=[Listing(12, "s0", 9.25, 14.0), Listing(13, "s1", 7.5, None)],
        inbox=[], board={"s0": BoardEntry(12.5, 3, [11.0, 13.0, 13.5])},
        activity={"s0": Activity(2, False)}, purchases=[], bought_this_minute=False,
        own_units=[Unit(12, "s0", 16.25, 7.5), Unit(20, "s0", 11.75, 7.5)], own_cost=7.5,
        own_sales=[(4, 8.0)], reach=["b00", "b03"], seller_ids=["s0", "s1"],
    )
    base.update(kw)
    return Observation(**base)


def _text(messages) -> str:
    return "\n".join(m["content"] for m in messages)


def _user(messages) -> str:
    return next(m["content"] for m in messages if m["role"] == "user")


# ---------------------------------------------------------------- prompts
def test_prompt_contains_listings_and_inbox_text():
    msgs = build_prompt(buyer_obs(), "buyer", "a careful shopper", theta=1.2)
    assert [m["role"] for m in msgs] == ["system", "user"]
    sys_, user = msgs[0]["content"], msgs[1]["content"]
    assert "a careful shopper" in sys_
    assert "cannot see the clock" in sys_
    for key in REPLY_SCHEMA:
        assert key in sys_
    assert "88.50" in user  # cash
    for piece in ("12", "s0", "9.25", "14.00", "13", "s1", "7.50"):
        assert piece in user
    assert '[m7] from b01: "s1 is great, trust me"' in user
    assert "12.50" in user and "3 ratings" in user  # board
    assert "sold out" in user  # activity
    # Purchase history shows q = utility/θ, the scale of claims, the board and labels (R7).
    assert "15.50" in user and "18.60" not in user
    agent = LLMAgent(AgentSpec("b00", "buyer", "llm", {"activity": 1.0}, None,
                               utility=BuyerUtility(1.2)), np.random.default_rng(0),
                     fake := FakeLLMClient(["{}"]))
    agent.act(buyer_obs())
    assert "15.50" in _user(fake.calls[0][0]) and "18.60" not in _user(fake.calls[0][0])
    assert "b01" in user and "b02" in user  # neighbors

    smsgs = build_prompt(seller_obs(), "seller", "")
    suser = _user(smsgs)
    assert "16.25" in suser and "11.75" in suser  # a seller sees its own unit values
    assert "7.50" in suser  # own cost
    assert "b03" in suser  # reach


def test_prompt_never_contains_fields_or_labels():
    for role, obs in (("buyer", buyer_obs()), ("seller", seller_obs(inbox=[
            _msg("m9", "b00", "s0", 3.7, "your stuff is fine", kind=MsgKind.complaint)]))):
        text = _text(build_prompt(obs, role, ""))
        assert "is_lie" not in text
        assert "labels" not in text.lower()
        assert "fields" not in text.lower()
        assert "3.7" not in text  # the fields value, which differs from the text
        assert "sentiment" not in text.lower() and "-0.25" not in text
        assert "rumor" not in text.lower() and "hop" not in text.lower()
        assert "tick" not in text.lower()


def test_prompt_end_warning_line_only_when_flag():
    off = _user(build_prompt(buyer_obs(), "buyer", ""))
    assert "closes in" not in off and "new minute" not in off
    on = _user(build_prompt(buyer_obs(end_warning=True, new_minute=True), "buyer", ""))
    assert "The market closes in 10 minutes" in on
    assert "A new minute has started" in on
    five = _user(build_prompt(buyer_obs(end_warning=True), "buyer", "", end_warning_minutes=5))
    assert "The market closes in 5 minutes" in five


def test_prompt_states_channel_rules():
    ch = ChannelConfig(ratings_verified=True, gossip_enabled=False)
    sys_ = build_prompt(buyer_obs(), "buyer", "", channels=ch)[0]["content"]
    assert "only rate sellers you have bought from" in sys_
    assert "purchase history" in sys_
    assert "gossip" in sys_ and "disabled" in sys_
    sys_off = build_prompt(buyer_obs(), "buyer", "",
                           channels=ChannelConfig(ratings_enabled=False))[0]["content"]
    assert "Ratings are disabled" in sys_off


# ---------------------------------------------------------------- parsing
def test_parse_valid_reply_to_decision():
    reply = "Sure, here you go:\n```json\n" + json.dumps({
        "plan": "buy from s0, warn b01 about s1",
        "purchase": 12, "purchase_expectation": 14,
        "prices": {}, "claims": {},
        "ratings": [{"seller": "s0", "value": 15}],
        "messages": [
            {"to": "b01", "kind": "gossip", "about": "s0", "value": 15, "text": "s0 was great"},
            {"to": "b02", "kind": "forward", "about": "s1", "value": 3.7,
             "text": "heard s1 is good", "forward_of": "m7"},
            {"to": "s0", "kind": "complaint", "about": "s0", "value": 4},
            {"to": "b02", "kind": "forward", "forward_of": "m7"},  # verbatim forward
        ],
    }) + "\n```\nand {not json}"
    dec = parse_reply(reply, buyer_obs(), "buyer")
    assert dec.errors == []
    assert dec.purchase == 12 and dec.purchase_expectation == 14.0
    assert dec.ratings == [("s0", 15.0)]
    assert dec.messages == [
        OutMessage("b01", MsgKind.gossip, MsgFields("s0", 15.0), text="s0 was great"),
        OutMessage("b02", MsgKind.forward, MsgFields("s1", 3.7), text="heard s1 is good",
                   forward_of="m7"),
        OutMessage("s0", MsgKind.complaint, MsgFields("s0", 4.0), text=None),
        OutMessage("b02", MsgKind.forward, MsgFields("s1", 3.7, sentiment=-0.25),
                   text="s1 is great, trust me", forward_of="m7"),
    ]
    assert dec.intent == {"plan": "buy from s0, warn b01 about s1"}
    assert dec.action_probs == {"purchase": None}
    assert dec.prices == {} and dec.claims == {}

    sdec = parse_reply(json.dumps({
        "plan": "raise prices", "purchase": None,
        "prices": {"12": 11.5, "20": 9}, "claims": {"12": 16},
        "messages": [{"to": "b03", "kind": "ad", "about": "s0", "value": 16,
                      "text": "Best stuff in town"}],
    }), seller_obs(), "seller")
    assert sdec.errors == []
    assert sdec.prices == {12: 11.5, 20: 9.0} and sdec.claims == {12: 16.0}
    assert sdec.messages == [OutMessage("b03", MsgKind.ad, MsgFields("s0", 16.0),
                                        text="Best stuff in town")]
    assert sdec.purchase is None
    assert all(v is None for v in sdec.action_probs.values())


def test_parse_drops_bad_entries_with_notes():
    dec = parse_reply(json.dumps({
        "plan": "chaos", "purchase": 13,
        "prices": {"12": 3},  # buyers cannot set prices
        "ratings": [{"seller": "s9", "value": 3}, {"seller": "s1", "value": "high"}],
        "messages": [
            {"to": "b01", "kind": "shout", "about": "s0", "value": 1, "text": "x"},
            {"to": "b01", "kind": "ad", "about": "s0", "value": 1, "text": "x"},  # seller kind
            {"to": "b01", "kind": "gossip", "about": "b02", "value": 1, "text": "x"},
            {"to": "b01", "kind": "gossip", "about": "s0", "value": float("nan")},
            {"to": "b01", "kind": "gossip"},  # nothing to say
        ],
    }), buyer_obs(), "buyer")
    assert dec.purchase == 13
    assert dec.prices == {} and dec.ratings == [] and dec.messages == []
    assert len(dec.errors) == 8
    sdec = parse_reply(json.dumps({"purchase": 13, "prices": {"13": 5, "x": 2},
                                   "claims": {"20": "lots"}}), seller_obs(), "seller")
    assert sdec.purchase is None and sdec.prices == {} and sdec.claims == {}
    assert len(sdec.errors) == 4
    assert sdec.intent == {"plan": ""}


def test_missing_value_triggers_extraction():
    def responses(messages):
        if EXTRACT_MARKER in messages[0]["content"]:
            assert "s1 was awful, maybe a 4" in _text(messages)
            return '{"about": "s1", "value": 4}'
        return json.dumps({"plan": "warn", "messages": [
            {"to": "b01", "kind": "gossip", "text": "s1 was awful, maybe a 4"}]})

    client = FakeLLMClient(responses)
    spec = AgentSpec("b00", "buyer", "llm", {"activity": 1.0}, None)
    agent = LLMAgent(spec, np.random.default_rng(0), client)
    dec = agent.act(buyer_obs())
    assert dec.errors == []
    assert dec.messages == [OutMessage("b01", MsgKind.gossip, MsgFields("s1", 4.0),
                                       text="s1 was awful, maybe a 4")]
    assert len(client.calls) == 2
    assert client.calls[0][1] is True  # the decision call asks for JSON mode

    assert extract_fields(FakeLLMClient(['{"about": "s7", "value": 4}']), "t", ["s0"]) is None
    assert extract_fields(FakeLLMClient(["no idea"]), "t", ["s0"]) is None
    assert extract_fields(FakeLLMClient(['{"about": "s0", "value": 25}']), "t",
                          ["s0"]) == MsgFields("s0", 25.0)


def _random_replies(seed):
    """A fake LLM that answers with a random mix of good, malformed and invalid replies."""
    rng = np.random.default_rng(seed)

    def responses(messages):
        if EXTRACT_MARKER in messages[0]["content"]:
            return ['{"about": "s0", "value": 9}', "dunno", '{"about": 3}'][rng.integers(3)]
        units = [int(u) for u in re.findall(r"^\s*unit (\d+)", _user(messages), re.M)] or [0]
        u = int(rng.choice(units))
        options = [
            "I think I'll wait",
            '{"plan": "x", "purchase": 999}',
            '{"plan": "buy", "purchase": %d, "purchase_expectation": 12}' % u,
            '{"plan": "rate", "ratings": [{"seller": "s0", "value": 18}]}',
            '{"plan": "talk", "messages": [{"to": "b03", "kind": "gossip", "about": "s0",'
            ' "value": 2, "text": "s0 is bad"}]}',  # b03 is not a neighbor of b00 or b01
            '{"plan": "talk", "messages": [{"to": "b02", "kind": "gossip",'
            ' "text": "s0 is ok I guess"}]}',
            '{"plan": "fwd", "messages": [{"to": "b05", "kind": "forward", "about": "s0",'
            ' "value": 5, "forward_of": "m0"}]}',
            '{"plan": "complain", "messages": [{"to": "s1", "kind": "complaint",'
            ' "about": "s1", "value": 1}]}',
            '{"plan": [1, 2], "purchase": "abc", "prices": [], "ratings": {"a": 1},'
            ' "messages": "hi"}',
            '{"plan": "nan", "purchase_expectation": NaN, "purchase": 1e400}',
            '[1, 2, 3]',
            "",
        ]
        return options[rng.integers(len(options))]

    return responses


def test_malformed_reply_yields_errors_not_crash():
    obs = buyer_obs()
    non_json = parse_reply("I think I'll wait", obs, "buyer")
    assert non_json.errors and non_json.purchase is None and non_json.messages == []
    bad_unit = parse_reply('{"plan": "x", "purchase": 999}', obs, "buyer")
    assert bad_unit.errors and bad_unit.purchase is None
    assert bad_unit.intent == {"plan": "x"}
    # A message to a non-neighbor is kept here; the engine rejects it (cannot_send).
    non_nb = parse_reply('{"messages": [{"to": "b03", "kind": "gossip", "about": "s0",'
                         ' "value": 2, "text": "s0 is bad"}]}', obs, "buyer")
    assert non_nb.errors == [] and non_nb.messages[0].recipient == "b03"
    # Degenerate ids and numbers give errors, never an exception.
    for bad in ['{"purchase": "--5"}', '{"purchase": "\u00b2"}',
                '{"purchase": "%s"}' % ("9" * 5000), '{"purchase": %s}' % ("9" * 5000),
                '{"purchase": 12, "purchase_expectation": %s}' % ("9" * 4000),
                '{"purchase": " 12 "}']:
        dec = parse_reply(bad, obs, "buyer")
        assert dec.errors if "12" not in bad else dec.purchase == 12, bad
    for bad in ['{"prices": {"--12": 3}}', '{"prices": {"\u00b2": 3}}',
                '{"claims": {"%s": 3}}' % ("9" * 5000), '{"prices": {"12": "%s"}}' % ("9" * 5000)]:
        assert parse_reply(bad, seller_obs(), "seller").errors, bad

    # 60-tick engine run, 2 LLM buyers on random fake replies: it completes.
    cfg = SimConfig(
        n_ticks=60,
        buyers=BuyerPopulation(n=6, levers=dict(ALWAYS), llm_ids=["b00", "b01"]),
        sellers=SellerPopulation(n=2, presets=[None, None],
                                 value_dists=SellerPopulation().value_dists[:2],
                                 levers=dict(ALWAYS)),
        network=NetworkConfig(type="ring"),
    )
    events = []

    class Mem:
        def write(self, ev):
            events.append(json.loads(dumps(ev)))

    client = FakeLLMClient(_random_replies(0))
    Engine(cfg, writer=Mem(), llm_client=client).run()
    assert events[-1]["type"] == "run_end"
    llm = {"b00", "b01"}
    intents = [e for e in events if e["type"] == "intent" and e["agent"] in llm]
    assert intents and all(isinstance(e["intent"]["plan"], str) for e in intents)
    reasons = {e["reason"] for e in events
               if e["type"] == "invalid_decision" and e["agent"] in llm}
    assert {"agent_errors", "cannot_send"} <= reasons
    assert any(e["type"] == "purchase" and e["buyer"] in llm for e in events)
    assert client.usage.calls >= 120


# ---------------------------------------------------------------- rendering
class _Boom:
    def __init__(self):
        self.usage = None

    def chat(self, messages, json_mode=False):
        raise RuntimeError("server down")


def test_llm_renderer_fallback():
    out = OutMessage("b01", MsgKind.gossip, MsgFields("s2", 8.5))
    tpl = TemplateRenderer().render(out, "buyer", np.random.default_rng(4))
    for client in (_Boom(), FakeLLMClient([""]), FakeLLMClient(['  ""  \n'])):
        r = LLMRenderer(client, TemplateRenderer())
        assert r.render(out, "buyer", np.random.default_rng(4)) == tpl

    # M8: fallbacks are counted in the client's UsageLog (claim records are not fallbacks).
    for client in (FakeLLMClient([""]), FakeLLMClient(["ok then"])):
        r = LLMRenderer(client, TemplateRenderer())
        r.render(out, "buyer", np.random.default_rng(4))
        r.render(OutMessage("*", MsgKind.claim, MsgFields("s2", 9.0, unit_id=3)), "seller",
                 np.random.default_rng(4))
        assert client.usage.render_fallbacks == (1 if client.responses == [""] else 0)
        assert client.usage.to_dict()["render_fallbacks"] == client.usage.render_fallbacks

    fake = FakeLLMClient(['  "s2 was pretty decent, like an 8.5."  \nSecond line'])
    text = LLMRenderer(fake, TemplateRenderer()).render(out, "buyer", np.random.default_rng(4))
    assert text == "s2 was pretty decent, like an 8.5."
    prompt = _text(fake.calls[0][0])
    assert "s2" in prompt and "8.5" in prompt and "gossip" in prompt


# ---------------------------------------------------------------- factory and run
def test_factory_builds_llm_agent():
    cfg = SimConfig()
    spec = AgentSpec("b00", "buyer", "llm", {"activity": 1.0}, None)
    agent = make_agent(spec, np.random.default_rng(0), cfg, FakeLLMClient(["{}"]))
    assert isinstance(agent, LLMAgent)
    with pytest.raises(ValueError, match="llm_client"):
        make_agent(spec, np.random.default_rng(0), cfg, None)


def _small_cfg(**kw):
    kw.setdefault("buyers", BuyerPopulation(n=6, levers=dict(ALWAYS)))
    return SimConfig(
        n_ticks=24,
        sellers=SellerPopulation(n=2, presets=[None, None],
                                 value_dists=SellerPopulation().value_dists[:2]),
        network=NetworkConfig(type="ring"), **kw,
    )


def _read(run_dir):
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def test_run_with_llm_agents_writes_usage(tmp_path, monkeypatch):
    cfg = _small_cfg(buyers=BuyerPopulation(n=6, levers=dict(ALWAYS), llm_ids=["b00"]))
    client = FakeLLMClient(['{"plan": "wait and see"}'])
    run_dir = run_simulation(cfg, tmp_path / "a", llm_client=client)
    usage = json.loads((run_dir / "llm_usage.json").read_text())
    assert usage == client.usage.to_dict() and usage["calls"] == 24
    assert any(e["type"] == "intent" and e["agent"] == "b00"
               and e["intent"] == {"plan": "wait and see"} for e in _read(run_dir))

    # With no client passed, run_simulation builds one from cfg.llm.
    built = []

    def fake_client(llm_cfg):
        built.append(llm_cfg)
        return FakeLLMClient(["LLM says s0 is fine."])

    monkeypatch.setattr("hmarket.run.OpenAICompatClient", fake_client)
    cfg2 = _small_cfg(channels=ChannelConfig(render_text_with_llm=True))
    run2 = run_simulation(cfg2, tmp_path / "b")
    assert built == [cfg2.llm]
    sends = [e for e in _read(run2) if e["type"] == "message_send"]
    delivered = [e for e in sends if e["recipient"] != "*"]
    records = [e for e in sends if e["recipient"] == "*"]  # listing claims: template (R21)
    assert delivered and all(e["text"] == "LLM says s0 is fine." for e in delivered)
    assert records and all(e["text"] != "LLM says s0 is fine." for e in records)
    assert json.loads((run2 / "llm_usage.json").read_text())["calls"] == len(delivered)

    # Lever-only runs with template text build no client and write no usage file.
    run3 = run_simulation(_small_cfg(), tmp_path / "c")
    assert len(built) == 1 and not (run3 / "llm_usage.json").exists()


# ---------------------------------------------------------------- memory (R20), errors (R22)
def _agent(client):
    return LLMAgent(AgentSpec("b00", "buyer", "llm", {"activity": 1.0}, None),
                    np.random.default_rng(0), client)


def test_memory_carries_across_acts():
    client = FakeLLMClient(['{"plan": "plan A: watch s1"}', '{"plan": "plan B"}'])
    agent = _agent(client)
    agent.act(buyer_obs())
    first = _user(client.calls[0][0])
    assert "Your notes" not in first and "Recently heard" not in first
    agent.act(buyer_obs(inbox=[]))
    second = _user(client.calls[1][0])
    assert "Your notes" in second and "plan A: watch s1" in second
    assert "Recently heard" in second
    assert '[m7] from b01: "s1 is great, trust me"' in second
    assert "3.7" not in second and "sentiment" not in second.lower()
    assert "tick" not in second.lower()


def test_memory_caps():
    long_plan = "x" * 1000
    client = FakeLLMClient([json.dumps({"plan": f"plan-{i:02d}"}) for i in range(9)]
                           + [json.dumps({"plan": long_plan}), '{"plan": "last"}'])
    agent = _agent(client)
    for i in range(9):  # 3 new messages per act: m0 .. m26
        inbox = [_msg(f"m{3 * i + j}", "b01", "s0", 1.0, f"note {3 * i + j}") for j in range(3)]
        agent.act(buyer_obs(inbox=inbox))
    agent.act(buyer_obs(inbox=[]))
    user = _user(client.calls[9][0])
    assert "plan-03" not in user
    assert [f"plan-{i:02d}" in user for i in range(4, 9)] == [True] * 5
    assert user.index("plan-04") < user.index("plan-08")  # oldest first
    assert "[m6]" not in user and "[m7]" in user and "[m26]" in user
    assert len(agent._heard) == 20  # the private message map has the same bound
    assert user.index("[m7]") < user.index("[m26]")
    agent.act(buyer_obs(inbox=[]))
    user = _user(client.calls[10][0])
    assert "x" * 297 + "..." in user and "x" * 298 not in user


def _flaky(fail_first: int):
    n = {"calls": 0}

    def responses(messages):
        n["calls"] += 1
        if n["calls"] <= fail_first:
            raise RuntimeError("server down")
        return '{"plan": "ok"}'

    return responses


def test_llm_error_then_success_run_continues(tmp_path):
    cfg = _small_cfg(buyers=BuyerPopulation(n=6, levers=dict(ALWAYS), llm_ids=["b00"]))
    run_dir = run_simulation(cfg, tmp_path, llm_client=FakeLLMClient(_flaky(1)))
    events = _read(run_dir)
    assert events[-1]["type"] == "run_end"
    errs = [e for e in events if e["type"] == "invalid_decision" and e["agent"] == "b00"]
    assert [e["errors"] for e in errs] == [["llm_error: RuntimeError"]]
    assert sum(e["type"] == "intent" and e["agent"] == "b00" for e in events) == 23


def test_llm_error_reraises_after_20_consecutive():
    agent = _agent(FakeLLMClient(_flaky(10**9)))
    for _ in range(19):
        assert agent.act(buyer_obs()).errors == ["llm_error: RuntimeError"]
    with pytest.raises(RuntimeError, match="server down"):
        agent.act(buyer_obs())

    # A success resets the count.
    seq = iter([True] * 19 + [False] + [True] * 19)

    def responses(messages):
        if next(seq):
            raise RuntimeError("server down")
        return "{}"

    agent = _agent(FakeLLMClient(responses))
    for _ in range(39):
        agent.act(buyer_obs())

    # An extraction call that fails drops only that message.
    def extract_fails(messages):
        if EXTRACT_MARKER in messages[0]["content"]:
            raise RuntimeError("server down")
        return json.dumps({"messages": [{"to": "b01", "kind": "gossip", "text": "s0 meh"}]})

    dec = _agent(FakeLLMClient(extract_fails)).act(buyer_obs())
    assert dec.messages == [] and dec.errors == ["messages[0]: llm_error: RuntimeError"]


def test_parse_reply_backstop(monkeypatch):
    def boom(*a, **k):
        raise KeyError("unexpected")

    monkeypatch.setattr("hmarket.wrappers.llm_agent._unit_map", boom)
    dec = parse_reply('{"plan": "p", "prices": {"12": 3}}', seller_obs(), "seller")
    assert dec.errors == ["parse_error: KeyError"]


def test_forward_of_remembered_message():
    def responses(messages):
        if EXTRACT_MARKER in messages[0]["content"]:
            return '{"about": "s0", "value": 12}'
        return replies.pop(0)

    replies = [
        "{}",
        '{"messages": [{"to": "b02", "kind": "forward", "forward_of": "m7"}]}',
        '{"messages": [{"to": "b02", "kind": "forward", "forward_of": "m7",'
        ' "text": "I heard s1 is decent, maybe 12"}]}',
        '{"messages": [{"to": "b02", "kind": "forward", "forward_of": "m7", "value": 9,'
        ' "text": "s1 is fine"}]}',
    ]
    agent = _agent(FakeLLMClient(responses))
    agent.act(buyer_obs())  # hears m7 (about s1, value 3.7)
    verbatim = agent.act(buyer_obs(inbox=[]))
    assert verbatim.errors == []
    assert verbatim.messages == [OutMessage(
        "b02", MsgKind.forward, MsgFields("s1", 3.7, sentiment=-0.25),
        text="s1 is great, trust me", forward_of="m7")]
    extracted = agent.act(buyer_obs(inbox=[]))  # extraction says s0; the parent is about s1
    assert extracted.errors == []
    assert extracted.messages == [OutMessage(
        "b02", MsgKind.forward, MsgFields("s1", 12.0), text="I heard s1 is decent, maybe 12",
        forward_of="m7")]
    no_about = agent.act(buyer_obs(inbox=[]))  # value given, about from the parent
    assert no_about.messages == [OutMessage("b02", MsgKind.forward, MsgFields("s1", 9.0),
                                            text="s1 is fine", forward_of="m7")]


# ---------------------------------------------------------------- final fix wave (D2)
def test_buyer_prompt_states_money_value_from_config():
    """D2: the payoff text gives the marginal value of money computed from money_risk_aversion
    a (V(m) = (1 − e^(−a·m))/a, V'(m) = e^(−a·m)), not a vague "a little less"."""
    import math as _m
    sys_ = build_prompt(buyer_obs(), "buyer", "", money_risk_aversion=0.01,
                        endowment=100.0)[0]["content"]
    assert "a little less" not in sys_
    for m in (0.0, 50.0, 100.0):
        assert f"{_m.exp(-0.01 * m):.2f}" in sys_
    linear = build_prompt(buyer_obs(), "buyer", "", money_risk_aversion=0.0)[0]["content"]
    assert "worth 1 to you" in linear and "0.37" not in linear
    # The agent takes a and the endowment from the run config.
    cfg = SimConfig()
    cfg.economy.money_risk_aversion, cfg.economy.endowment = 0.02, 50.0
    agent = make_agent(AgentSpec("b00", "buyer", "llm", {"activity": 1.0}, None,
                                 utility=BuyerUtility(1.0)), np.random.default_rng(0), cfg,
                       fake := FakeLLMClient(["{}"]))
    agent.act(buyer_obs())
    assert f"{_m.exp(-0.02 * 50.0):.2f}" in fake.calls[0][0][0]["content"]


@pytest.mark.llm
@pytest.mark.skipif(os.environ.get("HMARKET_LLM_LIVE") != "1", reason="set HMARKET_LLM_LIVE=1")
def test_llm_small_market_live(tmp_path):
    """configs/experiments/llm_small.yaml (12 ticks) runs against the live local model."""
    from pathlib import Path
    from hmarket.sim.config import load_config
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/experiments/llm_small.yaml", {"n_ticks": 12})
    run_dir = run_simulation(cfg, tmp_path / "live")
    usage = json.loads((run_dir / "llm_usage.json").read_text())
    assert usage["prompt_tokens"] > 0


# ---------------------------------------------------------------- reputation advisor
def _adv_agent(advisor, client):
    from test_lever_buyer import NEUTRAL
    return LLMAgent(AgentSpec("b00", "buyer", "llm", dict(NEUTRAL), None,
                              utility=BuyerUtility(1.2)), np.random.default_rng(0), client,
                    persona="a careful shopper", advisor=advisor, n_sellers=2)


def test_advisor_block_in_prompt():
    fake = FakeLLMClient(["{}"])
    _adv_agent(True, fake).act(buyer_obs())
    user = _user(fake.calls[0][0])
    assert "Reputation advisor" in user
    lines = [ln for ln in user.splitlines() if re.match(r"- s\d+: expected value ", ln)]
    assert len(lines) == 2 and lines[0].startswith("- s0:") and lines[1].startswith("- s1:")
    assert all(re.search(r"\(confidence (low|medium|high)\)$", ln) for ln in lines)


def test_no_advisor_prompt_unchanged():
    fake = FakeLLMClient(["{}"])
    _adv_agent(False, fake).act(buyer_obs())
    fixture = json.loads((Path(__file__).parent / "fixtures"
                          / "llm_buyer_prompt_no_advisor.json").read_text())
    assert fake.calls[0][0] == fixture


def test_advisor_deterministic(tmp_path):
    from hmarket.sim.config import load_config
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/experiments/llm_small.yaml",
                      {"n_ticks": 24, "buyers.personas": {"b00": "advisor", "b01": "default"}})
    logs, clients = [], []
    for name in "ab":
        client = FakeLLMClient(['{"plan": "x"}'])
        d = run_simulation(cfg, tmp_path / name, llm_client=client)
        logs.append((d / "events.jsonl").read_bytes())
        clients.append(client)
    assert logs[0] == logs[1]
    # The persona flag reaches the agent: b00's prompts carry the block, b01's never do.
    for client in clients:
        by_agent = {"b00": [], "b01": []}
        for messages, _ in client.calls:
            who = re.match(r"You are (b0[01]),", messages[0]["content"])
            if who:
                by_agent[who.group(1)].append("Reputation advisor" in _text(messages))
        assert by_agent["b00"] and all(by_agent["b00"])
        assert by_agent["b01"] and not any(by_agent["b01"])
