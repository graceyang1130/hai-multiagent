import numpy as np
import pytest

from hmarket.agents.text_render import TemplateRenderer
from hmarket.sim.types import MsgFields, MsgKind, OutMessage


def _msg(kind, value=8.5, unit_id=None):
    return OutMessage("b1", kind, MsgFields(about="s2", value=value, unit_id=unit_id))


@pytest.mark.parametrize("kind", list(MsgKind))
def test_renders_every_kind(kind):
    r = TemplateRenderer()
    for seed in range(20):
        assert r.render(_msg(kind), "buyer", np.random.default_rng(seed))
        assert r.render(_msg(kind, unit_id=12), "buyer", np.random.default_rng(seed))


@pytest.mark.parametrize("kind", list(MsgKind))
def test_mentions_about_and_value(kind):
    r = TemplateRenderer()
    for seed in range(20):
        t = r.render(_msg(kind, 8.54, unit_id=12), "buyer", np.random.default_rng(seed))
        assert "s2" in t
        assert "8.5" in t


def test_word_thresholds():
    r = TemplateRenderer()
    for v, w in [(16, "great"), (12, "decent"), (7, "poor"), (2, "terrible")]:
        words = {w for w in ("great", "decent", "poor", "terrible")
                 if any(w in r.render(_msg(MsgKind.gossip, v), "b", np.random.default_rng(s))
                        for s in range(10))}
        assert w in words


def test_deterministic_given_rng():
    r = TemplateRenderer()
    a = [r.render(_msg(MsgKind.ad), "seller", g) for g in [np.random.default_rng(3)] * 5]
    g1, g2 = np.random.default_rng(3), np.random.default_rng(3)
    assert [r.render(_msg(MsgKind.ad), "s", g1) for _ in range(5)] == \
           [r.render(_msg(MsgKind.ad), "s", g2) for _ in range(5)]
    assert a


@pytest.mark.parametrize("kind", list(MsgKind))
def test_variety(kind):
    r = TemplateRenderer()
    g = np.random.default_rng(0)
    assert len({r.render(_msg(kind), "buyer", g) for _ in range(50)}) >= 3


def test_llm_renderer_skips_claim_records():
    from hmarket.agents.text_render import LLMRenderer
    from hmarket.llm.client import FakeLLMClient

    fake = FakeLLMClient(["LLM text"])
    r = LLMRenderer(fake, TemplateRenderer())
    record = OutMessage("*", MsgKind.claim, MsgFields(about="s0", value=12.0, unit_id=3))
    expected = TemplateRenderer().render(record, "seller", np.random.default_rng(1))
    assert r.render(record, "seller", np.random.default_rng(1)) == expected
    assert fake.calls == []
    sent = OutMessage("b01", MsgKind.claim, MsgFields(about="s0", value=12.0))
    assert r.render(sent, "seller", np.random.default_rng(1)) == "LLM text"
    assert len(fake.calls) == 1
