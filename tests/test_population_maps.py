import numpy as np
import pytest
import yaml

from hmarket.agents.factory import make_agent
from hmarket.llm.client import FakeLLMClient
from hmarket.sim import config as C
from hmarket.sim.config import config_from_dict, config_hash, dump_config, load_config
from hmarket.sim.population import build_population, load_personas, used_presets


def _cfg(buyers=None, sellers=None):
    d = {"buyers": {"n": 20, **(buyers or {})}}
    if sellers:
        d["sellers"] = sellers
    return config_from_dict(d)


def test_kind_and_preset_ids_assign_per_buyer():
    cfg = _cfg({"kind_ids": {"tran_cohen": ["b00"]}, "preset_ids": {"skeptic": ["b01", "b02"]}})
    specs = {s.agent_id: s for s in build_population(cfg, np.random.default_rng(0))}
    for i in ("b01", "b02"):
        assert specs[i].preset == "skeptic"
        assert specs[i].levers["claim_reliance"] == 0.1
    assert specs["b03"].preset is None
    assert specs["b00"].kind == "tran_cohen"
    assert "skeptic" in used_presets(cfg)


def test_unknown_id_rejected():
    with pytest.raises(ValueError, match="b99"):
        _cfg({"preset_ids": {"skeptic": ["b99"]}})


def test_id_in_two_kinds_rejected():
    with pytest.raises(ValueError, match="b00"):
        _cfg({"llm_ids": ["b00"], "kind_ids": {"lever": ["b00"]}})


def test_persona_requires_llm_and_known_name():
    with pytest.raises(ValueError, match="b00"):
        _cfg({"personas": {"b00": "skeptical"}})
    with pytest.raises(ValueError, match="skeptical"):
        _cfg({"llm_ids": ["b00"], "personas": {"b00": "nope"}})
    with pytest.raises(ValueError, match="s0"):
        _cfg(sellers={"personas": {"s0": "skeptical"}})


def test_persona_reaches_llm_agent():
    cfg = _cfg({"llm_ids": ["b00"], "personas": {"b00": "skeptical"}})
    spec = build_population(cfg, np.random.default_rng(0))[0]
    assert spec.persona == "skeptical"
    agent = make_agent(spec, np.random.default_rng(0), cfg, FakeLLMClient(["{}"]))
    assert agent.persona == load_personas()["skeptical"]["text"]
    assert load_personas()["advisor"]["advisor"] is True
    assert load_personas()["skeptical"]["advisor"] is False


def test_config_hash_covers_personas(tmp_path, monkeypatch):
    cfg = _cfg({"llm_ids": ["b00"], "personas": {"b00": "skeptical"}})
    h0 = config_hash(cfg)
    other = tmp_path / "personas.yaml"
    other.write_text(C.PERSONAS_PATH.read_text().replace("skeptical", "skeptica1", 1))
    monkeypatch.setattr(C, "PERSONAS_PATH", other)
    assert config_hash(cfg) != h0


def test_existing_config_unchanged():
    cfg = load_config("configs/base.yaml")
    assert config_hash(cfg) == "5fee2c4a4996"
    assert all(s.persona is None for s in build_population(cfg, np.random.default_rng(0)))
