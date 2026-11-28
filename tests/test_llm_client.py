import os
import subprocess
import sys
from types import SimpleNamespace

import httpx2
import openai
import pytest

from hmarket.llm.client import FakeLLMClient, OpenAICompatClient, UsageLog
from hmarket.sim.config import LLMConfig

MSGS = [{"role": "user", "content": "hi"}]


def _ok(text="hello", pt=5, ct=3):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


def _conn_err():
    return openai.APIConnectionError(request=httpx2.Request("POST", "http://x/v1"))


def _status_err(cls, code):
    req = httpx2.Request("POST", "http://x/v1")
    return cls("boom", response=httpx2.Response(code, request=req), body=None)


def _client(tmp_path, side_effects, sleeps=None):
    cfg = LLMConfig(cache_dir=str(tmp_path / "cache"))
    sleeps = sleeps if sleeps is not None else []
    c = OpenAICompatClient(cfg, sleep=sleeps.append)
    calls = []
    effects = list(side_effects)

    def create(**kw):
        calls.append(kw)
        e = effects.pop(0)
        if isinstance(e, Exception):
            raise e
        return e

    c._client.chat.completions.create = create
    return c, calls, sleeps


def test_fake_client_returns_and_counts():
    f = FakeLLMClient(["a", "b"])
    r1 = f.chat(MSGS)
    r2 = f.chat(MSGS, json_mode=True)
    assert (r1.text, r2.text) == ("a", "b")
    assert f.calls == [(MSGS, False), (MSGS, True)]
    assert f.usage.to_dict()["calls"] == 2
    g = FakeLLMClient(lambda m: m[-1]["content"].upper())
    assert g.chat(MSGS).text == "HI"


def test_usage_log_to_dict():
    u = UsageLog()
    u.record(4, 2, cached=False)
    u.record(4, 2, cached=True)
    u.render_fallbacks += 1
    assert u.to_dict() == {
        "calls": 2, "prompt_tokens": 8, "completion_tokens": 4, "cache_hits": 1,
        "render_fallbacks": 1,
    }


def test_cache_hit_second_call(tmp_path):
    c, calls, _ = _client(tmp_path, [_ok("hello")])
    r1 = c.chat(MSGS)
    r2 = c.chat(MSGS)
    assert len(calls) == 1
    assert (r1.cached, r2.cached) == (False, True)
    assert r2.text == "hello" and r2.prompt_tokens == 5
    assert c.usage.cache_hits == 1
    assert calls[0]["temperature"] == 0.7 and calls[0]["seed"] == 0
    assert calls[0]["max_tokens"] == 512
    # persisted on disk: a fresh client sees the hit
    c2, calls2, _ = _client(tmp_path, [])
    assert c2.chat(MSGS).cached is True and calls2 == []
    # different json_mode is a different key
    c3, calls3, _ = _client(tmp_path, [_ok("{}")])
    c3.chat(MSGS, json_mode=True)
    assert len(calls3) == 1


def test_retry_then_success(tmp_path):
    c, calls, sleeps = _client(tmp_path, [_conn_err(), _conn_err(), _ok()])
    assert c.chat(MSGS).text == "hello"
    assert len(calls) == 3 and sleeps == [0.5, 1.0]


def test_retry_5xx_and_exhaustion(tmp_path):
    errs = [_status_err(openai.InternalServerError, 503) for _ in range(4)]
    c, calls, sleeps = _client(tmp_path, errs)
    with pytest.raises(openai.InternalServerError):
        c.chat(MSGS)
    assert len(calls) == 4 and sleeps == [0.5, 1.0, 2.0]


def test_json_mode_fallback(tmp_path):
    c, calls, _ = _client(
        tmp_path, [_status_err(openai.BadRequestError, 400), _ok("{}")]
    )
    r = c.chat(MSGS, json_mode=True)
    assert r.text == "{}"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[1]


@pytest.mark.llm
@pytest.mark.skipif(
    os.environ.get("HMARKET_LLM_LIVE") != "1", reason="set HMARKET_LLM_LIVE=1"
)
def test_ping_live():
    p = subprocess.run(
        [sys.executable, "-m", "hmarket.llm.ping"], capture_output=True, text=True
    )
    assert p.returncode == 0, p.stderr


# ---------------------------------------------------------------- final fix wave (M7)
def test_cache_written_atomically(tmp_path, monkeypatch):
    """The cache entry is written to a temp file in the cache dir, then os.replace'd into place,
    so a crash mid-write never leaves a truncated entry."""
    import hmarket.llm.client as client_mod
    moves = []
    real = os.replace

    def spy(src, dst):
        moves.append((str(src), str(dst)))
        real(src, dst)

    monkeypatch.setattr(client_mod.os, "replace", spy)
    c, _, _ = _client(tmp_path, [_ok("hello")])
    c.chat(MSGS)
    (src, dst), = moves
    cache = tmp_path / "cache"
    assert os.path.dirname(src) == os.path.dirname(dst) == str(cache)
    assert dst.endswith(".json") and src != dst and not os.path.exists(src)
    assert [p.name for p in cache.iterdir()] == [os.path.basename(dst)]


def test_unreadable_cache_entry_is_a_miss(tmp_path):
    c, calls, _ = _client(tmp_path, [_ok("first"), _ok("again")])
    c.chat(MSGS)
    (entry,) = (tmp_path / "cache").iterdir()
    entry.write_text('{"text": "trunc')  # a torn write from an older version
    r = c.chat(MSGS)
    assert len(calls) == 2 and r.cached is False and r.text == "again"
    assert c.chat(MSGS).cached is True  # rewritten whole


def test_cache_key_includes_max_tokens_and_base_url(tmp_path):
    base = LLMConfig(cache_dir=str(tmp_path / "cache"))
    keys = {OpenAICompatClient(cfg)._key(MSGS, False) for cfg in (
        base, LLMConfig(cache_dir=base.cache_dir, max_tokens=64),
        LLMConfig(cache_dir=base.cache_dir, base_url="http://gpu-node:8000/v1"))}
    assert len(keys) == 3


def test_base_url_env_override(tmp_path, monkeypatch):
    """HMARKET_LLM_BASE_URL moves the transport only: the cache key keeps the config's base_url."""
    cfg = LLMConfig(cache_dir=str(tmp_path))
    plain = OpenAICompatClient(cfg)
    monkeypatch.setenv("HMARKET_LLM_BASE_URL", "http://127.0.0.1:40123/v1")
    moved = OpenAICompatClient(cfg)
    assert str(moved._client.base_url).rstrip("/") == "http://127.0.0.1:40123/v1"
    assert str(plain._client.base_url).rstrip("/") == cfg.base_url
    msgs = [{"role": "user", "content": "hi"}]
    assert moved._key(msgs, False) == plain._key(msgs, False)
