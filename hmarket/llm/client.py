"""OpenAI-compatible LLM client (Qwen via Ollama/vLLM by default) with cache and retries."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import openai

from hmarket.sim.config import LLMConfig

BACKOFF_S = (0.5, 1.0, 2.0)


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    cached: bool


@dataclass
class UsageLog:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hits: int = 0

    def record(self, prompt_tokens: int, completion_tokens: int, cached: bool) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cache_hits += int(cached)

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_hits": self.cache_hits,
        }


class LLMClient(Protocol):
    usage: UsageLog

    def chat(self, messages: list[dict], json_mode: bool = False) -> LLMResponse: ...


class OpenAICompatClient:
    def __init__(
        self,
        cfg: LLMConfig,
        sleep: Callable[[float], None] = time.sleep,
        client: openai.OpenAI | None = None,
    ) -> None:
        self.cfg = cfg
        self.usage = UsageLog()
        self._sleep = sleep
        self._cache_dir = Path(cfg.cache_dir)
        self._client = client or openai.OpenAI(
            base_url=cfg.base_url,
            api_key=os.environ.get(cfg.api_key_env or "", "none"),
            timeout=cfg.timeout_s,
            max_retries=0,
        )

    def _key(self, messages: list[dict], json_mode: bool) -> str:
        payload = json.dumps(
            [self.cfg.model, messages, self.cfg.temperature, self.cfg.seed, json_mode],
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _create(self, kwargs: dict):
        """One API call with retries on connection errors and 5xx."""
        for attempt in range(len(BACKOFF_S) + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except (openai.APIConnectionError, openai.InternalServerError):
                if attempt == len(BACKOFF_S):
                    raise
                self._sleep(BACKOFF_S[attempt])

    def chat(self, messages: list[dict], json_mode: bool = False) -> LLMResponse:
        path = self._cache_dir / f"{self._key(messages, json_mode)}.json"
        if path.exists():
            d = json.loads(path.read_text())
            resp = LLMResponse(cached=True, **{k: d[k] for k in (
                "text", "prompt_tokens", "completion_tokens", "model")})
            self.usage.record(resp.prompt_tokens, resp.completion_tokens, True)
            return resp
        kwargs = dict(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature,
            seed=self.cfg.seed,
            max_tokens=self.cfg.max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
            try:
                out = self._create(kwargs)
            except openai.BadRequestError:
                del kwargs["response_format"]
                out = self._create(kwargs)
        else:
            out = self._create(kwargs)
        usage = getattr(out, "usage", None)
        resp = LLMResponse(
            text=out.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=self.cfg.model,
            cached=False,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "text": resp.text, "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens, "model": resp.model,
        }))
        self.usage.record(resp.prompt_tokens, resp.completion_tokens, False)
        return resp


@dataclass
class FakeLLMClient:
    """Deterministic stand-in: cycles a list of responses, or maps messages to text."""

    responses: list[str] | Callable[[list[dict]], str]
    model: str = "fake"
    usage: UsageLog = field(default_factory=UsageLog)
    calls: list[tuple[list[dict], bool]] = field(default_factory=list)

    def chat(self, messages: list[dict], json_mode: bool = False) -> LLMResponse:
        i = len(self.calls)
        self.calls.append((messages, json_mode))
        if callable(self.responses):
            text = self.responses(messages)
        else:
            text = self.responses[i % len(self.responses)]
        self.usage.record(0, 0, False)
        return LLMResponse(text=text, prompt_tokens=0, completion_tokens=0,
                           model=self.model, cached=False)
