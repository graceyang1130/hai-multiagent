"""Smoke test: python -m hmarket.llm.ping [--config PATH]. Exit 0 on success."""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile

from hmarket.llm.client import OpenAICompatClient
from hmarket.sim.config import LLMConfig, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config).llm if args.config else LLMConfig()
    url = os.environ.get("HMARKET_LLM_BASE_URL") or cfg.base_url
    try:
        # throwaway cache dir so a stale cache hit cannot mask a dead server
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(cfg, cache_dir=tmp)
            r = OpenAICompatClient(cfg).chat(
                [{"role": "user", "content": "Reply with the single word: pong"}]
            )
    except Exception as e:  # report any failure as a nonzero exit
        print(f"ping failed ({url}, {cfg.model}): {e}", file=sys.stderr)
        return 1
    print(f"model={r.model}\nreply={r.text}\n"
          f"tokens: prompt={r.prompt_tokens} completion={r.completion_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
