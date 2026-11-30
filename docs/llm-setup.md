# LLM setup (Qwen, OpenAI-compatible)

All LLM calls go through `hmarket.llm.client.LLMClient`, which speaks the OpenAI chat API.
The default is the 3B Qwen instruct model (`llm.model: qwen2.5:3b-instruct`), installed locally via
Ollama. 7B (`qwen2.5:7b-instruct`) is the recommendation on Oscar. Changing models is a
config change only: edit `llm.model` and `llm.base_url` (and `llm.api_key_env` if the server
needs a key, naming the environment variable that holds it).

## Laptop: Ollama

```bash
ollama pull qwen2.5:3b-instruct      # laptop default; 7B on Oscar; or a newer Qwen instruct tag that fits your RAM
ollama serve                          # serves http://localhost:11434/v1
```

Defaults already point at `http://localhost:11434/v1`, so no config change is needed.

## Oscar: Ollama module

`scripts/oscar/llm_study.sbatch` loads CCV's `ollama` module inside a GPU job, serves on a free
port, and sets `HMARKET_LLM_BASE_URL` (a transport-only override of `llm.base_url`: config
hashes and cache keys keep the configured value). Details: `docs/oscar.md` section 5.

Checked 2026-11-30: CCV's shared model folder has no `qwen2.5` instruct tags (only
`qwen2.5-coder`, `qwen2.5vl`, `qwen3*`), so `qwen2.5:7b-instruct` (id `845dbda0ea48`, 4.7 GB)
was pulled into `~/scratch/ollama_models`, which the job script uses by default. Module pinned:
`ollama/0.32.14-etiz`.

## Other GPU machines: vLLM

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
```

Then set, in your config:

```yaml
llm:
  base_url: http://<host>:8000/v1
  model: Qwen/Qwen2.5-7B-Instruct
```

On Oscar, run the server inside a GPU job and use the node's hostname; tunnel the port
(`ssh -L 8000:<node>:8000 ...`) if the client runs elsewhere.

## Swapping models

Change only `llm.model` and `llm.base_url`. Responses are cached on disk under `llm.cache_dir`
(keyed by model, messages, temperature, seed, json_mode), so a new model never reuses another
model's cache entries.

## Check the connection

```bash
python -m hmarket.llm.ping                       # uses the default LLMConfig
python -m hmarket.llm.ping --config configs/base.yaml
HMARKET_LLM_LIVE=1 .venv/bin/pytest -m llm -q    # live smoke (2 tests, needs `ollama serve`); skipped by default
```

The ping sends one short chat and prints the model, the reply and the token counts. Exit code 0
means success.

## Pinning the model

The pin is `qwen2.5:3b-instruct` locally (the default in `configs/base.yaml`, `llm.model`) and
`qwen2.5:7b-instruct` on Oscar (set `llm.model` and `llm.base_url` there). Every run records the
model in its config, so keep to these tags. If you move to a newer release, update
`configs/base.yaml` and `CLAUDE.md` together.

