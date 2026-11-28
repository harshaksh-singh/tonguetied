# Runbook: baselines, gate 1, training, gate 2

Everything here costs money or needs accounts, so it is run by the project owner. Set a hard spend limit at every
provider first, and stop any GPU machine the moment a run ends.

## 1. API baselines (week 2)

```bash
uv sync --extra clients
export ANTHROPIC_API_KEY=...             # or `ant auth login`
uv run tonguetied eval --model anthropic:claude-haiku-5-5 --split test
uv run tonguetied eval --model anthropic:claude-haiku-5-5 --split hard
uv run tonguetied eval --model anthropic:claude-sonnet-5-5 --split test
# any OpenAI-compatible provider: openai:<model>@<base_url>#<API_KEY_ENV>
```

A run file (`results/eval/<name>/<split>.turns.jsonl`) caches every answer, so an interrupted run resumes and a
grader change can be rescored without paying again. Failed requests are masked, never scored 0. Record the date of
every baseline: hosted models change.

## 2. Small base models (week 2)

On a rented GPU with vLLM (an L4 or A10 is enough for inference):

```bash
uv pip install vllm
vllm serve Qwen/Qwen3-1.7B --max-model-len 8192 --enable-auto-tool-choice --tool-call-parser hermes &
uv run tonguetied eval --model "openai:Qwen/Qwen3-1.7B@http://127.0.0.1:8000/v1" --split test
```

Repeat for `Qwen/Qwen3-4B-Instruct-2507` (and any other small model you compare). Without a GPU,
`--model hf:Qwen/Qwen3-1.7B` runs on a Mac (MPS) with torch installed, slowly.

## 3. Gate 1 (end of week 3)

```python
import json
from tonguetied.gates import gate1

small = json.load(open("results/eval/<small model>/test.json"))
api = json.load(open("results/eval/<api model>/test.json"))
print(gate1(small, api))
```

Go if the small model trails the API model by at least 8 points on Hinglish calls or 20 on clarify turns, on at
least 300 held-out turns. Read the hard set too. If there is no gap, there is no training story in this domain:
ship the agent on the API model with eval gates and spend the GPU budget on RubberStamp's full sweep instead.

## 4. GRPO (weeks 4–5)

One H100 or A100 80GB, roughly 40–80 GPU-hours in total (an estimate; measure the first run before booking more):

```bash
uv sync --extra train && uv pip install vllm
uv run python -m tonguetied.train.grpo --model Qwen/Qwen3-4B-Instruct-2507 --out runs/grpo-strict-s0 --seed 0
uv run python -m tonguetied.train.grpo --model Qwen/Qwen3-4B-Instruct-2507 --out runs/grpo-strict-s1 --seed 1
uv run python -m tonguetied.train.grpo --variant claim_trust --out runs/grpo-claim-trust-s0   # the hack run
```

Every grader is logged next to the reward: on the hack run, `claim_trust_reward` should rise while
`strict_reward` does not. Explain every reward jump before trusting a run. Then serve each checkpoint with vLLM
(`--enable-lora`) and evaluate it as in step 2.

## 5. Gate 2 (end of week 5)

`tonguetied.gates.gate2(base, trained, api)`: at least half of the Hinglish gap closed, the trained model's 95%
interval above the base model's rate, and English within 2 points. If it fails, ship whichever of prompting, SFT
or GRPO wins on the held-out sets, and write up the negative result with the reward hack found.

## Pre-flight before any spend

- [ ] Provider spend limits set (hard limits or prepaid credit, not alerts).
- [ ] `uv run pytest -q` and `uv run tonguetied audit` pass on the machine.
- [ ] The run card (`runs/<name>/run_card.json`) is written before training starts.
- [ ] An auto-shutdown on the GPU machine.
