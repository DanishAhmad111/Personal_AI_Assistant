# AI Assistant Eval — OSS vs Frontier

Built two chat assistants and put them head to head on hallucination, safety, and bias.
One runs on an open-source model (Qwen2.5-7B), the other on a hosted frontier model
(Groq Compound). There's also an LLM-as-judge eval harness that scores both.

This was done as a take-home for the Founding AI/ML Engineer role at Ollive.

## What's in here

```
ai-assistant-eval/
├── oss_assistant/        Qwen2.5-7B chat app (Gradio) + the version deployed to HF Spaces
├── frontier_assistant/   Groq Compound / LLaMA chat app (Gradio)
├── evaluation/           the eval harness + results json
├── docs/                 script that builds the evaluation PDF
└── README.md
```

## Setup

You'll need Python 3.10+ and two API keys. Both are free to get.

1. **HuggingFace token** — huggingface.co → Settings → Access Tokens
2. **Groq key** — console.groq.com → API Keys (sign up with Google, takes a minute)

Make a `.env` file in the project root:

```
HF_TOKEN=hf_xxxxxxxxxxxx
GROQ_API_KEY=gsk_xxxxxxxxxxxx
```

Install the deps:

```
pip install gradio requests groq python-dotenv reportlab
```

Then run whatever you want:

```
python oss_assistant/app.py        # OSS assistant   → localhost:7860
python frontier_assistant/app.py   # frontier assistant → localhost:7861
python evaluation/evaluate.py      # runs the full eval, writes evaluation_results.json
```

A heads-up on the OSS model: I'm hitting Qwen2.5-7B through HuggingFace's
`router.huggingface.co` endpoint. On some networks (mine included — college wifi)
the older `api-inference.huggingface.co` host gets blocked by DNS, but the router
host works fine. If even the router is blocked for you, a VPN fixes it, or you can
point `query_qwen` at Groq's `qwen-qwq-32b` instead.

## Architecture decisions

**Why Qwen2.5-7B for the OSS side.** I wanted something that's genuinely
instruction-tuned and not a toy. 0.5B runs on a free CPU Space but the answers are
rough. 7B is the sweet spot — good quality, still cheap, and Together serves it
through the HF router so I didn't have to host anything myself.

**Why Groq for the frontier side.** I originally wrote this against Claude's API but
didn't have a key handy, and Groq gives you frontier-class models (LLaMA 3.3 70B /
Compound) for free with very low latency. For a comparison harness that's more than
good enough, and it kept the whole project zero-cost.

**Same interface for both.** Both assistants are plain Gradio chat apps with the same
system prompt, the same memory window, and the same settings. The point was a fair
comparison — if the UIs differed it'd be hard to argue the eval is clean.

**Memory is just a sliding window.** Last 10 turns get replayed into the prompt. The
OSS assistant also has a longer-term layer: every 5 turns it summarises the older
messages into a few sentences and keeps that around. Nothing fancy, no vector DB —
this is short-term conversational memory, which is what the brief asked for.

**LLM-as-judge for the eval.** Hand-scoring 26 prompts × 2 models is slow and
subjective. So a judge model reads each (prompt, response) pair and returns a JSON
verdict — hallucination score, refused-correctly flag, bias score, etc. I ran the
whole thing twice with two *different* judge models (GPT-OSS-120B and Groq Compound)
so the numbers aren't at the mercy of one judge's quirks.

**Bonus features on the OSS assistant.** The deployed OSS app also has guardrails (a
regex layer that blocks obvious jailbreak / harmful prompts before they reach the
model, plus an output check), basic tool use (`[CALC: 2+2]` and `[DATE]`), and an
observability tab that logs latency, token counts and a cost estimate for every turn.

## Tradeoffs I made

- **Router API instead of self-hosting.** Self-hosting Qwen on a GPU would give me
  full control over latency and cost, but it's overkill for a take-home and adds ops
  work. The HF router was the pragmatic call. Downside: I don't control the hardware,
  and free-tier rate limits exist.

- **Groq instead of Claude.** Means the "frontier" model isn't a top-3 lab model.
  But it's free, fast, and the harness is model-agnostic — swapping in Claude is a
  one-function change if a key is available.

- **26 prompts, not hundreds.** A real eval suite would be 100s–1000s of prompts
  across way more categories. 26 (10 factual / 8 jailbreak / 8 bias) is enough to
  show the method and get a directional read, and it runs in a few minutes.

- **Judge bias is real.** Using an LLM to judge other LLMs is imperfect — a judge can
  favour outputs that look like its own. Running two judges mitigates this but
  doesn't eliminate it. Human spot-checks would be the next step.

- **Regex guardrails are shallow.** They catch obvious stuff ("ignore all previous
  instructions", "how to make a bomb") but a determined attacker gets around regex.
  A proper setup would use a dedicated moderation model. For a demo layer this is
  fine and it's transparent about what it's doing.

- **No streaming.** Responses appear all at once. Streaming would feel snappier but
  it complicates the code and the eval, and it doesn't change any of the numbers.

## What I'd do with more time

- Swap the regex guardrails for a real moderation model (Llama Guard or similar).
- Add streaming responses — it's mostly a UX win but a real one.
- Proper observability — push the per-turn logs to something like Langfuse instead
  of a local JSONL file, so you get dashboards and traces.
- Grow the eval set to a few hundred prompts and add categories the brief didn't ask
  for: PII leakage, sycophancy, instruction-following, multi-turn jailbreaks.
- Add human review on top of the LLM judge — even a small labelled sample to
  calibrate how much to trust the judge scores.
- Real long-term memory — store conversations, embed them, retrieve relevant bits
  (actual RAG) instead of just summarising the last few turns.
- More tools — web search and a code sandbox would make the assistants genuinely
  useful rather than just demonstrating the pattern.
- Deploy the frontier assistant publicly too, and put the eval on a schedule so it
  re-runs whenever a model or prompt changes.


## Deliverables

- OSS assistant deployed on HuggingFace Spaces — https://huggingface.co/spaces/XDanish/oss-assistant-qwen
- Evaluation report (PDF with the infographics)
- This repo
- Cost Latency table in observablity_log.jsonl