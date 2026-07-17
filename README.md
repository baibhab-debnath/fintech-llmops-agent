# fintech-flagship — a loan-support agent you can actually ship

A production-shaped AI system, not a notebook. It is a **LangGraph** agent
(routing, retrieval, guardrails, human-in-the-loop) whose every model call goes
through a **provider-agnostic gateway (Portkey)** — wrapped in the part that
decides whether it goes live: an **evidence gate, a canary test, a drift
monitor, and a release bundle**.

Clone it, run it on a laptop with no keys and no Docker, then point it at your
gateway by editing one file.

```bash
git clone <this-repo> && cd fintech-flagship
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # leave PORTKEY_API_KEY blank to run keyless

python cli.py ask "Do I qualify with a credit score of 640?"
python cli.py ship            # evaluate -> gate -> GO / NO_GO
langgraph dev                 # inspect & replay the graph in Studio (no Docker)
```

---

## The bigger problem this repo is about

An agent that answers correctly *on your desk* is not the same thing as an agent
that is *safe to put in front of customers*. The gap between those two is where
real systems fail — and it is exactly what Days 6 and 7 do **not** cover.

* **Day 6** gave you the agent shape: routing, retrieval (RAG), guardrails.
* **Day 7** gave you the model: fine-tuning / adaptation for the task.
* **Day 8 — this repo — is the decision:** *has this system earned the right to
  ship, and how do we keep it honest once it's live?*

Getting that wrong is the expensive kind of wrong: a model that looks great on
five demo questions, ships, and quietly starts declining good applicants. This
repo makes the decision **evidence-based** instead of vibes-based, and does it
with the tools a real team would use.

---

## What sits where

| Layer | File | Day | Role |
|---|---|---|---|
| Gateway | `src/llm.py` | — | Every model & embedding call. Portkey when a key is set; small local model when not. No vendor SDK anywhere else. |
| Agent (graph) | `src/graph.py` | 6 + 7 | `guard_in → route → retrieve → generate → guard_out → (review)`. This is the runtime that ships. |
| **Production loop** | `src/ops.py` | **8** | **evaluate → evidence gate → canary → drift → release bundle. The weight of this repo.** |
| Data | `data/eval_cases.json` | 8 | Labelled cases the gate grades the *whole system* on. |
| Entry points | `cli.py`, `run.ipynb`, `langgraph.json` | — | Terminal, notebook, and LangGraph Studio. |

Days 6 and 7 appear only as *nodes the system needs* — they are not re-taught.
The reading and the exercises are in Day 8: the gate, the canary, and drift.

---

## Why each Day 8 choice is the correct one (not a shortcut)

* **The gate uses a Wilson confidence interval, not an average.** A model that
  is 100% correct on 5 questions has a *lower confidence bound* near 50%. The
  gate ships on the **lower bound**, so "perfect on a handful" correctly
  becomes `INSUFFICIENT_EVIDENCE`, never `SHIP`.
* **The canary uses McNemar's exact test.** Comparing a candidate to the live
  model is a *paired* yes/no comparison; McNemar is the right test, and only the
  cases where they *disagree* carry information. We promote only when the
  candidate wins the disagreements **and** the result is significant.
* **Drift uses a CUSUM detector.** A daily accuracy average hides slow decay;
  CUSUM sums small daily dips and alarms *before* the metric visibly craters.
* **The release bundle refuses to say GO** unless the gate says `SHIP` and (if
  run) the canary says `PROMOTE`. The artifact is the thing you hand to whoever
  signs off.

---

## The graph

```
        ┌──────────┐   ┌───────┐   ┌──────────┐   ┌──────────┐   ┌───────────┐
START → │ guard_in │ → │ route │ → │ retrieve │ → │ generate │ → │ guard_out │ → END
        └──────────┘   └───────┘   └──────────┘   └──────────┘   └─────┬─────┘
         injection /    intent      policy RAG      model via          │ low confidence /
         scope screen   classify    grounding       the gateway        │ PII / over-promise
                                                                        ▼
                                                                   ┌────────┐
                                                                   │ review │ → END
                                                                   └────────┘
                                                                   human-in-the-loop
```

`python cli.py serve` prints the no-Docker way to open this in LangGraph Studio.

---

## Observe it (LangSmith) — optional

Every node, its latency, token count and inputs/outputs can be traced. Add a key
to `.env`:

```
LANGSMITH_API_KEY=<your langsmith key>
LANGCHAIN_PROJECT=fintech-llmops-agent
```

Tracing then switches on automatically (no code change) and each run appears at
**smith.langchain.com**. Without a key, everything still runs — you just don't
get the cloud traces. `langgraph dev` also gives you a local Studio view either way.

---

## Point it at your gateway

`.env.example` already carries known-good gateway defaults, so normally you only
paste your key:

```
PORTKEY_API_KEY=<your gateway key>     # <-- the only line you must fill
PORTKEY_BASE_URL=https://beats.beegrep.com/v1
LLM_MODEL=@aws-stage-acc/global.anthropic.claude-haiku-4-5-20251001-v1:0
EMBED_MODEL=@aws-stage-acc/amazon.titan-embed-text-v2:0
```

Leave `PORTKEY_API_KEY` blank and the same pipeline runs on a small local model.
Nothing else changes — `src/graph.py` and `src/ops.py` never mention a provider.
That indirection is the point: the gateway gives you observability, fallback and
no lock-in, and the app stays portable.
