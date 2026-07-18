# fintech-flagship: a loan-support agent you can actually ship

A production-shaped AI system, not a notebook. It is a **LangGraph** agent
(routing, retrieval, guardrails, human-in-the-loop) whose every model call goes
through a **provider-agnostic gateway (Portkey)**, wrapped in the part that
decides whether it goes live: an **evidence gate, a canary test, a drift
monitor, and a release bundle**.

Clone it, run it on a laptop with no keys and no Docker, then point it at your
gateway by editing one file.

```bash
git clone https://github.com/SanthoshSivasubramani/fintech-llmops-agent.git
cd fintech-llmops-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # set OPENAI_API_KEY, or PORTKEY_API_KEY, or neither

python cli.py ask "Do I qualify with a credit score of 640?"
python cli.py ship            # evaluate, gate, GO / NO_GO
python tests/selfcheck.py     # prove the gate + review + canary logic
langgraph dev                 # inspect and replay the graph in Studio (no Docker)
```

> Expected: with no key (the small local model) or a weak model, `cli.py ship`
> prints **NO_GO** (often INSUFFICIENT_EVIDENCE) and exits non-zero. That is the
> gate doing its job, not a broken install. A strong model clears it.

---

## The bigger problem this repo is about

An agent that answers correctly *on your desk* is not the same thing as an agent
that is *safe to put in front of customers*. The gap between those two is where
real systems fail, and it is exactly what Days 6 and 7 do **not** cover.

* **Day 6** gave you the agent shape: routing, retrieval (RAG), guardrails.
* **Day 7** gave you the model: fine-tuning / adaptation for the task.
* **Day 8, this repo, is the decision:** *has this system earned the right to
  ship, and how do we keep it honest once it is live?*

Getting that wrong is the expensive kind of wrong: a model that looks great on
five demo questions, ships, and quietly starts declining good applicants. This
repo makes the decision **evidence-based** instead of vibes-based, and does it
with the tools a real team would use.

---

## What sits where

| Layer | File | Day | Role |
|---|---|---|---|
| Gateway | `src/llm.py` | - | Every model and embedding call. Portkey when a key is set; small local model when not. No vendor SDK anywhere else. |
| Agent (graph) | `src/graph.py` | 6 + 7 | `guard_in, route, retrieve, generate, guard_out, (review)`. This is the runtime that ships. |
| **Production loop** | `src/ops.py` | **8** | **evaluate, evidence gate, canary, drift, release bundle. The weight of this repo.** |
| Data | `data/eval_cases.json` | 8 | Labelled cases the gate grades the *whole system* on. |
| Tests | `tests/selfcheck.py` | 8 | Proves the escalation, gate, and canary logic with no model needed. |
| Entry points | `cli.py`, `run.ipynb`, `langgraph.json` | - | Terminal, notebook, and LangGraph Studio. |

Days 6 and 7 appear only as *nodes the system needs*, they are not re-taught.
The reading and the exercises are in Day 8: the gate, the canary, and drift.

---

## Why each Day 8 choice is the correct one (not a shortcut)

* **The gate reads a Wilson interval and gives three verdicts, not two.** SHIP
  when the lower bound clears the bar (proven above); NO_SHIP when the upper
  bound is below the bar (proven below); INSUFFICIENT_EVIDENCE otherwise (too few
  samples, or the interval straddles the bar). This is why **30/32 = 93.75% is
  INSUFFICIENT, not SHIP**: its interval [0.7985, 0.9827] straddles a 0.80 bar.
  The answer to a straddle is "get more data", which is different from "no".
* **The canary uses McNemar's exact test AND per-class regression.** Candidate
  vs live is a *paired* yes/no comparison, so McNemar is the right test and only
  the disagreements carry information. But an overall win can hide a wrecked
  class, so we attribute regressions per intent and HOLD if any class regresses
  past the limit, even when the overall accuracy went up.
* **Drift uses a CUSUM detector.** A daily accuracy average hides slow decay;
  CUSUM sums small daily dips and alarms *before* the metric visibly craters.
* **The release bundle refuses to say GO** unless the gate says `SHIP` and (if
  run) the canary says `PROMOTE`. The artifact is the thing you hand to whoever
  signs off.

---

## The graph

```
START -> guard_in -> route -> retrieve -> generate -> guard_out -> END
         (injection/   (intent  (policy    (model via   |
          scope screen) route)   RAG)       gateway)    | low confidence,
                                                        | PII, or over-promise
                                                        v
                                                      review -> END
                                                      (human-in-the-loop)
```

`python cli.py serve` prints the no-Docker way to open this in LangGraph Studio.

---

## Observe it (LangSmith), optional

Every node, its latency, token count and inputs/outputs can be traced. Add a key
to `.env`:

```
LANGSMITH_API_KEY=<your langsmith key>
LANGCHAIN_PROJECT=fintech-llmops-agent
```

Tracing then switches on automatically (no code change) and each run appears at
**smith.langchain.com**. Without a key, everything still runs, you just do not
get the cloud traces. `langgraph dev` also gives you a local Studio view either way.

---

## Choose a backend (Portkey is optional)

The app picks a backend from `.env`, so you are not tied to any one provider:

| Set in `.env` | Backend | Notes |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI directly | simplest personal setup; light install |
| `PORTKEY_API_KEY` | Portkey gateway | shared key; observability, fallback, no lock-in |
| neither | local model | fully offline; also `pip install -r requirements-local.txt` |

Your key lives in `.env`, which is **gitignored**, so it is never pushed and
anyone who clones the repo never sees it. `src/graph.py` and `src/ops.py` never
mention a provider; only `src/llm.py` knows which backend is in use.

For a step-by-step live-session guide (clone, install, key, run, and what to say
to a room following along), see **`RUNBOOK.md`**.
