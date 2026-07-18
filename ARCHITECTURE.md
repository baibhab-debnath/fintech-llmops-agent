# Architecture: how fintech-llmops-agent is built

This document is the map. It explains what the project is, why it exists, and
how every file fits together, so you can read the code with the whole picture in
your head. Pair it with `companion.html` (the concepts) and `run.ipynb` (the
live walkthrough).

---

## 1. What this project is

A loan-support agent, built the way a real team would ship one:

* it is an **agent as a graph** (LangGraph): routing, retrieval, guardrails, and
  a human-review escalation, each a named node you can inspect and replay;
* every model call goes through a **provider-agnostic gateway** (Portkey), so
  the code never imports a vendor SDK and you get observability and fallback;
* it is wrapped in a **Day 8 production loop**: evaluate, gate, canary, drift,
  release. That loop is the substance of the repo.

It runs on a laptop with **no keys and no Docker** (a small local model is the
fallback), and points at your gateway by editing one file.

## 2. Why it exists (the bigger problem)

An agent that answers correctly on your desk is not the same thing as an agent
that is safe to put in front of customers. Days 6 and 7 of the course get you
the agent (routing, RAG, guardrails) and the model (fine-tuning). Neither
answers the question this repo is about:

> Has this system earned the right to ship, and how do we keep it honest once it
> is live?

Getting that wrong is the expensive kind of wrong: a model that looks great on
five demo questions, ships, and quietly starts declining good applicants. This
repo makes the decision evidence-based, with the statistical tools a real team
uses.

## 3. How it fits together (the two layers)

```
   REQUEST
      |
      v
+-------------------------------------------------------------+
|  THE AGENT  (src/graph.py, a LangGraph StateGraph)          |
|                                                             |
|  guard_in -> route -> retrieve -> generate -> guard_out     |
|   screen     pick     policy      model via    screen out;  |
|   input      intent   RAG         gateway      escalate?    |
|                                                    |        |
|                                              (low conf /    |
|                                               PII / over-   |
|                                               promise)      |
|                                                    v        |
|                                                 review       |
+-------------------------------------------------------------+
      |                              ^
      | every model call            | asks for a chat model / embedder
      v                              |
+-------------------------------------------------------------+
|  THE GATEWAY  (src/llm.py)                                  |
|  Portkey when a key is set; small local model when not.     |
|  No vendor SDK lives anywhere else.                         |
+-------------------------------------------------------------+

   The same graph object is then graded and governed by:

+-------------------------------------------------------------+
|  THE DAY 8 LOOP  (src/ops.py)                               |
|  evaluate -> evidence gate -> canary -> drift -> release    |
+-------------------------------------------------------------+
```

The agent is Days 6 and 7 folded in as nodes. Day 8 is `ops.py`, and it is where
the weight of the repo sits.

---

## 4. Every file, and what it does

### Runtime code (`src/`)

**`src/llm.py` - the gateway layer.** The one place any model or embedding call
happens. Key parts:

* `provider()` - reads `.env` and returns 'portkey', 'openai', or 'local'
  (Portkey if its key is set, else OpenAI if its key is set, else local). Portkey
  is optional; the app is not tied to any one provider.
* `gateway_active()` - true when `PORTKEY_API_KEY` is set.
* `get_chat_model()` - one of three backends per `provider()`: the Portkey
  gateway (`ChatOpenAI` at the Portkey base URL, `x-portkey-api-key` header, dummy
  OpenAI key; `_clean_transport` strips `x-stainless-*` headers), OpenAI directly
  (your own key), or `_LocalChat` (a small offline model; raises a clear error if
  its extra deps are not installed).
* `get_embedder()` - the matching backend: gateway embeddings, OpenAI embeddings,
  or local MiniLM.
* `_maybe_enable_tracing()` - if a LangSmith key is present, turns on tracing so
  every run shows up at smith.langchain.com. No-op without a key.
* `_embed_model_slug()` - reads `EMBED_MODEL`, or `EMBEDDING_MODEL` as an alias.

**`src/graph.py` - the agent, as a graph.** Defines `AgentState` (the dict that
flows through), a small in-repo policy corpus (`_POLICY`) so retrieval is real
without external services, and the nodes:

* `guard_in` - screens the request for prompt-injection and out-of-scope asks.
* `route` - classifies intent (eligibility / documents / repayment / rejection).
* `retrieve` - grounds the answer in the matching policy text (RAG).
* `generate` - the model call, via the gateway, grounded on the retrieved policy.
  Refuses safely if the input was flagged. Computes a grounding-based confidence.
* `guard_out` - screens the response for a PII-like number and over-promising,
  and decides `needs_human` (low confidence, PII, or over-promise).
* `review` - the human-in-the-loop escalation node; annotates the answer.

`build_graph()` wires the edges, including a conditional edge after `guard_out`
that routes to `review` only when escalation is needed. `graph` is the compiled
object `langgraph.json` points at; `answer(q)` is a one-shot convenience.

**`src/ops.py` - the Day 8 production loop.** The heart of the repo:

* `evaluate(run_fn, cases)` - runs the whole graph over labelled cases and
  returns accuracy, escalations, per-intent scores, failures, and per-case
  outcomes.
* `wilson_interval(successes, n)` - the 95% Wilson score interval, robust at
  small n (unlike the normal approximation).
* `evidence_gate(ev, bar, min_n)` - three verdicts: **SHIP** (lower bound >=
  bar), **NO_SHIP** (upper bound < bar, proven below), **INSUFFICIENT_EVIDENCE**
  (too few samples, or the interval straddles the bar). This is why 93.75% on 32
  cases is INSUFFICIENT, not SHIP.
* `mcnemar_exact(b, c)` - the exact McNemar p-value for a paired yes/no
  comparison; only the discordant pairs carry information.
* `canary(incumbent_fn, candidate_fn, cases)` - promotes a candidate only if it
  wins the discordant pairs overall, the win is significant, AND no single intent
  class regresses past `regress_limit`. Per-class attribution catches an overall
  win that hides a wrecked class.
* `cusum_drift(daily_scores, target)` - a one-sided CUSUM detector that alarms on
  slow decay before a daily average would show it.
* `release_bundle(...)` / `render_bundle(...)` - assembles the GO / NO_GO
  artifact (GO only if the gate says SHIP and the canary, if run, says PROMOTE).

**`src/__init__.py`** - marks `src` as a package.

### Data and tests

**`data/eval_cases.json`** - 32 labelled cases (question, expected substring,
intent) the gate grades the whole system on. 32 is enough n for the gate to give
a real verdict.

**`tests/selfcheck.py`** - deterministic self-checks with stub models (no model,
gateway, or torch needed). Covers the human-review node (low-confidence and
over-promise), all three gate verdicts, and the canary HOLD-on-regression. Run
`python tests/selfcheck.py`; it exits 0 when all pass.

### Entry points and config

**`cli.py`** - the terminal entry point: `ask "..."` (one question through the
graph), `ship` (evaluate -> gate -> release bundle, exits non-zero on NO_GO),
`serve` (prints the no-Docker `langgraph dev` instructions).

**`langgraph.json`** - registers the graph (`./src/graph.py:graph` as assistant
`agent`) and the `.env` file, so `langgraph dev` can serve and Studio can
inspect it.

**`run.ipynb`** - the driven walkthrough: run the graph, then the full Day 8 loop
(evaluate, three-verdict gate with canonical examples, per-class canary, drift,
release bundle), with food-for-thought questions.

**`build_along.ipynb`** - the same skeleton with the Day 8 functions left as
`TODO` stubs for learners to implement, then check against the reference.

**`companion.html`** - the concepts explainer: the bigger problem, an SVG
architecture figure, why each Day 8 choice is correct, and the food-for-thought
prompts. Self-contained, opens in any browser.

**`requirements.txt`** - core, light (no torch): langgraph + langchain(-openai) +
httpx for the agent, langgraph-cli and langsmith for serving and tracing, jupyter.

**`requirements-local.txt`** - optional heavy extras (torch, transformers,
sentence-transformers), needed only for the fully offline local backend.

**`.env.example`** - copy to `.env`. Carries known-good gateway defaults (URL and
model slugs), so you normally only paste `PORTKEY_API_KEY`. Blank key means the
local fallback runs.

**`.gitignore`** - keeps `.env`, caches, and `.langgraph_api/` out of git.

**`README.md`** - the front door: quickstart, the bigger problem, the file map,
why each Day 8 choice is correct, the graph, and how to choose a backend.

**`RUNBOOK.md`** - step-by-step for running this live: clone, install, key, run,
and what to say to a room following along. Explains the three backends.

**`ARCHITECTURE.md`** - this file.

---

## 5. Two data flows to hold in your head

**Request flow (one question):**
```
answer(q) -> graph.invoke -> guard_in -> route -> retrieve -> generate
          -> guard_out -> (review if needs_human) -> final state
```

**Release flow (should it ship):**
```
evaluate(graph over cases) -> evidence_gate (Wilson, 3 verdicts)
                           -> canary (McNemar + per-class regression)
                           -> release_bundle -> GO / NO_GO
   drift monitoring (CUSUM) runs continuously once it is live
```

---

## 6. How to run it

```bash
pip install -r requirements.txt
cp .env.example .env          # set OPENAI_API_KEY, or PORTKEY_API_KEY, or neither
python cli.py ask "Do I qualify with a credit score of 640?"
python cli.py ship            # the Day 8 GO / NO_GO decision
python tests/selfcheck.py     # prove the review + gate + canary logic
langgraph dev                 # LangGraph Studio, no Docker
```

## 7. How it was tested

* `tests/selfcheck.py`: 13 checks, all pass (review node fires on low confidence
  and on over-promise; the three gate verdicts; the canary HOLDs on a per-class
  regression despite an overall win).
* `run.ipynb`: executed end-to-end with the local model, zero error cells; the
  gate, canary, drift, and release-bundle outputs are all coherent.
* `langgraph dev`: the graph loads and serves (health endpoint returns ok; the
  graph registers as assistant `agent`).
* The Portkey gateway path is confirmed reachable (a probe with an invalid key
  returns the gateway's own auth error, which proves endpoint, model slug, and
  header-auth are correct; a valid key is all that is needed).
* Every shipped file is pure ASCII, with no author or secret leaks.
