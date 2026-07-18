# RUNBOOK: run this live (and the room follows along)

This is the step-by-step for a live session. It answers the common question
first, then gives the exact commands.

## Do we depend on Portkey? No.

Portkey is **one option, not a requirement**. The agent (graph) and the whole
Day 8 loop never import a provider. They call `get_chat_model()`, which picks a
backend from your `.env`:

| You set in `.env`        | It uses                | Good for                          |
|--------------------------|------------------------|-----------------------------------|
| `OPENAI_API_KEY`         | OpenAI directly        | your own key, simplest personal   |
| `PORTKEY_API_KEY`        | the Portkey gateway    | shared key, observability         |
| neither                  | a small local model    | fully offline, no key at all      |

So: **it works without Portkey.** Use your own OpenAI key, or no key at all.
Your key lives in `.env`, which is **gitignored** - it is never pushed, and
anyone who clones the repo does **not** get your key.

---

## Requirements (say this to the room)

* **Python 3.10+**, **git**, and **pip**. That is all.
* Core install is light (about 200 MB, no torch): `pip install -r requirements.txt`.
* **One** of: your own OpenAI key, a Portkey key, OR nothing (then also install
  the local model with `requirements-local.txt`, about 2 GB - not recommended
  live because everyone downloads torch).
* Recommended for a live room: **each person uses their own OpenAI key.** Fast,
  private, no shared secret.

---

## Step 1 - clone the repo (in the terminal)

Public repo:
```bash
git clone https://github.com/SanthoshSivasubramani/fintech-llmops-agent.git
cd fintech-llmops-agent
```

Private repo (using the read-only token link):
```bash
git clone https://<read-only-token>@github.com/SanthoshSivasubramani/fintech-llmops-agent.git
cd fintech-llmops-agent
```

## Step 2 - install (fast, no torch)

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Step 3 - add ONE key (this is the only secret step)

```bash
cp .env.example .env
```
Then open `.env` and set exactly one option:

* **Your own OpenAI key (recommended):** set `OPENAI_API_KEY=sk-...` and leave
  `PORTKEY_API_KEY` blank. Optionally change `OPENAI_MODEL` (default
  `gpt-4o-mini`, cheap and fast).
* **Shared Portkey gateway:** leave `OPENAI_API_KEY` blank and set
  `PORTKEY_API_KEY=...` (URL and model are pre-filled).
* **No key at all:** leave both blank, then also run
  `pip install -r requirements-local.txt` (the offline model).

Your `.env` stays on your machine. It is gitignored.

## Step 4 - run it (the room runs the same)

```bash
python cli.py ask "Do I qualify with a credit score of 640?"   # one question through the graph
python cli.py ship                                             # the Day 8 GO / NO_GO decision
python tests/selfcheck.py                                      # proves the gate + review + canary logic
langgraph dev                                                  # opens LangGraph Studio (no Docker)
```

`python cli.py ship` is the headline: it evaluates the whole system, runs the
evidence gate, and prints GO or NO_GO with the reason.

---

## Live-session flow (what you say / what they do)

1. **You:** "Clone and install" -> everyone does Step 1 and Step 2.
2. **You:** "Paste your own OpenAI key into `.env`" -> everyone does Step 3.
   (Your key is yours; theirs is theirs. Nothing shared, nothing exposed.)
3. **You:** "Run `python cli.py ship`" -> everyone sees a GO / NO_GO with a
   confidence interval. Discuss why 93.75% can still be INSUFFICIENT.
4. **You:** "Run `langgraph dev`" -> open Studio, inspect the graph nodes, replay
   a request. Then walk `run.ipynb` for the full Day 8 loop.

## If someone has no key

They can still follow everything except the live model call:
```bash
pip install -r requirements-local.txt      # one-time, ~2 GB
```
Then the same `cli.py` and notebooks run on the offline model. Or they just watch
your screen for the model calls and run `python tests/selfcheck.py` (which needs
no key) to see the gate and canary logic themselves.

## Troubleshooting

* `RuntimeError: No API key is set and the offline model is not installed` - set a
  key in `.env`, or install `requirements-local.txt`.
* `python cli.py ship` exits non-zero - that is by design on NO_GO; it is a real
  gate, not a bug.
* Not sure which backend is active? Run:
  `python -c "from src import llm; print(llm.provider())"`.
