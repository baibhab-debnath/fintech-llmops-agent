"""
Run the whole Day 8 loop from the terminal:

    python cli.py ask "What is the minimum credit score?"
    python cli.py ship           # evaluate -> gate -> release bundle
    python cli.py serve          # print how to launch langgraph dev (no Docker)

The `ship` command is the point of the repo: it will NOT emit GO on thin
evidence, even if the model looks perfect on a handful of questions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.graph import graph  # noqa: E402
from src import ops  # noqa: E402


def _run(question: str) -> dict:
    return graph.invoke({"question": question, "flags": []})


def _load_cases() -> list:
    return json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))


def cmd_ask(question: str) -> None:
    state = _run(question)
    print(state.get("answer", ""))
    print(f"\n[intent={state.get('intent')} confidence={state.get('confidence')} "
          f"needs_human={state.get('needs_human')} flags={state.get('flags')}]")


def cmd_ship() -> None:
    cases = _load_cases()
    ev = ops.evaluate(_run, cases)
    gate = ops.evidence_gate(ev, bar=0.80, min_n=30)
    bundle = ops.release_bundle(ev, gate, model_ref="candidate")
    print(ops.render_bundle(bundle))
    sys.exit(0 if bundle["decision"] == "GO" else 1)


def cmd_serve() -> None:
    print("Local, no Docker:\n\n    pip install -r requirements.txt\n    langgraph dev\n\n"
          "Then open the printed Studio URL to inspect and replay the graph.")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "ask" and len(sys.argv) > 2:
        cmd_ask(" ".join(sys.argv[2:]))
    elif cmd == "ship":
        cmd_ship()
    elif cmd == "serve":
        cmd_serve()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
