"""
Self-checks for the Day 8 loop and the graph's escalation path.

No model, no gateway, no torch: every check uses a deterministic stub, so it runs
anywhere and proves the LOGIC, including paths the driven notebook cannot force
(the human-review node) and the situations that must NOT ship.

Run:  python tests/selfcheck.py     (exit 0 = all pass)
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.graph as g          # noqa: E402
from src import ops            # noqa: E402


def _stub(answer_text):
    """A get_chat_model replacement that always returns answer_text."""
    class _M:
        content = answer_text

    class _Model:
        def invoke(self, messages):
            return _M()

    return lambda temperature=0.0: _Model()


PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    tag = "PASS" if cond else "FAIL"
    print(f"  {tag}  {name}" + (f"   ({detail})" if detail else ""))


# --------------------------------------------------------------------------- #
#  The human-review node -- the path the driven notebook cannot force
# --------------------------------------------------------------------------- #
def test_review_fires_on_low_confidence():
    g.get_chat_model = _stub("I am not certain and cannot say.")  # almost no policy words
    s = g.answer("What is the minimum credit score?")
    check("review: low grounding sets needs_human", s.get("needs_human") is True,
          f"confidence={s.get('confidence')}")
    check("review: review node ran (answer flagged)",
          "[flagged for human review]" in (s.get("answer") or ""))


def test_review_fires_on_over_promise():
    g.get_chat_model = _stub("Your loan is guaranteed approved with a minimum credit score of 650.")
    s = g.answer("Will I be approved?")
    check("review: over-promise is flagged", "over_promise" in s.get("flags", []))
    check("review: over-promise escalates to human", s.get("needs_human") is True)


def test_review_skipped_when_confident():
    g.get_chat_model = _stub(
        "Based on policy: the minimum credit score is 650, minimum income 15000, age 21 to 58."
    )
    s = g.answer("What is the minimum credit score?")
    check("review: confident, grounded answer does NOT escalate",
          not s.get("needs_human"), f"confidence={s.get('confidence')}")


# --------------------------------------------------------------------------- #
#  The gate -- all three verdicts
# --------------------------------------------------------------------------- #
def _ev(correct, n):
    return ops.EvalResult(n=n, correct=correct, accuracy=correct / n, escalations=0)


def test_gate_three_verdicts():
    v_small = ops.evidence_gate(_ev(5, 5))
    v_straddle = ops.evidence_gate(_ev(30, 32))
    v_below = ops.evidence_gate(_ev(16, 32))
    v_ship = ops.evidence_gate(_ev(32, 32))
    check("gate: 5/5 -> INSUFFICIENT (small n)", v_small.verdict == "INSUFFICIENT_EVIDENCE",
          v_small.reason)
    check("gate: 30/32 -> INSUFFICIENT (straddles bar)", v_straddle.verdict == "INSUFFICIENT_EVIDENCE",
          f"CI [{v_straddle.lower}, {v_straddle.upper}]")
    check("gate: 16/32 -> NO_SHIP (proven below)", v_below.verdict == "NO_SHIP",
          f"CI [{v_below.lower}, {v_below.upper}]")
    check("gate: 32/32 -> SHIP", v_ship.verdict == "SHIP",
          f"CI [{v_ship.lower}, {v_ship.upper}]")


# --------------------------------------------------------------------------- #
#  The canary -- an overall win that hides a wrecked class must HOLD
# --------------------------------------------------------------------------- #
def _by_question(right_map):
    """right_map: {question: bool}. Returns a fn giving 'MATCH' when right else ''."""
    return lambda q: {"answer": "MATCH" if right_map.get(q) else ""}


def test_canary_holds_on_per_class_regression():
    cases, inc, cand = [], {}, {}
    # 12 'documents' cases: incumbent wrong, candidate fixes them (overall win)
    for i in range(12):
        q = f"doc-{i}"
        cases.append({"question": q, "expect": "MATCH", "intent": "documents"})
        inc[q], cand[q] = False, True
    # 2 'repayment' cases: incumbent right, candidate breaks them (a regressed class)
    for i in range(2):
        q = f"rep-{i}"
        cases.append({"question": q, "expect": "MATCH", "intent": "repayment"})
        inc[q], cand[q] = True, False

    r = ops.canary(_by_question(inc), _by_question(cand), cases, regress_limit=1)
    # The overall stats WOULD promote (candidate wins, significant)...
    check("canary: overall would have promoted (c>b, p<0.05)",
          r.c > r.b and r.p_value < 0.05, f"c={r.c} b={r.b} p={r.p_value}")
    # ...but the per-class rule catches the wrecked class and HOLDs.
    check("canary: HOLD despite overall win", r.verdict == "HOLD", r.reason)
    check("canary: repayment flagged as regressed", "repayment" in r.regressed, str(r.regressed))


def test_canary_promotes_clean_improvement():
    cases, inc, cand = [], {}, {}
    for i in range(12):
        q = f"mix-{i}"
        cases.append({"question": q, "expect": "MATCH", "intent": ["documents", "repayment"][i % 2]})
        inc[q], cand[q] = False, True  # candidate fixes all, breaks none
    r = ops.canary(_by_question(inc), _by_question(cand), cases, regress_limit=1)
    check("canary: clean win -> PROMOTE", r.verdict == "PROMOTE", r.reason)


def main():
    print("Day 8 self-checks (deterministic stubs, no model needed)\n")
    for t in (
        test_review_fires_on_low_confidence,
        test_review_fires_on_over_promise,
        test_review_skipped_when_confident,
        test_gate_three_verdicts,
        test_canary_holds_on_per_class_regression,
        test_canary_promotes_clean_improvement,
    ):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
