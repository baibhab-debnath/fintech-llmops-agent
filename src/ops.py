"""
Day 8 -- the production loop. This is the heart of the repo.

Days 6 and 7 got you an agent that *works on your desk*. This file is about the
question that actually decides whether it ships: "works on your desk" is not
"safe to put in front of customers". The loop is:

    evaluate  ->  gate (with statistics, not vibes)  ->  canary vs incumbent
              ->  serve  ->  watch for drift  ->  release bundle (GO / NO-GO)

Every function here runs the *graph* from graph.py -- we never grade a model in
isolation, we grade the whole system the customer would hit.

Nothing here is a toy: the gate uses a Wilson confidence interval (not a raw
average), the canary uses McNemar's exact test (the correct test for paired
yes/no comparisons), drift uses a CUSUM detector (catches slow decay a daily
average hides), and the release step refuses to emit GO unless the evidence
clears the bar.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
#  1. Evaluate the system on labelled cases
# --------------------------------------------------------------------------- #
@dataclass
class EvalResult:
    n: int
    correct: int
    accuracy: float
    escalations: int
    per_intent: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # intent -> (correct, total)
    failures: List[dict] = field(default_factory=list)


def evaluate(run_fn: Callable[[str], dict], cases: List[dict]) -> EvalResult:
    """
    cases: [{"question": str, "expect": str (substring that must appear),
             "intent": str (optional)}]
    run_fn: something like graph.invoke's wrapper -> returns state dict.
    """
    correct = 0
    escalations = 0
    per_intent: Dict[str, List[int]] = {}
    failures: List[dict] = []

    for c in cases:
        state = run_fn(c["question"])
        ans = (state.get("answer") or "").lower()
        ok = c["expect"].lower() in ans
        correct += int(ok)
        escalations += int(bool(state.get("needs_human")))

        intent = c.get("intent", state.get("intent", "?"))
        pi = per_intent.setdefault(intent, [0, 0])
        pi[0] += int(ok)
        pi[1] += 1
        if not ok:
            failures.append({"question": c["question"], "expect": c["expect"], "got": state.get("answer", "")})

    n = len(cases)
    return EvalResult(
        n=n,
        correct=correct,
        accuracy=round(correct / n, 4) if n else 0.0,
        escalations=escalations,
        per_intent={k: (v[0], v[1]) for k, v in per_intent.items()},
        failures=failures,
    )


# --------------------------------------------------------------------------- #
#  2. The gate -- decide with a confidence interval, not a point estimate
# --------------------------------------------------------------------------- #
def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion. Robust at small n."""
    if n == 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (round(center - half, 4), round(center + half, 4))


@dataclass
class GateDecision:
    verdict: str  # "SHIP" | "NO_SHIP" | "INSUFFICIENT_EVIDENCE"
    lower: float
    upper: float
    bar: float
    reason: str


def evidence_gate(ev: EvalResult, bar: float = 0.80, min_n: int = 30) -> GateDecision:
    """
    SHIP only if the *lower* bound of the confidence interval clears the bar.
    That is the whole point: a 100%-on-5-cases model has a lower bound near 50%
    and must NOT ship. Small samples fail as INSUFFICIENT_EVIDENCE, not SHIP.
    """
    lo, hi = wilson_interval(ev.correct, ev.n)
    if ev.n < min_n:
        return GateDecision("INSUFFICIENT_EVIDENCE", lo, hi, bar,
                            f"n={ev.n} < min_n={min_n}: not enough evidence to decide")
    if lo >= bar:
        return GateDecision("SHIP", lo, hi, bar,
                            f"lower bound {lo} >= bar {bar}")
    return GateDecision("NO_SHIP", lo, hi, bar,
                        f"lower bound {lo} < bar {bar}: accuracy not proven above the bar")


# --------------------------------------------------------------------------- #
#  3. Canary -- is the candidate actually better than what's live?
# --------------------------------------------------------------------------- #
def mcnemar_exact(b: int, c: int) -> float:
    """
    Exact McNemar p-value for paired binary outcomes.
    b = cases the incumbent got right but the candidate got wrong.
    c = cases the candidate got right but the incumbent got wrong.
    Only the discordant pairs carry information. Two-sided exact binomial.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided: 2 * P(X <= k) under Binomial(n, 0.5), capped at 1
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2 * cdf), 4)


@dataclass
class CanaryResult:
    incumbent_acc: float
    candidate_acc: float
    b: int  # incumbent right, candidate wrong
    c: int  # candidate right, incumbent wrong
    p_value: float
    verdict: str  # "PROMOTE" | "HOLD"


def canary(incumbent_fn, candidate_fn, cases: List[dict], alpha: float = 0.05) -> CanaryResult:
    inc_right = cand_right = b = c = 0
    for case in cases:
        i_ok = case["expect"].lower() in (incumbent_fn(case["question"]).get("answer") or "").lower()
        k_ok = case["expect"].lower() in (candidate_fn(case["question"]).get("answer") or "").lower()
        inc_right += int(i_ok)
        cand_right += int(k_ok)
        if i_ok and not k_ok:
            b += 1
        elif k_ok and not i_ok:
            c += 1
    p = mcnemar_exact(b, c)
    n = len(cases) or 1
    # Promote only if the candidate wins the discordant pairs AND it is significant.
    verdict = "PROMOTE" if (c > b and p < alpha) else "HOLD"
    return CanaryResult(round(inc_right / n, 4), round(cand_right / n, 4), b, c, p, verdict)


# --------------------------------------------------------------------------- #
#  4. Drift -- catch slow decay a daily average would hide
# --------------------------------------------------------------------------- #
def cusum_drift(daily_scores: List[float], target: float, k: float = 0.005,
                h: float = 0.05) -> Optional[int]:
    """
    One-sided lower CUSUM. Returns the index of the day an alarm fires, or None.
    Accumulates downward deviations from target; small daily dips that would each
    look like noise sum into an alarm before the metric visibly craters.
    """
    s = 0.0
    for i, x in enumerate(daily_scores):
        s = max(0.0, s + (target - x - k))
        if s > h:
            return i
    return None


# --------------------------------------------------------------------------- #
#  5. Release bundle -- the artifact you actually hand to whoever signs off
# --------------------------------------------------------------------------- #
def release_bundle(ev: EvalResult, gate: GateDecision,
                   canary_res: Optional[CanaryResult] = None,
                   model_ref: str = "candidate") -> dict:
    go = gate.verdict == "SHIP" and (canary_res is None or canary_res.verdict == "PROMOTE")
    bundle = {
        "decision": "GO" if go else "NO_GO",
        "model": model_ref,
        "evaluation": {
            "n": ev.n,
            "accuracy": ev.accuracy,
            "escalations": ev.escalations,
            "per_intent": ev.per_intent,
        },
        "gate": {
            "verdict": gate.verdict,
            "ci_lower": gate.lower,
            "ci_upper": gate.upper,
            "bar": gate.bar,
            "reason": gate.reason,
        },
        "canary": None if canary_res is None else {
            "incumbent_acc": canary_res.incumbent_acc,
            "candidate_acc": canary_res.candidate_acc,
            "p_value": canary_res.p_value,
            "verdict": canary_res.verdict,
        },
        "open_failures": ev.failures[:5],
    }
    return bundle


def render_bundle(bundle: dict) -> str:
    return json.dumps(bundle, indent=2)
