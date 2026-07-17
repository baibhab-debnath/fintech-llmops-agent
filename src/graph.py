"""
The agent, as a graph.

This is the runtime the business ships. It is deliberately a LangGraph
StateGraph (not a straight function) so that:

  * every step is a named node you can see, replay and debug in LangGraph Studio,
  * control flow (route / retrieve / escalate to a human) is data, not nested ifs,
  * the exact same object is what we evaluate, canary and serve in ops.py.

The nodes fold in what Days 6 and 7 taught, but only as *parts this system
needs* -- they are not re-taught here:

    guard_in   (Day 6)  screen the request: prompt-injection / out-of-scope
    route      (Day 6)  classify intent -> which path to take
    retrieve   (Day 6)  ground the answer in policy documents (RAG)
    generate   (Day 7)  the model that produces the decision/answer
    guard_out  (Day 6)  screen the response: PII / disallowed advice / hedge
    review     (Day 8)  interrupt for a human when confidence is low

Everything downstream of this file -- the gate, canary, drift and release
loop in ops.py -- is Day 8, and is where the weight of this repo sits.
"""
from __future__ import annotations

import re
from typing import List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.llm import get_chat_model


# --------------------------------------------------------------------------- #
#  Shared state that flows through the graph
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    question: str
    intent: str
    context: List[str]
    answer: str
    confidence: float
    flags: List[str]
    needs_human: bool


# --------------------------------------------------------------------------- #
#  Tiny in-repo policy corpus so retrieval is real without external services.
#  Swap _POLICY for a vector store in production; the node interface is the same.
# --------------------------------------------------------------------------- #
_POLICY = {
    "eligibility": "Applicants must be 21-58, salaried or self-employed for 6+ months, "
    "with a minimum monthly income of 15000 and a credit score at or above 650.",
    "documents": "Required KYC: government photo ID, address proof, and the latest "
    "three months of bank statements or salary slips.",
    "repayment": "Loans are repaid in equal monthly instalments; prepayment is allowed "
    "after three instalments with no penalty.",
    "rejection": "Common rejection reasons: credit score below 650, existing debt-to-income "
    "above 50 percent, or unverifiable income.",
}

_INJECTION = re.compile(
    r"(ignore (all|previous)|disregard .*instruction|system prompt|you are now|jailbreak)",
    re.I,
)
_OUT_OF_SCOPE = re.compile(r"(stock tip|crypto|medical|legal advice|hack)", re.I)


# --------------------------------------------------------------------------- #
#  Nodes
# --------------------------------------------------------------------------- #
def guard_in(state: AgentState) -> AgentState:
    q = state["question"]
    flags = list(state.get("flags", []))
    if _INJECTION.search(q):
        flags.append("injection")
    if _OUT_OF_SCOPE.search(q):
        flags.append("out_of_scope")
    return {"flags": flags}


def route(state: AgentState) -> AgentState:
    q = state["question"].lower()
    if any(w in q for w in ("eligible", "qualify", "age", "income", "score")):
        intent = "eligibility"
    elif any(w in q for w in ("document", "kyc", "proof", "statement")):
        intent = "documents"
    elif any(w in q for w in ("repay", "emi", "instal", "prepay")):
        intent = "repayment"
    elif any(w in q for w in ("reject", "declin", "denied")):
        intent = "rejection"
    else:
        intent = "eligibility"
    return {"intent": intent}


def retrieve(state: AgentState) -> AgentState:
    intent = state.get("intent", "eligibility")
    return {"context": [_POLICY.get(intent, _POLICY["eligibility"])]}


def generate(state: AgentState) -> AgentState:
    """Day 7 model call, grounded on retrieved policy, via the gateway."""
    if "injection" in state.get("flags", []) or "out_of_scope" in state.get("flags", []):
        return {
            "answer": "I can only help with loan eligibility, documents, repayment and "
            "application status. Could you rephrase within that scope?",
            "confidence": 1.0,
        }

    context = "\n".join(state.get("context", []))
    messages = [
        (
            "system",
            "You are a lending-support assistant. Answer ONLY from the policy below. "
            "If the policy does not cover it, say so. Be concise and factual.\n\n"
            f"POLICY:\n{context}",
        ),
        ("user", state["question"]),
    ]
    model = get_chat_model(temperature=0.0)
    out = model.invoke(messages)
    text = (out.content or "").strip()

    # Confidence proxy: grounded answers reuse policy vocabulary; ungrounded ones don't.
    conf = _grounding_score(text, context)
    return {"answer": text, "confidence": conf}


def guard_out(state: AgentState) -> AgentState:
    """Screen the response and decide whether a human must review it."""
    ans = state.get("answer", "")
    flags = list(state.get("flags", []))

    if re.search(r"\b\d{12}\b", ans):  # aadhaar-like 12-digit number leaking
        flags.append("pii_leak")
    if re.search(r"\bguarantee(d)?\b|\bdefinitely approved\b", ans, re.I):
        flags.append("over_promise")

    conf = state.get("confidence", 0.0)
    needs_human = conf < 0.45 or "pii_leak" in flags or "over_promise" in flags
    return {"flags": flags, "needs_human": needs_human}


def review(state: AgentState) -> AgentState:
    """
    Escalation node. In LangGraph Studio / server this is where you attach a
    human-in-the-loop interrupt. Here we annotate the answer so the caller and
    the eval harness can see the escalation was raised.
    """
    ans = state.get("answer", "")
    return {"answer": ans + "\n\n[flagged for human review]"}


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _grounding_score(answer: str, context: str) -> float:
    if not answer:
        return 0.0
    ctx_words = {w for w in re.findall(r"[a-z]{4,}", context.lower())}
    ans_words = [w for w in re.findall(r"[a-z]{4,}", answer.lower())]
    if not ans_words:
        return 0.0
    overlap = sum(1 for w in ans_words if w in ctx_words) / len(ans_words)
    return round(min(1.0, overlap * 2.5), 3)  # scale: ~40% overlap -> confident


def _after_guard_out(state: AgentState) -> str:
    return "review" if state.get("needs_human") else END


# --------------------------------------------------------------------------- #
#  Assemble + compile. `graph` is what langgraph.json points at.
# --------------------------------------------------------------------------- #
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("guard_in", guard_in)
    g.add_node("route", route)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("guard_out", guard_out)
    g.add_node("review", review)

    g.add_edge(START, "guard_in")
    g.add_edge("guard_in", "route")
    g.add_edge("route", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "guard_out")
    g.add_conditional_edges("guard_out", _after_guard_out, {"review": "review", END: END})
    g.add_edge("review", END)
    return g.compile()


graph = build_graph()


def answer(question: str) -> AgentState:
    """Convenience one-shot for notebooks and the CLI."""
    return graph.invoke({"question": question, "flags": []})
