"""How often were answers of this kind right in the evaluation?

The accuracy of one new answer cannot be known, because there is no reference answer for it. What can be shown is the
measured accuracy of similar answers: same kind of question, same status, similar score. The figures are counted from
the saved evaluation (results/answers_test.json and results/open_questions.json).
"""
import json
from collections import defaultdict
from functools import lru_cache

from .common import ROOT

MINIMUM = 10        # with fewer test answers a percentage would mean nothing

def kind(result):
    """The group of similar answers this one belongs to."""
    plan, status, intent = " ".join(result["plan"]), result["status"], result["intent"]
    if "decomposed into" in plan or "check " in plan:
        return "list"
    if "step 1: retrieve" in plan:
        return "comparison"
    if status in ("conflicting", "explained_difference"):
        return status
    if "contracts named: 0" in plan:
        if "no document about" in result["answer"]:
            return "unknown contract"
        return "collection filter" if "matching documents" in result["answer"] else f"no contract named, {status}"
    if intent == "Parties":
        return "parties"
    if intent == "open":
        return f"clause type not recognised, {status}"
    return f"one clause, {status}, {'high' if result['confidence'] >= 0.75 else 'lower'} score"

@lru_cache
def measured():
    groups = defaultdict(list)
    tested, opened = ROOT / "results/answers_test.json", ROOT / "results/open_questions.json"
    if tested.exists():
        for answer in json.loads(tested.read_text(encoding="utf-8")):
            groups[kind(answer)].append(bool(answer["correct"]))
    if opened.exists():
        for answer in json.loads(opened.read_text(encoding="utf-8"))["answers"]:
            same = {"plan": ["contracts named: 0"], "intent": answer["category"] or "open", "confidence": 0}
            groups[kind({**answer, **same})].append(bool(answer["correct"]))
    return groups

def similar_accuracy(result):
    """(right answers, number of similar test answers), or None if too few were measured."""
    group = measured().get(kind(result), []) if result.get("plan") else []
    return (sum(group), len(group)) if len(group) >= MINIMUM else None
