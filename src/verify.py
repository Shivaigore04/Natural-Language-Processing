"""Verification of generated claims (requirement F). No language-model self-check is involved.

A claim passes only if
  1. rules:  every number, date, amount, jurisdiction and name in it occurs in the cited evidence, and
  2. NLI:    it is quoted from the evidence, or the fine-tuned NLI model says the evidence entails it.
The verifier is evaluated on its own in evaluate.py (supported vs. deliberately unsupported claims).
"""
import re

from .common import CONFIG, norm
from .extract import DATE_RE, LAW_RE, ORG_RE, parse_date
from .models import get_classifier

def rule_check(claim, evidence):
    """List of things stated in the claim that the evidence does not contain."""
    text = f" {norm(evidence)} "
    dates = {parse_date(m[0]) for m in DATE_RE.finditer(evidence)}
    missing = [m[0] for m in DATE_RE.finditer(claim) if parse_date(m[0]) not in dates]
    rest = DATE_RE.sub(" ", claim)
    missing += [n for n in re.findall(r"\d+(?:[.,]\d+)*", rest) if f" {norm(n)} " not in text]
    for name in LAW_RE.findall(rest) + [m.rstrip(".,") for m in ORG_RE.findall(rest)]:
        aliases = ["china", "prc"] if name in ("China", "PRC") else [norm(name)]
        if not any(f" {a} " in text for a in aliases):
            missing.append(name)
    return missing

def nli(premises, hypotheses):
    """Probabilities [(entailment, neutral, contradiction)] for premise/hypothesis pairs."""
    model = get_classifier("nli")
    return model.predict(premises, hypotheses)

def check(claim, evidence, use_rules=True, use_nli=True):
    """Is `claim` supported by the `evidence` passage?"""
    quoted = norm(claim) in norm(evidence)
    missing = rule_check(claim, evidence) if use_rules else []
    entail = 1.0 if quoted else 0.0
    contradiction = 0.0
    if use_nli and not quoted:
        # the whole passage is the premise: judging sentence by sentence scored much worse on ContractNLI dev
        entail, _, contradiction = nli([evidence], [claim])[0]
    supported = not missing and (not use_nli or quoted or entail >= CONFIG["nli_support_threshold"])
    return {"supported": supported, "quoted": quoted, "entailment": round(entail, 3),
            "contradiction": round(contradiction, 3), "not_in_evidence": missing}
