"""Automatic document classification (requirement A): which kind of contract is this?

A TF-IDF + logistic regression model trained by `python train.py doctype` on the opening words of the
training contracts. The title is deliberately not an input, so renamed uploads are still classified.
"""
from functools import lru_cache

import joblib

from .common import ROOT

PATH = ROOT / "models" / "doctype.joblib"

def opening(text):
    return " ".join(text.split()[:300])

@lru_cache
def get_model():
    if not PATH.exists():
        raise SystemExit("doctype.joblib not found - run `python train.py` first")
    return joblib.load(PATH)

KEYWORDS = ["intellectual property", "strategic alliance", "transportation", "manufacturing", "collaboration", "non-compete",
            "sponsorship", "outsourcing", "co-branding", "endorsement", "development", "maintenance", "consulting",
            "distributor", "franchise", "promotion", "marketing", "reseller", "affiliate", "hosting", "license",
            "service", "agency", "supply", "joint venture"]

def keyword_type(text):
    """The contract type named in the heading, e.g. "SUPPLY AGREEMENT" ('' if none)."""
    head = text[:300].lower()
    found = [(head.find(k), k) for k in KEYWORDS if k in head]
    return min(found)[1] if found else ""

def classify_document(text, title=""):
    """Heading keyword first; the trained model decides when the heading names no type."""
    found = keyword_type(text)
    if found:
        return found
    vectoriser, model = get_model()
    return str(model.predict(vectoriser.transform([opening(text)]))[0])
