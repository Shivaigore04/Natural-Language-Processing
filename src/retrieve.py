"""Adaptive retrieval (requirement B).

Strategies: bm25 (lexical), dense (semantic), clause (fine-tuned clause classifier), graph (entities and
relations), temporal (dates). `hybrid` fuses bm25 + dense, `adaptive` lets a router weight bm25,
dense, clause and graph according to the query, `rerank` re-orders the adaptive result with a cross-encoder.
`temporal` has no router weight: it runs on its own and in the second retrieval round of the pipeline.
"""
import re
from functools import lru_cache

import numpy as np

from .common import CONFIG, STOPWORDS, norm, tokenize
from .extract import DATE_RE, LAW_RE, parse_date
from .models import get_reranker, get_tagger

STRATEGIES = ["bm25", "dense", "clause", "graph", "temporal", "hybrid", "adaptive", "rerank"]
SUFFIXES = r"\b(incorporated|inc|llc|l l c|ltd|limited|corporation|corp|company|co|lp|l p|plc|ag|gmbh|s a|holdings?)\b"
QUESTION_WORDS = {"what", "which", "who", "when", "does", "do", "is", "are", "under", "from", "can", "may", "how", "for",
                  "the", "show", "on", "has", "have", "will", "if", "in", "and", "or", "a", "an", "between", "list",
                  "compare", "find", "explain", "there", "it", "of", "by", "any", "all", "other", "where", "should"}

# ---------------- which document is the question about? ----------------
@lru_cache(maxsize=50000)
def core_name(name):
    return " ".join(re.sub(SUFFIXES, " ", norm(name)).split())

def mentions(text):
    """Capitalised word sequences in the question, e.g. company names."""
    found = []
    for m in re.finditer(r"[A-Z][\w&.'-]*(?:,? (?:(?:of|and|de) )?[A-Z0-9&][\w&.'-]*)*", text):
        words = m[0].split()
        while words and words[0].lower().strip(",.") in QUESTION_WORDS:
            words = words[1:]
        name = core_name(" ".join(words))
        if len(name) >= 3 and not LAW_RE.fullmatch(" ".join(words).strip(".,?")):
            found.append(name)
    return found

def resolve_segment(segment, store):
    """Documents named by one part of a question, best match first."""
    names = mentions(segment)
    low = segment.lower()
    scored = []
    for d in store.docs:
        parties = " | ".join(core_name(p) for p in d["parties"])
        head, title = f" {core_name(d['head'])} ", f" {core_name(d['title'])} {core_name(d['file'])} "
        score = 0.0
        for n in names:
            squashed = n.replace(" ", "")
            if n in parties:
                score = max(score, 2 + len(n) / 100)
            elif f" {n} " in head:
                score = max(score, 1.5 + len(n) / 100)
            elif f" {n} " in title or squashed in title.replace(" ", ""):
                score = max(score, 1 + len(n) / 100)
        if score:
            score += 1.0 if f"{d['type']} agreement" in low or f"{d['type']} contract" in low else 0.0
            scored.append((score, d["id"]))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    return [i for s, i in sorted(scored, reverse=True) if s >= best - 0.05]

def resolve(query, store):
    """One group of document ids per contract mentioned in the question (versions of a contract share a group)."""
    groups = []
    for segment in re.split(r";|:|\band the\b|\bwith the\b|\bversus\b|\bvs\.?\b|\bcompared (?:with|to)\b", query):
        ids = resolve_segment(segment, store)
        if not ids:
            continue
        group = [ids[0]]
        group += [i for i in store.docs[ids[0]]["family"] if i not in group]
        if not any(set(group) & set(g) for g in groups):
            groups.append(sorted(group))
    return groups

# ---------------- query characteristics ----------------
def query_type(query):
    """exact | temporal | relationship | semantic - used by the router."""
    low = query.lower()
    if re.search(r"\"[^\"]+\"|\bsection \d|\bclause \d|\bexhibit [a-z0-9]|\b[A-Z]{3,}-?\d+\b", query) or "exact" in low:
        return "exact"
    if re.search(r"\b(19|20)\d\d\b|\b(when|date|dated|before|after|since|until|expire|expiry|latest|earliest|how long)\b", low):
        return "temporal"
    if re.search(r"\b(who|parties|party to|between|signed by|related|same .* as|contracts of|agreements of)\b", low):
        return "relationship"
    return "semantic"

# ---------------- strategies: each returns a ranked list of chunk ids ----------------
def top(ids, scores, k):
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [ids[i] for i in order if scores[i] > 0]

def bm25_rank(store, query, ids, k):
    allowed = set(ids)
    return [i for i, _ in store.bm25.search(query, len(store.chunks)) if i in allowed][:k]

def dense_rank(store, query, ids, k):
    q = store.embedder.encode([query], is_query=True)[0]
    everything = len(ids) == len(store.chunks)
    return [i for i, _ in store.dense(q, k, None if everything else ids)]

def clause_rank(store, category, ids, k):
    labels = list(get_tagger()[0])
    if category not in labels or not ids:
        return []
    return top(ids, store.tags[ids, labels.index(category)], k)

def graph_rank(store, query, ids, k):
    """Chunks that mention entities of the question; chunks of related documents count too."""
    names = mentions(query) + [core_name(m) for m in LAW_RE.findall(query)]
    linked = set()
    for d in store.docs:
        related = [core_name(p) for p in d["parties"]] + [d["jurisdiction"].lower()]
        if any(n and any(n in r for r in related if r) for n in names):
            linked.add(d["id"])
    terms = [t for t in tokenize(query) if t not in STOPWORDS]
    scores = []
    for i in ids:
        text = f" {core_name(store.chunks[i]['text'])} "
        hits = sum(f" {n} " in text for n in names)
        if store.chunks[i]["doc"] in linked:
            hits += 0.5
        scores.append(hits + 0.01 * sum(t in text for t in terms) if hits else 0.0)
    return top(ids, scores, k)

def temporal_rank(store, query, ids, k):
    """Chunks containing dates or durations; dates matching the question's year count most."""
    years = set(re.findall(r"\b(?:19|20)\d\d\b", query))
    scores = []
    for i in ids:
        text = store.chunks[i]["text"]
        dates = [parse_date(m[0]) for m in DATE_RE.finditer(text)]
        score = sum(2 for d in dates if d[:4] in years) + min(len(dates), 3) * 0.3
        score += 0.2 * len(re.findall(r"\b(term|expire|commence|effective|renew)", text, re.I))
        scores.append(score)
    return top(ids, scores, k)

def fuse(rankings, weights):
    """Weighted reciprocal rank fusion: score(c) = sum of weight / (rrf_k + rank)."""
    scores = {}
    for name, ranking in rankings.items():
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + weights.get(name, 0) / (CONFIG["rrf_k"] + rank)
    return sorted((i for i in scores if scores[i] > 0), key=lambda i: -scores[i])

def search(store, query, strategy="adaptive", category="", ids=None, k=None):
    """Ranked chunk ids for a query, optionally restricted to `ids` (e.g. the chunks of one contract)."""
    k = k or CONFIG["top_k"]
    ids = list(range(len(store.chunks))) if ids is None else ids
    if not ids:
        return []
    single = {"bm25": lambda n: bm25_rank(store, query, ids, n), "dense": lambda n: dense_rank(store, query, ids, n),
              "clause": lambda n: clause_rank(store, category, ids, n), "graph": lambda n: graph_rank(store, query, ids, n),
              "temporal": lambda n: temporal_rank(store, query, ids, n)}
    if strategy in single:
        return single[strategy](k)
    if strategy == "hybrid":
        return fuse({n: single[n](30) for n in ("bm25", "dense")}, {"bm25": 1, "dense": 1})[:k]
    weights = CONFIG["router_weights"][query_type(query)]
    ranked = fuse({n: single[n](30) for n, w in weights.items() if w > 0}, weights)
    if strategy == "rerank":
        candidates = ranked[:15]
        scores = get_reranker().score(query, [store.chunks[i]["text"] for i in candidates])
        ranked = [i for _, i in sorted(zip(scores, candidates), key=lambda x: -x[0])]
    return ranked[:k]
