"""Indexes (BM25 and IVF written from scratch) and the incremental document store."""
import json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import CONFIG, ROOT, split_sentences, tokenize
from .doctype import classify_document
from .extract import ORG_RE, clause_value, find_entities, parse_date
from .ingest import SUPPORTED, chunk, fingerprint, load_document, minhash, similarity
from .models import clause_probabilities, get_embedder, get_ner, get_tagger

GENERIC = {"company", "the company", "distributor", "licensor", "licensee", "customer", "supplier", "party", "parties",
           "consultant", "affiliate", "agreement", "client", "vendor", "manufacturer"}

class BM25:
    """score(q,d) = sum over query terms t of
           IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
       IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    IDF and avgdl are computed at query time, so adding a document only appends postings."""
    def __init__(self, k1=CONFIG["bm25_k1"], b=CONFIG["bm25_b"]):
        self.k1, self.b = k1, b
        self.postings = defaultdict(dict)      # term -> {chunk index: term frequency}
        self.lengths = []

    def add(self, text):
        index = len(self.lengths)
        tokens = tokenize(text)
        self.lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            self.postings[term][index] = tf

    def search(self, query, k):
        n = len(self.lengths)
        if not n:
            return []
        avgdl = sum(self.lengths) / n
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            docs = self.postings.get(term, {})
            idf = math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for i, tf in docs.items():
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

class ExactIndex:
    """Brute-force cosine similarity: always correct, cost grows linearly."""
    def __init__(self, vectors):
        self.vectors = vectors

    def search(self, q, k):
        scores = self.vectors @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(i), float(scores[i])) for i in top[np.argsort(-scores[top])]]

class IVFIndex:
    """Approximate search: k-means groups the vectors, a query only scans the `probe` closest groups."""
    def __init__(self, vectors, clusters, probe, iterations=10, seed=0):
        self.vectors, self.probe = vectors, probe
        rng = np.random.default_rng(seed)
        clusters = min(clusters, len(vectors))
        self.centroids = vectors[rng.choice(len(vectors), clusters, replace=False)].copy()
        for _ in range(iterations):
            assign = np.argmax(vectors @ self.centroids.T, axis=1)
            for c in range(clusters):
                members = vectors[assign == c]
                if len(members):
                    mean = members.mean(0)
                    self.centroids[c] = mean / np.linalg.norm(mean)
        assign = np.argmax(vectors @ self.centroids.T, axis=1)
        self.lists = [np.where(assign == c)[0] for c in range(clusters)]

    def search(self, q, k):
        closest = np.argsort(-(self.centroids @ q))[:self.probe]
        ids = np.concatenate([self.lists[c] for c in closest])
        scores = self.vectors[ids] @ q
        order = np.argsort(-scores)[:k]
        return [(int(ids[i]), float(scores[i])) for i in order]


# ---------------- incremental document store ----------------
def clean_name(name):
    name = re.sub(r"\s+", " ", name).strip(" ,.;:\"'()“”")
    return "" if len(name) < 3 or name.lower() in GENERIC else name

class Store:
    """Documents, chunks, vectors and indexes. `add` only processes the new file (requirement A)."""
    def __init__(self, embedder=None, chunk_words=None, use_ner=True):
        self.embedder = embedder or get_embedder(CONFIG["embedder"], CONFIG["minilm_layers"])
        self.chunk_words = chunk_words or CONFIG["chunk_words"]
        self.use_ner = use_ner
        self.docs, self.chunks = [], []
        self.vectors = np.zeros((0, 384), dtype=np.float32)
        self.tags = np.zeros((0, len(get_tagger()[0])), dtype=np.float32)
        self.bm25 = BM25()
        self._ivf = None

    # ---- adding ----
    def add(self, name, data):
        """Returns a short report: status 'added', 'duplicate' or 'near_duplicate'."""
        start = time.time()
        meta = load_document(name, data)
        text = meta.pop("text")
        if len(text) < 20:
            raise ValueError(f"no readable text in {name} (scanned PDFs need OCR)")
        print_, signature = fingerprint(text), minhash(text)
        for d in self.docs:
            if d["fingerprint"] == print_:
                return {"file": name, "status": "duplicate", "of": d["file"]}
        near = [d for d in self.docs if similarity(signature, d["minhash"]) >= CONFIG["near_duplicate_threshold"]]
        doc = {"id": len(self.docs), "file": Path(name).stem, "name": name, "format": name.rsplit(".", 1)[-1].lower(),
               "title": meta["title"], "source": meta["source"], "fingerprint": print_, "minhash": signature,
               "head": text[:4000], "words": len(text.split())}

        pieces = [" ".join(s) for s in chunk(text, self.chunk_words, CONFIG["chunk_overlap_sentences"])]
        vectors = self.embedder.encode(pieces)
        tags = clause_probabilities(pieces, vectors).astype(np.float32)
        first = len(self.chunks)
        for piece in pieces:
            self.chunks.append({"id": len(self.chunks), "doc": doc["id"], "text": piece})
            self.bm25.add(piece)
        self.vectors = np.vstack([self.vectors, vectors])
        self.tags = np.vstack([self.tags, tags])
        doc["chunks"] = [first, len(self.chunks)]
        self._ivf = None

        doc["type"] = classify_document(text, meta["title"])
        entities = self.extract_entities(text, pieces, tags)
        doc.update(entities)
        doc["is_amendment"] = bool(re.search(r"\bamendment\b|\baddendum\b", meta["title"] + " " + text[:200], re.I))
        # family = other versions of the same contract: near-identical text, or an amendment between shared parties
        doc["family"] = [d["id"] for d in near]
        for d in self.docs:
            shared = {p.lower() for p in d["parties"]} & {p.lower() for p in doc["parties"]}
            shared = shared or {p for p in d["parties"] if p in doc["head"]} or {p for p in doc["parties"] if p in d["head"]}
            if d["id"] not in doc["family"] and (doc["is_amendment"] or d["is_amendment"]) and shared and d["type"] == doc["type"]:
                doc["family"].append(d["id"])
        for i in doc["family"]:
            self.docs[i]["family"].append(doc["id"])
        doc["near_duplicate_of"] = [d["file"] for d in near]
        self.docs.append(doc)
        return {"file": name, "status": "near_duplicate" if near else "added", "of": ", ".join(doc["near_duplicate_of"]),
                "chunks": len(pieces), "type": doc["type"], "parties": doc["parties"], "date": doc["date"],
                "jurisdiction": doc["jurisdiction"], "seconds": round(time.time() - start, 2)}

    def extract_entities(self, text, pieces, tags):
        """Parties, agreement date and governing law: fine-tuned NER plus regular expressions."""
        labels = list(get_tagger()[0])
        law_column = tags[:, labels.index("Governing Law")]
        law_chunks = [pieces[i] for i in np.argsort(-law_column)[:2] if law_column[i] >= 0.1]
        windows = [text[:900], text[700:1600]] + law_chunks
        found = get_ner().entities(windows) if self.use_ner else [[] for _ in windows]
        parties = [clean_name(t) for window in found[:2] for k, t, _, _ in window if k == "PARTY"]
        parties += [clean_name(t) for t in ORG_RE.findall(text[:1500])]
        unique = []
        for p in sorted(filter(None, dict.fromkeys(parties)), key=len, reverse=True):
            if not any(p.lower().strip(".") in q.lower() for q in unique):
                unique.append(p)
        dates = [parse_date(t) for window in found[:2] for k, t, _, _ in window if k == "DATE"]
        dates += [parse_date(text[:2500])]
        jurisdiction = ""
        for passage in law_chunks:
            values = [clause_value("Governing Law", s) for s in split_sentences(passage)]
            values = [v for v in values if v]
            if values:
                jurisdiction = values[0][0]
                break
        return {"parties": unique[:8], "date": next(filter(None, dates), ""), "jurisdiction": jurisdiction,
                "entities": {k: v[:15] for k, v in find_entities(text).items()}}

    def relations(self):
        """(subject, relation, object, document) triples forming the knowledge graph."""
        out = []
        for d in self.docs:
            out += [(p, "party_to", d["file"], d["file"]) for p in d["parties"]]
            out += [(a, "contracts_with", b, d["file"]) for i, a in enumerate(d["parties"]) for b in d["parties"][i + 1:]]
            if d["jurisdiction"]:
                out.append((d["file"], "governed_by", d["jurisdiction"], d["file"]))
            if d["date"]:
                out.append((d["file"], "dated", d["date"], d["file"]))
        return out

    def add_folder(self, folder, report=None):
        results = []
        for path in sorted(Path(folder).iterdir()):
            if path.suffix.lower() in SUPPORTED:
                results.append(self.add(path.name, path.read_bytes()))
                if report:
                    report(results[-1])
        return results

    # ---- searching ----
    def dense(self, q, k, allowed=None):
        if allowed is not None:
            ids = np.array(allowed, dtype=int)
            scores = self.vectors[ids] @ q
            return [(int(ids[i]), float(scores[i])) for i in np.argsort(-scores)[:k]]
        if CONFIG["vector_index"] == "ivf":
            self._ivf = self._ivf or IVFIndex(self.vectors, CONFIG["ivf_clusters"], CONFIG["ivf_probe"])
            return self._ivf.search(q, k)
        return ExactIndex(self.vectors).search(q, k) if len(self.chunks) else []

    def chunk_ids(self, doc_ids):
        return [i for d in doc_ids for i in range(*self.docs[d]["chunks"])]

    # ---- persistence ----
    def save(self, folder=ROOT / "store"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "store.json").write_text(json.dumps({"docs": self.docs, "chunks": self.chunks}))
        np.savez_compressed(folder / "arrays.npz", vectors=self.vectors, tags=self.tags)

    @classmethod
    def load(cls, folder=ROOT / "store", **kwargs):
        store, folder = cls(**kwargs), Path(folder)
        if (folder / "store.json").exists():
            saved = json.loads((folder / "store.json").read_text())
            store.docs, store.chunks = saved["docs"], saved["chunks"]
            arrays = np.load(folder / "arrays.npz")
            store.vectors, store.tags = arrays["vectors"], arrays["tags"]
            for c in store.chunks:
                store.bm25.add(c["text"])
        return store
