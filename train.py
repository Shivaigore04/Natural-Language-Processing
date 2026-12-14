"""Trains every learned component and compares it with baselines (requirement C).

  python train.py            all components (several hours on a CPU)
  python train.py intent     only one: similarity | tagger | intent | ner | nli | doctype
Results: results/training_<name>.json
"""
import json, random, re, sys, time

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from src.categories import CATEGORIES, PHRASES, official_descriptions
from src.common import CONFIG, ROOT, read_jsonl, span_hit, tokenize
from src.extract import DATE_RE, LAW_RE, ORG_RE
from src.ingest import chunk
from src.models import (MODELS, NER_LABELS, Classifier, MiniLMEmbedder, Tagger, encode_batch, load_bert, mean_pool,
                        save_weights)
from src.nli_data import HANDWRITTEN, contractnli, pairs_for

torch.set_num_threads(2)
GOLD = ROOT / "data/gold"
SKIP = ("Document Name", "Parties")          # handled by NER and metadata, not by clause search

def log(*parts):
    print(*parts, flush=True)

def save_result(name, data):
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/training_{name}.json").write_text(json.dumps(data, indent=2))
    log(name, json.dumps(data))

def chunks_of(record):
    return [" ".join(s) for s in chunk(record["text"], CONFIG["chunk_words"], CONFIG["chunk_overlap_sentences"])]

def labelled_chunks(records):
    """[(record index, chunk text, set of categories found in it)]"""
    out = []
    for i, r in enumerate(records):
        for text in chunks_of(r):
            found = {c for c, spans in r["gold"].items() if c not in SKIP and any(span_hit(text, s["text"]) for s in spans)}
            out.append((i, text, found))
    return out

# ---------------- 1. semantic similarity ----------------
def clause_retrieval(embedder, records, rows):
    """Recall@k of finding the expert-labelled clause inside its own contract."""
    vectors = embedder.encode([t for _, t, _ in rows])
    queries = {c: embedder.encode([f"{c}: {PHRASES[c][0]}"], is_query=True)[0] for c in CATEGORIES}
    return ranking_metrics(records, rows, lambda i, c, ids: vectors[ids] @ queries[c])

def bm25_scores(rows):
    from src.index import BM25
    per_doc = {}
    for n, (i, text, _) in enumerate(rows):
        per_doc.setdefault(i, BM25()).add(text)
    def score(i, category, ids):
        found = dict(per_doc[i].search(f"{category} " + " ".join(PHRASES[category]), len(ids)))
        return np.array([found.get(n, 0.0) for n in range(len(ids))])
    return score

def ranking_metrics(records, rows, score):
    by_doc = {}
    for n, (i, _, found) in enumerate(rows):
        by_doc.setdefault(i, []).append(n)
    hits = {1: 0, 3: 0, 5: 0}
    total, rr = 0, 0.0
    for i, ids in by_doc.items():
        for c in {c for n in ids for c in rows[n][2]}:
            order = np.argsort(-score(i, c, ids), kind="stable")
            rank = next(r for r, j in enumerate(order, 1) if c in rows[ids[j]][2])
            total += 1
            rr += 1 / rank
            for k in hits:
                hits[k] += rank <= k
    return {**{f"recall@{k}": round(v / total, 3) for k, v in hits.items()}, "mrr": round(rr / total, 3), "questions": total}

def train_similarity():
    rng = random.Random(0)
    torch.manual_seed(0)
    train = read_jsonl(GOLD / "train.jsonl")
    rows = labelled_chunks(train)
    by_doc = {}
    for i, text, found in rows:
        by_doc.setdefault(i, []).append((text, found))
    examples = [(i, text, c) for i, text, found in rows for c in found]
    rng.shuffle(examples)
    examples = examples[:1600]
    model = load_bert()
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5)
    size, steps_per_epoch = 8, len(examples) // 8
    for epoch in range(2):
        rng.shuffle(examples)
        total = 0.0
        model.train()
        for step in range(steps_per_epoch):
            batch = examples[step * size:(step + 1) * size]
            queries, passages = [], []
            for i, positive, c in batch:
                negatives = [t for t, found in by_doc[i] if c not in found]
                negatives = rng.sample(negatives, min(3, len(negatives)))
                while len(negatives) < 3:
                    negatives.append(rng.choice(rows)[1])
                queries.append(f"{c}: {rng.choice(PHRASES[c])}")
                passages += [positive] + negatives
            enc_q = encode_batch(queries, max_length=32)
            enc_p = encode_batch(passages, max_length=160)
            q = torch.nn.functional.normalize(mean_pool(model(**enc_q).last_hidden_state, enc_q["attention_mask"]), dim=1)
            p = torch.nn.functional.normalize(mean_pool(model(**enc_p).last_hidden_state, enc_p["attention_mask"]), dim=1)
            logits = (p.view(len(batch), 4, -1) * q.unsqueeze(1)).sum(-1) * 20      # each query against its 4 passages
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item()
            if step % 50 == 49:
                log(f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch} loss {total / (step + 1):.3f}")
    save_weights(model, MODELS / "encoder.pt")

    test = read_jsonl(GOLD / "test.jsonl")
    test_rows = labelled_chunks(test)
    save_result("similarity", {
        "train_examples": len(examples), "test_contracts": len(test),
        "bm25": ranking_metrics(test, test_rows, bm25_scores(test_rows)),
        "pretrained_minilm": clause_retrieval(MiniLMEmbedder(finetuned=False), test, test_rows),
        "finetuned_minilm": clause_retrieval(MiniLMEmbedder(finetuned=True), test, test_rows)})

# ---------------- 2. clause tagger ----------------
def train_tagger():
    """One-vs-rest logistic regression on three representations; the mix is chosen on the DEV contracts."""
    rng = random.Random(0)
    train, dev, test = (read_jsonl(GOLD / f"{n}.jsonl") for n in ("train", "dev", "test"))
    rows = labelled_chunks(train)
    positive = [r for r in rows if r[2]]
    negative = [r for r in rows if not r[2]]
    rows = positive + rng.sample(negative, min(6000, len(negative)))
    evaluation = {"dev": labelled_chunks(dev), "test": labelled_chunks(test)}
    labels = [c for c in CATEGORIES if c not in SKIP]
    truth = lambda data: np.array([[c in found for c in labels] for _, _, found in data])
    texts = lambda data: [t for _, t, _ in data]
    y = truth(rows)
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
    features = {"tfidf": [vectoriser.fit_transform(texts(rows))] + [vectoriser.transform(texts(evaluation[s])) for s in ("dev", "test")]}
    for name, finetuned in (("pretrained_minilm", False), ("finetuned_minilm", True)):
        embedder = MiniLMEmbedder(finetuned=finetuned)
        features[name] = [embedder.encode(texts(data)) for data in (rows, evaluation["dev"], evaluation["test"])]
        log("  embedded for", name)

    probabilities, weights = {}, {}
    for name, (x, dx, tx) in features.items():
        fitted = [LogisticRegression(C=10, max_iter=1000).fit(x, y[:, j]) for j in range(len(labels))]
        weights[name] = (np.array([m.coef_[0] for m in fitted], dtype=np.float32),
                         np.array([m.intercept_[0] for m in fitted], dtype=np.float32))
        probabilities[name] = {s: np.column_stack([m.predict_proba(v)[:, 1] for m in fitted])
                               for s, v in (("dev", dx), ("test", tx))}

    def mean_ap(split, probs):
        t = truth(evaluation[split])
        return round(float(np.mean([average_precision_score(t[:, j], probs[:, j]) for j in range(len(labels)) if t[:, j].any()])), 3)

    result = {"train_chunks": len(rows), "test_chunks": len(evaluation["test"]), "measure": "mean average precision"}
    for name in features:
        result[name] = {s: mean_ap(s, probabilities[name][s]) for s in ("dev", "test")}
    mixes = {}
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        mixes[w] = {s: mean_ap(s, w * probabilities["tfidf"][s] + (1 - w) * probabilities["finetuned_minilm"][s])
                    for s in ("dev", "test")}
    best = max(mixes, key=lambda w: mixes[w]["dev"])
    result["mix_of_tfidf_and_finetuned"] = {str(w): v for w, v in mixes.items()}
    result["chosen_tfidf_weight_on_dev"] = best
    np.savez(MODELS / "tagger.npz", labels=np.array(labels), weights=weights["finetuned_minilm"][0],
             bias=weights["finetuned_minilm"][1], tfidf_weight=best)
    joblib.dump((vectoriser, *weights["tfidf"]), MODELS / "tagger_tfidf.joblib")
    save_result("tagger", result)

# ---------------- shared fine-tuning loop ----------------
def fine_tune(labels, texts, pairs, y, epochs, lr):
    torch.manual_seed(0)
    rng = random.Random(0)
    model = Classifier(labels)
    optimiser = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": lr}, {"params": model.head.parameters(), "lr": 1e-3}])
    order = list(range(len(texts)))
    for epoch in range(epochs):
        rng.shuffle(order)
        model.train()
        total = 0.0
        for i in range(0, len(order), 32):
            batch = order[i:i + 32]
            logits = model([texts[j] for j in batch], [pairs[j] for j in batch] if pairs else None)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([labels.index(y[j]) for j in batch]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        log(f"  epoch {epoch + 1}: loss {total / len(order):.4f}")
    return model.eval()

@torch.no_grad()
def frozen_features(texts, pairs=None):
    bert = load_bert().eval()
    out = []
    for i in range(0, len(texts), 64):
        enc = encode_batch(texts[i:i + 64], pairs[i:i + 64] if pairs else None, max_length=160)
        out.append(mean_pool(bert(**enc).last_hidden_state, enc["attention_mask"]).numpy())
    return np.vstack(out)

def scores(gold, predicted):
    return {"accuracy": round(accuracy_score(gold, predicted), 3), "macro_f1": round(f1_score(gold, predicted, average="macro", zero_division=0), 3)}

# ---------------- 3. intent ----------------
TEMPLATES = ["What does {r} say about {p}?", "Show me the {p} in {r}.", "{p}?", "Is there anything on {p} in {r}?",
             "Explain the {p} of {r}.", "Find the clause about {p}.", "I need to know the {p} for {r}."]
REFERENCES = ["the contract", "this agreement", "the supply agreement of Acme Corp.", "the license agreement of Zenith Ltd",
              "the service agreement of Orion LLC"]
OTHER = ["Who is the chief executive?", "What is the share price?", "How many employees are there?", "Summarise the weather today.",
         "What is the phone number?", "Which contracts are dated in 2019?", "List all agreements of Acme Corp.",
         "What is this document collection about?", "How profitable is the company?", "Where is the head office?",
         "Which lawyer drafted it?", "What colour is the logo?"]

def train_intent():
    rng = random.Random(1)
    data = [(t.format(p=p, r=rng.choice(REFERENCES)), c) for c, phrases in PHRASES.items() for p in phrases for t in TEMPLATES]
    for c, text in official_descriptions().items():        # wording written by the dataset publisher
        data += [(t, c) for t in (text, f"In the contract: {text}", f"{c}. {text}")] * 2
    data += [(t, "other") for t in OTHER for _ in range(5)]
    rng.shuffle(data)
    cut = len(data) // 10
    val, train = data[:cut], data[cut:]
    labels = CATEGORIES + ["other"]
    x, y = [t for t, _ in train], [c for _, c in train]
    test = [(q["query"], q["clause"]) for q in read_jsonl(ROOT / "data/eval/test_queries.jsonl")
            if q["category"] in ("clause", "unanswerable")]
    tx, ty = [t for t, _ in test], [c for _, c in test]
    vectoriser = TfidfVectorizer(ngram_range=(1, 2)).fit(x)
    base = LogisticRegression(max_iter=3000, C=10).fit(vectoriser.transform(x), y)
    frozen = LogisticRegression(max_iter=3000, C=10).fit(frozen_features(x), y)
    model = fine_tune(labels, x, None, y, epochs=8, lr=5e-5)
    save_weights(model, MODELS / "intent.pt", labels=labels)
    predict = lambda t: [labels[int(np.argmax(p))] for p in model.predict(t)]
    result = {"classes": len(labels), "train": len(x), "test_questions": len(tx)}
    for name, fn in (("tfidf_logreg", lambda t: base.predict(vectoriser.transform(t))),
                     ("frozen_minilm", lambda t: frozen.predict(frozen_features(t))), ("finetuned_minilm", predict)):
        result[name] = {"validation": scores([c for _, c in val], fn([t for t, _ in val])), "test": scores(ty, fn(tx))}
    save_result("intent", result)

# ---------------- 4. named entity recognition ----------------
def entity_spans(record):
    """Character spans of expert-labelled entities: party names, agreement date, governing-law jurisdiction."""
    text, spans = record["text"], []
    names = set()
    for p in record["gold"].get("Parties", []):
        name = p["text"].strip(" ,.\"()“”")
        if 2 < len(name) <= 70 and name[0].isupper() and len(name.split()) <= 8 and \
                name.lower() not in ("company", "distributor", "licensor", "licensee", "customer", "supplier", "party", "parties"):
            names.add(name)
    for name in sorted(names, key=len, reverse=True):
        for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            if not any(s < m.end() and m.start() < e for s, e, _ in spans):
                spans.append((m.start(), m.end(), "PARTY"))
    for d in record["gold"].get("Agreement Date", []):
        found = DATE_RE.search(d["text"])
        if found:
            start = d["start"] + found.start()
            spans.append((start, start + len(found[0]), "DATE"))
    for g in record["gold"].get("Governing Law", []):
        for m in LAW_RE.finditer(g["text"]):
            spans.append((g["start"] + m.start(), g["start"] + m.end(), "LAW"))
    return spans

def windows(record, rng, random_windows):
    text = record["text"]
    starts = [0] + [max(0, g["start"] - 200) for g in record["gold"].get("Governing Law", [])[:1]]
    starts += [rng.randrange(0, max(1, len(text) - 900)) for _ in range(random_windows)]
    return [(s, text[s:s + 900]) for s in starts]

def ner_batch(samples):
    enc = encode_batch([w for w, _ in samples], max_length=256, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping").tolist()
    y = torch.full(enc["input_ids"].shape, -100)
    for row, ((_, spans), offs) in enumerate(zip(samples, offsets)):
        previous = None
        for j, (start, end) in enumerate(offs):
            if end == start:
                continue
            span = next((sp for sp in spans if start < sp[1] and sp[0] < end), None)
            y[row, j] = 0 if span is None else NER_LABELS.index(("I-" if span == previous else "B-") + span[2])
            previous = span
    return enc, y

def span_scores(records, predict):
    """Entity-level precision and recall on the preamble and governing-law windows of each contract."""
    rng = random.Random(5)
    counts = {k: [0, 0, 0] for k in ("PARTY", "DATE", "LAW")}       # true positive, predicted, gold
    samples = []
    for r in records:
        spans = entity_spans(r)
        for offset, text in windows(r, rng, 0):
            samples.append((text, {(k, text[s - offset:e - offset].lower()) for s, e, k in spans
                                   if s >= offset and e <= offset + min(len(text), 800)}))
    for (text, gold), found in zip(samples, predict([t for t, _ in samples])):
        found = {(k, t.lower()) for k, t, s, e in found if e <= 800}
        for k in counts:
            g = {t for kind, t in gold if kind == k}
            p = {t for kind, t in found if kind == k}
            matched = {t for t in p if any(t.strip(" .,") == x.strip(" .,") for x in g)}
            counts[k][0] += len(matched)
            counts[k][1] += len(p)
            counts[k][2] += len(g)
    out = {}
    for k, (tp, p, g) in list(counts.items()) + [("ALL", [sum(c[i] for c in counts.values()) for i in range(3)])]:
        precision, recall = tp / max(1, p), tp / max(1, g)
        out[k] = {"precision": round(precision, 3), "recall": round(recall, 3),
                  "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3)}
    return out

def regex_entities(texts):
    out = []
    for text in texts:
        found = [("PARTY", m[0].rstrip(".,"), m.start(), m.end()) for m in ORG_RE.finditer(text)]
        date = DATE_RE.search(text)
        found += [("DATE", date[0], date.start(), date.end())] if date else []
        found += [("LAW", m[0], m.start(), m.end()) for m in LAW_RE.finditer(text) if re.search("govern|construed", text, re.I)]
        out.append(found)
    return out

def train_ner():
    torch.manual_seed(0)
    rng = random.Random(0)
    train, test = read_jsonl(GOLD / "train.jsonl"), read_jsonl(GOLD / "test.jsonl")
    samples = []
    for r in train:
        spans = entity_spans(r)
        for offset, text in windows(r, rng, 1):
            samples.append((text, [(s - offset, e - offset, k) for s, e, k in spans if s >= offset and e <= offset + len(text)]))
    model = Tagger()
    optimiser = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": 5e-5}, {"params": model.head.parameters(), "lr": 1e-3}])
    for epoch in range(3):
        rng.shuffle(samples)
        model.train()
        total = 0.0
        for i in range(0, len(samples), 16):
            enc, y = ner_batch(samples[i:i + 16])
            loss = torch.nn.functional.cross_entropy(model(enc).flatten(0, 1), y.flatten(), ignore_index=-100)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item()
        log(f"  epoch {epoch + 1}: loss {total / (len(samples) / 16):.4f}")
    save_weights(model, MODELS / "ner.pt")
    save_result("ner", {"train_windows": len(samples), "regex_baseline": span_scores(test, regex_entities),
                        "finetuned_minilm": span_scores(test, model.entities)})

# ---------------- 5. natural language inference ----------------
def overlap_features(premises, hypotheses):
    rows = []
    for p, h in zip(premises, hypotheses):
        a, b = set(tokenize(p)), set(tokenize(h))
        na, nb = set(re.findall(r"\d+", p)), set(re.findall(r"\d+", h))
        neg = lambda s: bool(re.search(r"\b(no|not|never|without)\b", s.lower()))
        rows.append([len(a & b) / max(1, len(a | b)), len(a & b) / max(1, len(b)), float(bool(nb - na)),
                     float(bool(na & nb)), float(neg(p) != neg(h))])
    return np.array(rows)

def train_nli():
    built = lambda split, seed, n: pairs_for(read_jsonl(GOLD / f"{split}.jsonl"), random.Random(seed), n)
    train = contractnli("train") + built("train", 0, 2000)
    random.Random(3).shuffle(train)
    labels = ["entailment", "neutral", "contradiction"]
    cols = lambda rows: ([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
    sets = {"contractnli_dev": contractnli("dev"), "contractnli_test": contractnli("test"),
            "constructed_from_test_contracts": built("test", 2, 600), "handwritten": HANDWRITTEN}
    p, h, y = cols(train)
    vectoriser_free = LogisticRegression(max_iter=2000, class_weight="balanced").fit(overlap_features(p, h), y)
    frozen = LogisticRegression(max_iter=3000, C=10).fit(frozen_features(p, h), y)
    model = fine_tune(labels, p, h, y, epochs=3, lr=4e-5)
    save_weights(model, MODELS / "nli.pt", labels=labels)
    predict = lambda a, b: [labels[int(np.argmax(q))] for q in model.predict(a, b)]
    result = {"train": len(p)}
    for name, fn in (("overlap_logreg", lambda a, b: vectoriser_free.predict(overlap_features(a, b))),
                     ("frozen_minilm", lambda a, b: frozen.predict(frozen_features(a, b))), ("finetuned_minilm", predict)):
        result[name] = {}
        for split, rows in sets.items():
            a, b, gold = cols(rows)
            result[name][split] = {"pairs": len(gold), **scores(gold, fn(a, b))}
    save_result("nli", result)

# ---------------- 6. document type ----------------
def train_doctype():
    import joblib
    from src.doctype import PATH, keyword_type, opening
    train, test = read_jsonl(GOLD / "train.jsonl"), read_jsonl(GOLD / "test.jsonl")
    x, y = [opening(r["text"]) for r in train], [r["type"] for r in train]
    tx = [opening(r["text"]) for r in test]
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    model = LogisticRegression(C=30, max_iter=3000, class_weight="balanced").fit(vectoriser.fit_transform(x), y)
    joblib.dump((vectoriser, model), PATH)
    embedder = MiniLMEmbedder(finetuned=False)
    dense = LogisticRegression(C=30, max_iter=3000, class_weight="balanced").fit(embedder.encode(x), y)
    result = {"train": len(x), "dev": 0, "test": len(tx), "classes": len(set(y))}
    for split in ("dev", "test"):
        records = read_jsonl(GOLD / f"{split}.jsonl")
        texts, gold = [opening(r["text"]) for r in records], [r["type"] for r in records]
        learned = model.predict(vectoriser.transform(texts))
        result[split] = len(texts)
        for name, predicted in (("keyword_only", [keyword_type(r["text"]) or "other" for r in records]),
                                ("minilm_embedding_logreg", dense.predict(embedder.encode(texts))),
                                ("tfidf_logreg", learned),
                                ("keyword_then_tfidf", [keyword_type(r["text"]) or m for r, m in zip(records, learned)])):
            result.setdefault(name, {})[split] = scores(gold, predicted)
    save_result("doctype", result)

if __name__ == "__main__":
    steps = {"similarity": train_similarity, "tagger": train_tagger, "intent": train_intent, "ner": train_ner, "nli": train_nli, "doctype": train_doctype}
    for name in sys.argv[1:] or steps:
        start = time.time()
        log("==", name)
        steps[name]()
        log(f"== {name} finished in {(time.time() - start) / 60:.1f} min")
