"""Evaluation (section 5 of the brief) and resource experiments (requirement G).

  python evaluate.py tune       choose thresholds on the DEV queries, write them to config.json
  python evaluate.py test       final test: retrieval, answers, baselines, ablations, failures
  python evaluate.py verifier   the verification mechanism on its own
  python evaluate.py open       questions that name no contract
  python evaluate.py resources  chunk size, depth, embedding model, model size, IVF, latency (DEV)
Everything is written to results/.
"""
import collections, json, random, sys, time

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import CONFIG, ROOT, norm, read_jsonl, span_hit
from src.extract import parse_date
from src.index import ExactIndex, IVFIndex, Store
from src.models import MODELS, get_embedder, get_reranker
from prepare_data import QUESTIONS
from src.nli_data import HANDWRITTEN, contractnli, pairs_for
from src.pipeline import DEFAULTS, Pipeline
from src.retrieve import STRATEGIES, dense_rank, search
from src.verify import check

RESULTS = ROOT / "results"

def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2))

def queries(split):
    return read_jsonl(ROOT / f"data/eval/{split}_queries.jsonl")

def build_store(split, cache=True, **kwargs):
    folder = ROOT / f"cache/store_{split}"
    if cache and not kwargs and (folder / "store.json").exists():
        return Store.load(folder)
    store = Store(**kwargs)
    start = time.time()
    store.add_folder(ROOT / f"data/corpus_{split}")
    store.build_seconds = time.time() - start
    if cache and not kwargs:
        store.save(folder)
        save(f"ingestion_{split}", ingestion_stats(store, split))
    return store

def ingestion_stats(store, split):
    """Metadata extraction and family detection checked against the expert labels."""
    gold = {r["file"]: r for r in read_jsonl(ROOT / f"data/gold/{split}.jsonl")}
    law = law_n = date = date_n = party = party_n = kind = kind_n = 0
    for d in store.docs:
        r = gold.get(d["file"])
        if not r:
            continue
        kind_n += 1
        kind += d["type"] == r["type"]
        states = " ".join(a["text"] for a in r["gold"].get("Governing Law", []))
        if states:
            law_n += 1
            law += bool(d["jurisdiction"]) and d["jurisdiction"].lower() in states.lower().replace("prc", "china")
        dates = {parse_date(a["text"]) for a in r["gold"].get("Agreement Date", [])} - {""}
        if dates:
            date_n += 1
            date += d["date"] in dates
        names = [norm(a["text"]) for a in r["gold"].get("Parties", []) if len(a["text"]) > 3]
        if names:
            party_n += 1
            party += any(norm(p) in n or n in norm(p) for p in d["parties"] for n in names)
    return {"documents": len(store.docs), "chunks": len(store.chunks), "formats": dict(collections.Counter(d["format"] for d in store.docs)),
            "build_seconds": round(getattr(store, "build_seconds", 0), 1),
            "document_type_accuracy": round(kind / kind_n, 3), "governing_law_accuracy": round(law / law_n, 3),
            "agreement_date_accuracy": round(date / date_n, 3), "party_found_rate": round(party / party_n, 3),
            "near_duplicates_flagged": sum(bool(d["near_duplicate_of"]) for d in store.docs),
            "documents_with_versions": sum(bool(d["family"]) for d in store.docs), "relations": len(store.relations())}

# ---------------- retrieval ----------------
def gold_chunks(store, q):
    files = {d["file"]: d["id"] for d in store.docs}
    ids = store.chunk_ids([files[f] for f in q["files"] if f in files])
    return ids, {i for i in ids if any(span_hit(store.chunks[i]["text"], g) for g in q["gold"])}

def retrieval_eval(store, split, strategies):
    """Recall@k and MRR on clause questions, searching the whole collection and inside the right contract."""
    pipe = Pipeline(store)
    out = {}
    cases = []
    for q in queries(split):
        if q["category"] == "clause":
            inside, gold = gold_chunks(store, q)
            if gold:
                cases.append((q, inside, gold, pipe.intent(q["query"])))
    for scope in ("whole_collection", "given_contract"):
        out[scope] = {}
        for strategy in strategies:
            hit = collections.Counter()
            rr, start = 0.0, time.time()
            for q, inside, gold, category in cases:
                found = search(store, q["query"], strategy, category, None if scope == "whole_collection" else inside, 10)
                rank = next((r for r, i in enumerate(found, 1) if i in gold), 0)
                rr += 1 / rank if rank else 0
                for k in (1, 3, 5, 10):
                    hit[k] += 0 < rank <= k
            out[scope][strategy] = {**{f"recall@{k}": round(hit[k] / len(cases), 3) for k in (1, 3, 5, 10)},
                                    "mrr": round(rr / len(cases), 3),
                                    "ms_per_query": round(1000 * (time.time() - start) / len(cases), 1)}
    out["questions"] = len(cases)
    return out

# ---------------- answers ----------------
def judge(q, r):
    """(correct 0/1, partial score) of one answer."""
    status, answer = r["status"], norm(r["answer"])
    cited = [f["quote"] for f in r["facts"]]
    if q["category"] == "unanswerable":
        ok = status == "abstained"
    elif q["category"] == "clause":
        ok = status != "abstained" and any(span_hit(c, g) for c in cited for g in q["gold"])
    elif q["category"] == "relationship":
        ok = status != "abstained" and any(norm(name) in answer for name in q["gold"])
    elif q["category"] == "multihop":
        skip = set(q.get("ignore", []))
        found, gold = set(r["matches"]) - skip, set(q["gold"]) - skip
        precision, recall = len(found & gold) / max(1, len(found)), len(found & gold) / max(1, len(gold))
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else float(not found and not gold)
        return int(found == gold), f1
    elif q["category"] == "comparison":
        ok = status == "supported" and answer.startswith("yes" if q["gold"][0] == "same" else "no")
    elif q["category"] == "contradiction":
        ok = status == "conflicting" and all(norm(v) in answer for v in q["gold"])
    else:                                  # apparent contradiction: must be explained and give the current value
        ok = status == "explained_difference" and norm(q["gold"][1]) in answer
    return int(ok), float(ok)

def run_system(store, split, answer):
    rows = []
    for q in queries(split):
        start = time.time()
        r = answer(q["query"])
        ok, partial = judge(q, r)
        rows.append({"id": q["id"], "category": q["category"], "query": q["query"], "clause": q.get("clause"),
                     "correct": ok, "partial": round(partial, 3), "status": r["status"], "answer": r["answer"],
                     "gold": q["gold"], "intent": r.get("intent", ""), "confidence": r["confidence"],
                     "plan": r["plan"], "seconds": time.time() - start})
    return rows

def summarise(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    conflicts_wrong = [r for r in rows if r["status"] == "conflicting" and r["category"] != "contradiction"]
    conflicts_right = [r for r in rows if r["status"] == "conflicting" and r["category"] == "contradiction"]
    return {"accuracy": round(float(np.mean([r["correct"] for r in rows])), 3),
            "mean_over_categories": round(float(np.mean([np.mean([r["correct"] for r in g]) for g in groups.values()])), 3),
            **{c: round(float(np.mean([r["correct"] for r in g])), 3) for c, g in sorted(groups.items())},
            "multihop_f1": round(float(np.mean([r["partial"] for r in groups["multihop"]])), 3),
            "conflict_precision": round(len(conflicts_right) / max(1, len(conflicts_right) + len(conflicts_wrong)), 3),
            "seconds_per_query": round(float(np.mean([r["seconds"] for r in rows])), 2)}

def basic_rag(store, strategy, threshold=None):
    """Baseline: one retrieval over everything, answer = best chunk, no planning and no verification."""
    def answer(query):
        found = search(store, query, strategy, "", None, 3)
        r = {"status": "supported", "answer": "", "facts": [], "matches": [], "confidence": 1.0, "plan": []}
        if found:
            r["answer"] = store.chunks[found[0]]["text"]
            r["facts"] = [{"quote": store.chunks[found[0]]["text"]}]
            r["matches"] = sorted({store.docs[store.chunks[i]["doc"]]["file"] for i in found})
            if threshold is not None:
                q = store.embedder.encode([query], is_query=True)[0]
                if float(store.vectors[found[0]] @ q) < threshold:
                    r.update(status="abstained", facts=[])
        return r
    return answer

# ---------------- threshold tuning on DEV ----------------
def tune():
    store = build_store("dev")
    log = {}
    for key, values in (("intent_threshold", [0.1, 0.3, 0.6]), ("clause_threshold", [0.05, 0.1, 0.2, 0.35, 0.5, 0.7]),
                        ("list_threshold", [0.2, 0.35, 0.5, 0.7, 0.85]), ("nli_support_threshold", [0.3, 0.5, 0.8]),
                        ("rrf_k", [5, 10, 30, 60])):
        trials = {}
        for value in values:
            CONFIG[key] = value
            summary = summarise(run_system(store, "dev", Pipeline(store).answer))
            trials[value] = (summary["mean_over_categories"] + summary["accuracy"], summary)
            print(key, value, summary["accuracy"], summary["mean_over_categories"], flush=True)
        best = max(trials, key=lambda v: trials[v][0])
        CONFIG[key] = best
        log[key] = {"chosen": best, "trials": {str(v): s for v, (_, s) in trials.items()}}
    (ROOT / "config.json").write_text(json.dumps(CONFIG, indent=2))
    save("tuning_dev", log)
    print("chosen:", {k: v["chosen"] for k, v in log.items()})

# ---------------- final test ----------------
def test():
    store = build_store("test")
    out = {"queries": dict(collections.Counter(q["category"] for q in queries("test")))}
    out["retrieval"] = retrieval_eval(store, "test", STRATEGIES)
    store.embedder, finetuned = get_embedder("minilm", CONFIG["minilm_layers"]), store.embedder
    vectors, store.vectors = store.vectors, get_embedder("minilm", 6).encode([c["text"] for c in store.chunks])
    out["retrieval_without_finetuning"] = retrieval_eval(store, "test", ["dense", "hybrid"])
    store.embedder, store.vectors = finetuned, vectors
    save("retrieval_test", out["retrieval"])
    print(json.dumps(out["retrieval"], indent=1), flush=True)

    rows = run_system(store, "test", Pipeline(store).answer)
    out["full_system"] = summarise(rows)
    print("full", out["full_system"], flush=True)
    save("answers_test", rows)
    out["baselines"] = {name: summarise(run_system(store, "test", basic_rag(store, s, t))) for name, s, t in (
        ("basic_rag_bm25", "bm25", None), ("basic_rag_dense", "dense", None),
        ("basic_rag_dense_with_abstention", "dense", CONFIG["cosine_threshold"]), ("basic_rag_hybrid", "hybrid", None))}
    print(json.dumps(out["baselines"], indent=1), flush=True)
    out["ablations"] = {}
    for switch in DEFAULTS:
        out["ablations"][f"without_{switch}"] = summarise(run_system(store, "test", Pipeline(store, **{switch: False}).answer))
        print(switch, out["ablations"][f"without_{switch}"], flush=True)
    out["strategies_in_full_system"] = {s: summarise(run_system(store, "test", lambda q, s=s: Pipeline(store).answer(q, s)))
                                        for s in ("bm25", "dense", "hybrid", "rerank")}
    save("test", out)
    failures(rows)

def failures(rows):
    """Group wrong answers by a mechanical diagnosis (examples are analysed in the report)."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r["correct"]:
            continue
        if r["category"] == "unanswerable":
            cause = "answered although the clause is absent"
        elif r["status"] == "abstained" and r["plan"] and "contracts named: 0" in r["plan"][0]:
            cause = "contract named in the question was not identified"
        elif r["status"] == "abstained":
            cause = "abstained although the clause exists"
        elif r["category"] == "clause" and r["clause"] != r["intent"]:
            cause = "wrong intent (asked clause type misread)"
        elif r["category"] == "clause":
            cause = "wrong passage chosen"
        else:
            cause = f"wrong {r['category']} result"
        groups[cause].append({k: r[k] for k in ("id", "query", "answer", "gold", "intent")})
    save("failures_test", {c: {"count": len(v), "examples": v[:6]} for c, v in sorted(groups.items(), key=lambda x: -len(x[1]))})
    print({c: len(v) for c, v in groups.items()})

# ---------------- the verifier on its own ----------------
def verifier():
    pairs = pairs_for(read_jsonl(ROOT / "data/gold/test.jsonl"), random.Random(5), 600)
    out = {}
    for name, data in (("contractnli_test_human_labels", contractnli("test")), ("constructed_from_test_contracts", pairs),
                       ("handwritten", HANDWRITTEN)):
        out[name] = {"pairs": len(data)}
        for variant, kwargs in (("rules_only", {"use_nli": False}), ("nli_only", {"use_rules": False}), ("rules_and_nli", {})):
            tp = fp = fn = tn = 0
            for premise, claim, label in data:
                flagged = not check(claim, premise, **kwargs)["supported"]
                bad = label != "entailment"
                tp += flagged and bad
                fp += flagged and not bad
                fn += bad and not flagged
                tn += not bad and not flagged
            p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
            out[name][variant] = {"accuracy": round((tp + tn) / len(data), 3), "unsupported_precision": round(p, 3),
                                  "unsupported_recall": round(r, 3), "unsupported_f1": round(2 * p * r / max(1e-9, p + r), 3),
                                  "supported_wrongly_rejected": fp, "unsupported_wrongly_accepted": fn}
    # does the system know when evidence is missing? score answerable vs unanswerable test questions
    store = build_store("test")
    pipe = Pipeline(store)
    files = {d["file"]: d["id"] for d in store.docs}
    y, scores = [], collections.defaultdict(list)
    for q in queries("test"):
        if q["category"] not in ("clause", "unanswerable"):
            continue
        docs = [files[f] for f in q["files"]]
        ids = store.chunk_ids(docs)
        hits = search(store, q["query"], "hybrid", "", ids, 5)
        y.append(q["answerable"])
        scores["clause_classifier"].append(pipe.presence(pipe.intent(q["query"]), docs))
        vec = store.embedder.encode([q["query"]], is_query=True)[0]
        scores["cosine"].append(float((store.vectors[ids] @ vec).max()))
        scores["cross_encoder"].append(max(get_reranker().score(q["query"], [store.chunks[i]["text"] for i in hits])))
    out["missing_evidence_auc"] = {k: round(roc_auc_score(y, v), 3) for k, v in scores.items()}
    save("verifier", out)
    print(json.dumps(out, indent=1))

# ---------------- questions that name no contract ----------------
OFF_TOPIC = ["What is the boiling point of liquid nitrogen?", "Who won the football world cup in 2018?",
             "How do I bake sourdough bread?", "What is the capital of Mongolia?", "How tall is Mount Everest?",
             "Which planet has the most moons?", "What is a good exercise plan for beginners?",
             "When does the next train to Berlin leave?", "How is the weather in Mannheim?",
             "What is the square root of 1764?"]

def open_questions():
    """Correct = the quoted sentence lies on an expert-labelled clause of the asked type (any contract);
    off-topic questions are correct if the system abstains."""
    store = build_store("test")
    gold = {r["file"]: r["gold"] for r in read_jsonl(ROOT / "data/gold/test.jsonl")}
    cases = [(w.format(c="any of these contracts"), c) for c, wordings in QUESTIONS.items() for w in wordings]
    cases += [(q, None) for q in OFF_TOPIC]
    out = {"clause_questions": len(cases) - len(OFF_TOPIC), "off_topic_questions": len(OFF_TOPIC)}
    for name, switches in (("full", {}), ("without_second_round", {"second_round": False}),
                           ("without_question_check", {"question_check": False})):
        rows, pipe = [], Pipeline(store, **switches)
        for query, category in cases:
            r = pipe.answer(query)
            if category is None:
                ok = r["status"] == "abstained"
            else:
                ok = r["status"] == "supported" and any(
                    span_hit(f["quote"], g["text"]) or span_hit(g["text"], f["quote"])
                    for f in r["facts"]
                    for g in gold.get(f["source"].rsplit(".", 1)[0], {}).get(category, []))
            rows.append({"query": query, "category": category, "correct": bool(ok), "status": r["status"],
                         "answer": r["answer"][:300], "second_round_used": any("second retrieval" in x for x in r["plan"])})
        out[name] = {"clause_accuracy": round(float(np.mean([x["correct"] for x in rows if x["category"]])), 3),
                     "off_topic_abstained": round(float(np.mean([x["correct"] for x in rows if not x["category"]])), 3),
                     "second_round_used": sum(x["second_round_used"] for x in rows)}
        if not switches:
            out["answers"] = rows
    save("open_questions", out)
    print({k: v for k, v in out.items() if k != "answers"})
    for x in out["answers"]:
        if not x["correct"]:
            print("WRONG", x["category"], "|", x["status"], "|", x["query"][:80], "|", x["answer"][:100])

# ---------------- resource experiments ----------------
def resources():
    out = {"chunk_size": {}, "depth": {}, "embedding_model": {}, "model_layers": {}, "context_length": {}, "index": {}}
    size = lambda p: round(p.stat().st_size / 1e6, 1)
    cases = [q for q in queries("dev") if q["category"] == "clause"]

    def dense_metrics(store, k=5):
        hit, rr, n, start = 0, 0.0, 0, time.time()
        for q in cases:
            inside, gold = gold_chunks(store, q)
            if not gold:
                continue
            found = dense_rank(store, q["query"], inside, 10)
            rank = next((r for r, i in enumerate(found, 1) if i in gold), 0)
            n += 1
            hit += 0 < rank <= k
            rr += 1 / rank if rank else 0
        return {"recall@5": round(hit / n, 3), "mrr": round(rr / n, 3), "query_ms": round(1000 * (time.time() - start) / n, 1)}

    original = dict(CONFIG)
    for words in (60, 120, 200, 300):
        store = build_store("dev", cache=False, chunk_words=words)
        answers = summarise(run_system(store, "dev", Pipeline(store).answer))
        out["chunk_size"][words] = {**dense_metrics(store), "chunks": len(store.chunks), "build_seconds": round(store.build_seconds, 1),
                                    "answer_accuracy": answers["accuracy"], "seconds_per_answer": answers["seconds_per_query"]}
        print("chunk", words, out["chunk_size"][words], flush=True)

    store = build_store("dev")
    for k in (1, 3, 5, 10, 20):
        CONFIG["top_k"] = k
        answers = summarise(run_system(store, "dev", Pipeline(store).answer))
        found = total = 0
        for q in cases:
            inside, gold = gold_chunks(store, q)
            found += bool(gold & set(search(store, q["query"], "adaptive", "", inside, k)))
            total += bool(gold)
        out["depth"][k] = {"recall": round(found / total, 3), "answer_accuracy": answers["accuracy"],
                           "seconds_per_answer": answers["seconds_per_query"]}
        print("depth", k, out["depth"][k], flush=True)
    CONFIG["top_k"] = original["top_k"]

    texts = [c["text"] for c in store.chunks]
    finetuned, vectors = store.embedder, store.vectors
    def measure(embedder):
        start = time.time()
        store.embedder, store.vectors = embedder, embedder.encode(texts)
        seconds = time.time() - start
        return {**dense_metrics(store), "chunks_per_second": round(len(texts) / seconds, 1)}

    for name, label, path in (("minilm", "all-MiniLM-L6-v2", MODELS / "minilm/model.safetensors"),
                              ("finetuned", "MiniLM fine-tuned", MODELS / "encoder.pt"),
                              ("bge", "bge-small-en (int8)", MODELS / "bge/model.onnx")):
        out["embedding_model"][label] = {**measure(get_embedder(name)), "size_mb": size(path)}
        print(label, out["embedding_model"][label], flush=True)
    for layers in (2, 4, 6):
        embedder = get_embedder("finetuned", layers)
        parameters = sum(p.numel() for p in embedder.model.parameters())
        out["model_layers"][layers] = {**measure(embedder), "million_parameters": round(parameters / 1e6, 1)}
        print("layers", layers, out["model_layers"][layers], flush=True)
    for tokens in (64, 128, 192, 256):
        out["context_length"][tokens] = measure(get_embedder("finetuned", 6, tokens))
        print("tokens", tokens, out["context_length"][tokens], flush=True)
    store.embedder, store.vectors = finetuned, vectors

    # exact vs approximate search, on the larger test collection
    big = build_store("test")
    qs = big.embedder.encode([q["query"] for q in queries("test")], is_query=True)
    def timed(index):
        start = time.time()
        found = [[i for i, _ in index.search(q, 10)] for q in qs for _ in range(1)]
        return found, round(1000 * (time.time() - start) / len(qs), 3)
    exact, ms = timed(ExactIndex(big.vectors))
    out["index"]["exact"] = {"vectors": len(big.vectors), "recall@10": 1.0, "ms_per_query": ms}
    for probe in (1, 4, 8, 16, 32):
        start = time.time()
        index = IVFIndex(big.vectors, CONFIG["ivf_clusters"], probe)
        build = time.time() - start
        found, ms = timed(index)
        recall = np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, exact)])
        out["index"][f"ivf_probe_{probe}"] = {"recall@10": round(float(recall), 3), "ms_per_query": ms,
                                              "build_seconds": round(build, 2)}
    # generation latency per configuration of the answering step
    store = build_store("dev")
    out["latency_seconds"] = {s: summarise(run_system(store, "dev", lambda q, s=s: Pipeline(store).answer(q, s)))["seconds_per_query"]
                              for s in ("bm25", "dense", "adaptive", "rerank")}
    save("resources", out)
    print(json.dumps(out["index"], indent=1), out["latency_seconds"])

if __name__ == "__main__":
    {"tune": tune, "test": test, "verifier": verifier, "resources": resources, "open": open_questions}[sys.argv[1]]()
