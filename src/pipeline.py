"""Question answering: intent -> plan -> retrieval steps -> evidence -> verification (requirements D, E, F).

The answer keeps five things apart: supported facts, conflicting evidence, inferences, missing
information and uncertainty. Every fact carries the file and chunk it came from.
"""
import re
from functools import lru_cache

import numpy as np

from .categories import PHRASES, VALUE_CATEGORIES, official_descriptions
from .common import CONFIG, norm, split_sentences
from .extract import LAW_RE, clause_value, limited_subject, scope_of
from .models import clause_probabilities, get_classifier, get_embedder, get_reranker, get_tagger
from .retrieve import mentions, query_type, resolve, search
from .verify import check, nli

# every switch can be turned off separately for the ablation study
DEFAULTS = {"router": True, "intent": True, "multistep": True, "clause_tagger": True, "verifier": True,
            "second_round": True, "resolver": True, "question_check": True}

def without_reference(query):
    """The question with the contract's name replaced by 'the contract'."""
    return re.sub(r"\bthe (?:[\w-]+ ){0,3}?agreement of (?:[A-Z0-9][\w&.'-]*,? ?(?:of |and |de )?)+", "the contract ", query)

@lru_cache
def category_vectors(category):
    """Embeddings of the phrases and the official description of a clause type."""
    description = official_descriptions().get(category)
    return get_embedder("minilm").encode(PHRASES[category] + ([description] if description else []))

class Pipeline:
    def __init__(self, store, **switches):
        self.store = store
        self.on = {**DEFAULTS, **switches}

    # ---------------- small building blocks ----------------
    def intent(self, query):
        """Which clause type is asked about ('' if none / unsure)."""
        if not self.on["intent"]:
            return ""
        model = get_classifier("intent")
        probs = model.predict([without_reference(query)])[0]
        label = model.labels[int(np.argmax(probs))]
        return "" if label == "other" or max(probs) < CONFIG["intent_threshold"] else label

    def question_fit(self, query, category):
        """Similarity of the question to the description of the clause type. The intent classifier must pick one of
        its classes, so it also labels unrelated questions ('submission deadline' -> Effective Date)."""
        question = get_embedder("minilm").encode([without_reference(query)], is_query=True)[0]
        return float((category_vectors(category) @ question).max())

    def chunk_ids(self, docs):
        return self.store.chunk_ids(docs)

    def presence(self, category, docs):
        """Highest clause-classifier probability of `category` in these documents."""
        ids = self.chunk_ids(docs)
        labels = list(get_tagger()[0])
        if not ids or category not in labels:
            return 0.0
        if not self.on["clause_tagger"]:          # ablation: cosine similarity with the category phrases instead
            q = self.store.embedder.encode([f"{category}: {PHRASES[category][0]}"], is_query=True)[0]
            return float((self.store.vectors[ids] @ q).max())
        return float(self.store.tags[ids, labels.index(category)].max())

    def retrieve(self, query, strategy, category, ids, k=None):
        if strategy in ("adaptive", "rerank") and not self.on["router"]:
            strategy = "hybrid"
        return search(self.store, query, strategy, category if self.on["clause_tagger"] else "", ids, k)

    def sentences(self, query, category, chunk_ids):
        """Sentences of the retrieved chunks, best first: [(score, sentence, chunk id)]."""
        found = {}
        for i in chunk_ids:
            for s in split_sentences(self.store.chunks[i]["text"]):
                if len(s.split()) >= 4:
                    found.setdefault(s, i)
        if not found:
            return []
        texts = list(found)
        labels = list(get_tagger()[0])
        if category in labels and self.on["clause_tagger"]:
            vectors = self.store.embedder.encode(texts)
            q = self.store.embedder.encode([query], is_query=True)[0]
            scores = clause_probabilities(texts, vectors)[:, labels.index(category)] + 0.5 * (vectors @ q)
        else:
            scores = get_reranker().score(query, texts)
        return sorted(((float(s), t, found[t]) for s, t in zip(scores, texts)), key=lambda x: -x[0])

    def name(self, doc):
        return self.store.docs[doc]["name"]

    def fact(self, statement, chunk_id, quote):
        chunk = self.store.chunks[chunk_id]
        verdict = check(statement, quote) if self.on["verifier"] else {"supported": True}
        return {"statement": statement, "source": self.name(chunk["doc"]), "chunk": chunk_id, "quote": quote,
                "verification": verdict}

    def document_value(self, doc, category):
        """The value one document states for a category: (value, shown, sentence, chunk id) or None."""
        labels = list(get_tagger()[0])
        ids = self.chunk_ids([doc])
        ranked = sorted(ids, key=lambda i: -self.store.tags[i, labels.index(category)])[:3]
        narrow = None
        for _, sentence, chunk_id in self.sentences(f"{category}: {PHRASES[category][0]}", category, ranked):
            value = clause_value(category, sentence)
            if value:
                if not (category == "Governing Law" and limited_subject(sentence)):
                    return value[0], value[1], sentence, chunk_id
                narrow = narrow or (value[0], value[1], sentence, chunk_id)
        return narrow

    # ---------------- contradiction analysis (requirement E) ----------------
    def explain_difference(self, a, b, sentence_a, sentence_b):
        """Is a difference between two documents a real contradiction?  -> (type, reason)"""
        da, db = self.store.docs[a], self.store.docs[b]
        for new, old in ((da, db), (db, da)):
            if new["is_amendment"] and not old["is_amendment"] and new["date"] >= old["date"]:
                return "explained", (f"different version / period: {new['name']} is a later amendment "
                                     f"(dated {new['date'] or 'unknown'}) that replaces the term in {old['name']}")
        part_a, part_b = limited_subject(sentence_a), limited_subject(sentence_b)
        if part_a != part_b:
            return "explained", (f"different scope: one clause covers {part_a or 'the whole agreement'}, "
                                 f"the other {part_b or 'the whole agreement'}")
        if scope_of(sentence_a) and scope_of(sentence_b) and scope_of(sentence_a) != scope_of(sentence_b):
            return "explained", f"different scope: one clause is about {scope_of(sentence_a)}, the other about {scope_of(sentence_b)}"
        shared = [p for p in da["parties"] if p in db["head"]] + [p for p in db["parties"] if p in da["head"]]
        if da["parties"] and db["parties"] and not shared:
            return "explained", "different entities: the documents are between different parties"
        return "genuine", "same parties, same subject and no later amendment explains the difference"

    # ---------------- question types ----------------
    def answer_clause(self, result, query, category, docs, strategy):
        """One contract (with its other versions) and one question about it."""
        main = min(docs, key=lambda d: self.store.docs[d]["is_amendment"])
        score = self.presence(category, docs)
        result["plan"].append(f"retrieve '{category or 'open question'}' in {', '.join(self.name(d) for d in docs)} "
                              f"(strategy: {strategy}, clause score {score:.2f})")
        ids = self.chunk_ids(docs)
        hits = self.retrieve(query, strategy, category, ids)
        threshold = CONFIG["clause_threshold"] if self.on["clause_tagger"] else CONFIG["cosine_threshold"]
        ranked = self.sentences(query, category, hits)
        result["evidence"] += [self.passage(i) for i in hits[:CONFIG["top_k"]]]
        if category:
            insufficient = score < threshold
        else:
            insufficient = not ranked or ranked[0][0] < CONFIG["open_threshold"]
        if not ranked or insufficient:
            what = f"a {category} clause" if category else "information answering this question"
            result["missing"].append(f"{what} was not found in {', '.join(self.name(d) for d in docs)}")
            result["answer"] = f"Not found: the retrieved text does not contain {what}. I do not answer by guessing."
            result["status"], result["confidence"] = "abstained", round(1 - score, 2)
            return result

        result["confidence"] = round(score if category else ranked[0][0], 2)
        if category in VALUE_CATEGORIES:
            values = {d: v for d in docs if (v := self.document_value(d, category))}
            if values:
                return self.answer_value(result, category, values, main)
        best = [r for r in ranked[:3] if r[0] >= ranked[0][0] * 0.6]
        for _, sentence, chunk_id in best:
            result["facts"].append(self.fact(sentence, chunk_id, sentence))
        result["answer"] = " ".join(f"\"{f['quote']}\" [{f['source']}]" for f in result["facts"])
        if len(docs) > 1:
            self.text_conflicts(result, category, docs)
        result["status"] = result["status"] or "supported"
        return result

    def answer_value(self, result, category, values, main):
        """Compare the values stated by all versions of the contract."""
        base = main if main in values else next(iter(values))
        value, shown, sentence, chunk_id = values[base]
        current = (shown, base)
        statements = {base: f"The {category.lower()} stated is {shown}."}
        result["facts"].append(self.fact(statements[base], chunk_id, sentence))
        for other, (value2, shown2, sentence2, chunk2) in values.items():
            tolerance = 0.03 * value if isinstance(value, (int, float)) else 0
            same = abs(value - value2) <= tolerance if isinstance(value, (int, float)) else value == value2
            if other == base:
                continue
            if same:
                if shown != shown2:
                    result["inferences"].append(f"'{shown}' and '{shown2}' are the same value in different words")
                continue
            kind, reason = self.explain_difference(base, other, sentence, sentence2)
            result["facts"].append(self.fact(f"The {category.lower()} stated is {shown2}.", chunk2, sentence2))
            result["conflicts"].append({"type": kind, "reason": reason, "values": [
                {"value": shown, "source": self.name(base), "quote": sentence},
                {"value": shown2, "source": self.name(other), "quote": sentence2}]})
            if kind == "explained" and self.store.docs[other]["is_amendment"]:
                current = (shown2, other)
        genuine = [c for c in result["conflicts"] if c["type"] == "genuine"]
        if genuine:
            values_text = " versus ".join(f"{v['value']} [{v['source']}]" for v in genuine[0]["values"])
            result["answer"] = f"The documents contradict each other on the {category.lower()}: {values_text}. " \
                               "It cannot be decided from the documents which is right."
            result["status"] = "conflicting"
        else:
            result["answer"] = f"The {category.lower()} is {current[0]} [{self.name(current[1])}]."
            if result["conflicts"]:
                if current[1] != base:
                    result["answer"] += f" An earlier version says {shown}; this is {result['conflicts'][0]['reason']}."
                else:
                    other = result["conflicts"][0]["values"][1]
                    result["answer"] += (f" {other['source']} says {other['value']}, which is not a contradiction: "
                                         f"{result['conflicts'][0]['reason']}.")
                if current[1] != base:
                    result["inferences"].append(f"the later document is the one in force ({current[0]})")
                result["status"] = "explained_difference"
            else:
                result["status"] = "supported"
        return result

    def text_conflicts(self, result, category, docs):
        """NLI between the best clause of each version, for clauses without a comparable value."""
        best = []
        for d in docs:
            ranked = self.sentences(f"{category}: {PHRASES.get(category, [''])[0]}", category,
                                    self.retrieve(category, "hybrid", category, self.chunk_ids([d]), 3))
            if ranked:
                best.append((d, ranked[0][1]))
        for d, sentence in best[1:]:
            first, base = best[0]
            if norm(sentence) != norm(base) and nli([base], [sentence])[0][2] > 0.8:
                kind, reason = self.explain_difference(first, d, base, sentence)
                result["conflicts"].append({"type": kind, "reason": reason, "values": [
                    {"value": base, "source": self.name(first), "quote": base},
                    {"value": sentence, "source": self.name(d), "quote": sentence}]})

    def answer_parties(self, result, docs):
        main = min(docs, key=lambda d: self.store.docs[d]["is_amendment"])
        doc = self.store.docs[main]
        result["plan"].append(f"read the parties of {doc['name']} from the knowledge graph")
        first = doc["chunks"][0]
        for party in doc["parties"]:
            chunk_id = next((i for i in range(*doc["chunks"]) if party in self.store.chunks[i]["text"]), first)
            quote = next((s for s in split_sentences(self.store.chunks[chunk_id]["text"]) if party in s), party)
            result["facts"].append(self.fact(party, chunk_id, quote))
        result["evidence"].append(self.passage(first))
        if not doc["parties"]:
            result["missing"].append(f"no party names could be extracted from {doc['name']}")
        result["answer"] = f"Parties of {doc['name']}: " + ("; ".join(doc["parties"]) or "not found") + "."
        result["status"] = "supported" if doc["parties"] else "abstained"
        result["confidence"] = 0.8 if doc["parties"] else 0.0
        return result

    def answer_comparison(self, result, category, groups):
        found = []
        for docs in groups[:2]:
            main = min(docs, key=lambda d: self.store.docs[d]["is_amendment"])
            value = self.document_value(main, category)
            result["plan"].append(f"step {len(found) + 1}: retrieve the {category} of {self.name(main)}")
            if not value:
                result["missing"].append(f"{category} not found in {self.name(main)}")
                continue
            result["facts"].append(self.fact(f"The {category.lower()} stated is {value[1]}.", value[3], value[2]))
            result["evidence"].append(self.passage(value[3]))
            found.append((value, main))
        if len(found) < 2:
            result["answer"], result["status"] = "The comparison cannot be made: one value is missing.", "abstained"
            return result
        (a, da), (b, db) = found
        same = a[0] == b[0]
        result["inferences"].append(f"compared {a[1]} with {b[1]}: {'identical' if same else 'different'}")
        result["answer"] = (f"Yes - both state the same {category.lower()}: {a[1]}." if same else
                            f"No - different {category.lower()}: {a[1]} [{self.name(da)}] and {b[1]} [{self.name(db)}].")
        result["status"], result["confidence"] = "supported", 0.8
        return result

    def answer_list(self, result, category, candidates, description):
        """Check one clause type in each candidate contract and list those that have it."""
        matches = []
        for docs in candidates:
            score = self.presence(category, docs)
            main = docs[0]
            result["plan"].append(f"check {category} in {self.name(main)}: score {score:.2f}")
            if score >= (CONFIG["list_threshold"] if self.on["clause_tagger"] else CONFIG["cosine_threshold"]):
                ranked = self.sentences(f"{category}: {PHRASES[category][0]}", category,
                                        self.retrieve(category, "hybrid", category, self.chunk_ids(docs), 3))
                if ranked:
                    result["facts"].append(self.fact(ranked[0][1], ranked[0][2], ranked[0][1]))
                    result["evidence"].append(self.passage(ranked[0][2]))
                    matches.append(main)
        result["matches"] = [self.store.docs[d]["file"] for d in matches]
        result["inferences"].append(f"the list combines {len(candidates)} separate clause checks")
        result["answer"] = (f"{description} with {category}: " + "; ".join(self.name(d) for d in matches) + "." if matches
                            else f"None of the {len(candidates)} contracts checked contains {category}.")
        result["status"], result["confidence"] = "supported", 0.7
        return result

    def answer_corpus(self, result, query, category):
        """'Which agreements are governed by X / dated before Y / contain Z?' over the whole collection."""
        docs = self.store.docs
        selected = list(range(len(docs)))
        law = LAW_RE.search(query)
        if law:
            selected = [i for i in selected if docs[i]["jurisdiction"] == law[0]]
            result["plan"].append(f"filter by governing law = {law[0]}: {len(selected)} documents")
        years = re.search(r"\b(before|after|since|in|from)\s+((?:19|20)\d\d)\b", query, re.I)
        if years:
            word, year = years[1].lower(), years[2]
            keep = {"before": lambda y: y < year, "after": lambda y: y > year, "since": lambda y: y >= year,
                    "from": lambda y: y >= year, "in": lambda y: y == year}[word]
            selected = [i for i in selected if docs[i]["date"] and keep(docs[i]["date"][:4])]
            result["plan"].append(f"filter by date {word} {year}: {len(selected)} documents")
        for name in mentions(query):
            matching = [i for i in selected if any(name in norm(p) for p in docs[i]["parties"])]
            if matching:
                selected = matching
                result["plan"].append(f"filter by party '{name}': {len(selected)} documents")
        if category and category not in ("Governing Law", "Agreement Date", "Parties", "Document Name"):
            return self.answer_list(result, category, [[i] for i in selected], "Agreements")
        for i in selected[:30]:
            d = docs[i]
            detail = d["jurisdiction"] if law else d["date"]
            result["facts"].append({"statement": f"{d['name']}: {detail or d['type']}", "source": d["name"],
                                    "chunk": d["chunks"][0], "quote": d["head"][:200], "verification": {"supported": True}})
        result["matches"] = [docs[i]["file"] for i in selected]
        result["answer"] = f"{len(selected)} matching documents: " + "; ".join(docs[i]["name"] for i in selected[:30])
        result["status"], result["confidence"] = "supported" if selected else "abstained", 0.6 if selected else 0.0
        return result

    def passage(self, chunk_id):
        c = self.store.chunks[chunk_id]
        return {"source": self.name(c["doc"]), "chunk": chunk_id, "text": c["text"]}

    # ---------------- entry point ----------------
    def answer(self, query, strategy="adaptive"):
        result = {"query": query, "status": "", "answer": "", "facts": [], "conflicts": [], "inferences": [],
                  "missing": [], "confidence": 0.0, "plan": [], "evidence": [], "matches": []}
        if not self.store.docs:
            result.update(status="abstained", answer="No documents have been added yet.")
            return result
        category = self.intent(query)
        groups = resolve(query, self.store) if self.on["resolver"] else []
        low = query.lower()
        result["intent"], result["query_type"] = category or "open", query_type(query)
        result["plan"].append(f"intent: {result['intent']}; query type: {result['query_type']}; "
                              f"contracts named: {len(groups)}")
        self.route(result, query, low, category, groups, strategy)
        return self.finalise(result)

    def route(self, result, query, low, category, groups, strategy):
        multi = self.on["multistep"]
        contain = re.search(r"contain\s+([^:?;]+)", low)
        if contain and multi:
            category = self.intent(f"Is there anything on {contain[1]} in the contract?") or category
        if multi and contain and re.search(r"same (governing )?law as", low) and groups:
            # bridge question: law of contract A -> other contracts under that law -> clause check in each
            anchor = min(groups[0], key=lambda d: self.store.docs[d]["is_amendment"])
            value = self.document_value(anchor, "Governing Law")
            if not value:
                result["missing"].append(f"governing law of {self.name(anchor)} not found")
                result["answer"], result["status"] = "The governing law of the named contract was not found.", "abstained"
                return result
            result["plan"].append(f"step 1: governing law of {self.name(anchor)} = {value[1]}")
            result["facts"].append(self.fact(f"The governing law stated is {value[1]}.", value[3], value[2]))
            others = [[d["id"]] for d in self.store.docs if d["jurisdiction"] == value[0] and d["id"] not in groups[0]]
            result["plan"].append(f"step 2: {len(others)} other documents are governed by {value[1]}")
            return self.answer_list(result, category, others, f"Other {value[1]}-law agreements")
        if multi and len(groups) >= 2 and re.search(r"same|differ|compare", low):
            return self.answer_comparison(result, category if category in VALUE_CATEGORIES else "Governing Law", groups)
        if multi and len(groups) >= 2 and category:
            result["plan"].append(f"decomposed into {len(groups)} sub-questions, one per contract")
            return self.answer_list(result, category, groups, "Contracts")
        if not groups and re.search(r"\b(which|what|list)\b.*\b(contracts|agreements)\b", low):
            return self.answer_corpus(result, query, category)
        docs = groups[0] if groups else list(range(len(self.store.docs)))
        if groups and (category == "Parties" or re.search(r"\bwho\b.*\b(part(y|ies)|signed)|between whom", low)):
            return self.answer_parties(result, docs)
        if not groups:
            named = mentions(query)
            if named and self.on["resolver"]:
                result["missing"].append(f"no document mentioning '{named[0]}' is in the collection")
                result["answer"], result["status"] = f"Not found: no document about '{named[0]}'.", "abstained"
                return result
            return self.answer_open(result, query, *self.checked(result, query, category), strategy)
        return self.answer_clause(result, query, category, docs, strategy)

    def checked(self, result, query, category):
        """(clause type, cross-encoder score an open question needs). A clause type the question is not about is
        dropped; the cross-encoder then judges question against passage, and must be surer than usual.
        Only for questions that name no contract: inside a named contract the check lowered accuracy."""
        if not self.on["question_check"]:
            return category, CONFIG["open_threshold"]
        if not category:                          # no clause type recognised, or the classifier was unsure
            return "", CONFIG["unfit_threshold"]
        fit = self.question_fit(query, category)
        if fit >= CONFIG["question_threshold"]:
            return category, CONFIG["open_threshold"]
        result["plan"].append(f"the question does not fit '{category}' (similarity {fit:.2f}): treated as an open question")
        result["intent"] = "open"
        return "", CONFIG["unfit_threshold"]

    def answer_open(self, result, query, category, open_threshold, strategy):
        """No contract named: search the whole collection and quote the best passages."""
        hits = self.retrieve(query, strategy, category, list(range(len(self.store.chunks))))
        result["plan"].append(f"search the whole collection (strategy: {strategy})")
        result["evidence"] = [self.passage(i) for i in hits]
        labels = list(get_tagger()[0])
        use_tagger = category in labels and self.on["clause_tagger"]
        threshold = CONFIG["clause_threshold"] if use_tagger else open_threshold

        def relevance(ids):
            """Clause classifier when the clause type is known (it judged this far better), else cross-encoder."""
            if use_tagger:
                return [float(self.store.tags[i, labels.index(category)]) for i in ids]
            return get_reranker().score(query, [self.store.chunks[i]["text"] for i in ids])

        scores = relevance(hits)
        if (not hits or max(scores) < threshold) and self.on["second_round"]:
            # first evidence is weak: retrieve again, more widely and with every strategy, before giving up
            everything = list(range(len(self.store.chunks)))
            extra = [i for name in ("bm25", "dense", "graph", "temporal")
                     for i in self.retrieve(query, name, category, everything, CONFIG["top_k"] * 2)]
            new = [i for i in dict.fromkeys(extra) if i not in hits]
            hits, scores = hits + new, scores + relevance(new)
            result["plan"].append(f"evidence weak: second retrieval round added {len(new)} passages")
        if not hits or max(scores) < threshold:
            result["missing"].append("no passage in the collection answers this question")
            result["answer"], result["status"] = "Not found in the collection.", "abstained"
            return result
        best = hits[int(np.argmax(scores))]
        ranked = self.sentences(query, category, [best])
        for _, sentence, chunk_id in ranked[:2]:
            result["facts"].append(self.fact(sentence, chunk_id, sentence))
        result["answer"] = " ".join(f"\"{f['quote']}\" [{f['source']}]" for f in result["facts"])
        result["status"], result["confidence"] = "supported", round(float(max(scores)), 2)
        result["inferences"].append("no contract was named; the passage was chosen by relevance alone")
        return result

    def finalise(self, result):
        """Verification gate and uncertainty label."""
        unsupported = [f for f in result["facts"] if not f["verification"]["supported"]]
        if unsupported:
            result["missing"].append(f"{len(unsupported)} statement(s) could not be verified against their source")
            result["confidence"] = round(result["confidence"] * 0.6, 2)
        confidence = result["confidence"]
        result["uncertainty"] = ("high" if result["status"] == "conflicting" or confidence < 0.4 or unsupported
                                 else "medium" if confidence < 0.75 else "low")
        return result

def format_result(r):
    lines = [f"ANSWER ({r['status']}, uncertainty {r['uncertainty']}): {r['answer']}", "", "SUPPORTED FACTS"]
    for f in r["facts"]:
        mark = "verified" if f["verification"]["supported"] else "NOT verified"
        lines.append(f"  - [{mark}] {f['statement']}  <{f['source']}, chunk {f['chunk']}>")
    lines.append("CONFLICTING EVIDENCE")
    for c in r["conflicts"]:
        lines.append(f"  - {c['type']}: " + " vs ".join(f"{v['value']} <{v['source']}>" for v in c["values"]) +
                     f"  ({c['reason']})")
    lines += ["INFERENCES"] + [f"  - {x}" for x in r["inferences"]]
    lines += ["MISSING INFORMATION"] + [f"  - {x}" for x in r["missing"]]
    lines += ["STEPS"] + [f"  - {x}" for x in r["plan"]]
    return "\n".join(lines)
