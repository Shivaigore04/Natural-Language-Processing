"""Independent mechanical check of the evaluation set.

Reference answers come from the CUAD expert annotations. This script confirms that
  * every reference span really occurs in the cited document file,
  * every "unanswerable" question asks for a category the experts left empty for that contract,
  * no test contract appears in training or development data, and queries are not repeated.
It also writes data/eval/review_sheet.csv so a person can spot-check answers by reading. An existing sheet is kept.
"""
import csv, random

from src.categories import PHRASES
from src.common import ROOT, norm, read_jsonl
from src.ingest import load_document

def main():
    splits = {s: read_jsonl(ROOT / f"data/gold/{s}.jsonl") for s in ("train", "dev", "test")}
    titles = {s: {r["title"] for r in rows} for s, rows in splits.items()}
    assert not titles["test"] & (titles["train"] | titles["dev"]), "test contracts leak into train/dev"
    gold = {r["file"]: r for r in splits["test"]}
    files = {p.stem: p for p in (ROOT / "data/corpus_test").iterdir()}
    queries = read_jsonl(ROOT / "data/eval/test_queries.jsonl")
    text = {}
    def document(stem):
        if stem not in text:
            text[stem] = norm(load_document(files[stem].name, files[stem].read_bytes())["text"])
        return text[stem]

    problems, spans, found = [], 0, 0
    for q in queries:
        missing = [f for f in q["files"] if f not in files]
        if missing:
            problems.append((q["id"], "file missing", missing))
            continue
        if q["category"] == "clause":
            for span in q["gold"]:
                spans += 1
                words = norm(span).split()
                # PDF extraction can split a few words, so accept any 8-word run of the span
                runs = [" ".join(words[i:i + 8]) for i in range(0, max(1, len(words) - 7), 4)]
                found += any(run in document(q["files"][0]) for run in runs)
        if q["category"] == "unanswerable" and gold[q["files"][0]]["gold"].get(q["clause"]):
            problems.append((q["id"], "marked unanswerable but the experts labelled a clause", q["clause"]))
    assert len({q["query"] for q in queries}) == len(queries), "repeated query"
    phrases = {norm(p) for ps in PHRASES.values() for p in ps}
    assert not any(norm(q["query"]) in phrases for q in queries), "a test query is a training phrase"

    print(f"{len(queries)} test queries, {len(titles['test'])} test contracts (0 shared with train/dev)")
    print(f"reference spans found in the cited document: {found}/{spans}")
    print(f"other problems: {len(problems)}")
    for p in problems:
        print("  ", p)
    sheet = ROOT / "data/eval/review_sheet.csv"
    if sheet.exists():                        # it may contain a finished review
        print("data/eval/review_sheet.csv already exists and was not changed")
        return
    sample = random.Random(1).sample(queries, 40)
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "category", "question", "reference answer", "documents", "correct? (yes/no)", "reviewer", "comment"])
        for q in sorted(sample, key=lambda q: q["id"]):
            out.writerow([q["id"], q["category"], q["query"], " | ".join(q["gold"]) or "(not in the contract)",
                          "; ".join(q["files"]), "", "", ""])
    print("40 random questions written to data/eval/review_sheet.csv for a manual check")

if __name__ == "__main__":
    main()
