"""Builds all data from CUAD v1 (The Atticus Project, CC BY 4.0).

Source:  https://github.com/TheAtticusProject/cuad  (file data.zip)
Paper:   Hendrycks, Burns, Chen, Ball (2021), arXiv:2103.06268
Contracts come from SEC EDGAR filings; labels were made by trained law students and checked by lawyers.

Run:  python prepare_data.py
"""
import collections, html, json, random, re, shutil, urllib.request, zipfile

from docx import Document
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from src.common import ROOT, write_jsonl

URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/data.zip"
DATA = ROOT / "data"
FORMATS = ["txt", "pdf", "docx", "html", "json"]
SOURCE = "SEC EDGAR filing via CUAD v1 (CC BY 4.0)"

def load_cuad():
    archive = DATA / "raw" / "data.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("downloading CUAD ...")
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        read = lambda n: json.loads(z.read(n))["data"]
        return read("CUADv1.json"), [d["title"] for d in read("train_separate_questions.json")], [d["title"] for d in read("test.json")]

def redact(text):
    """Remove e-mail addresses and telephone numbers without changing the text length."""
    cover = lambda m: ("[redacted]" + "_" * 80)[:len(m.group(0))]
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", cover, text)
    text = re.sub(r"(?<!\d)\(?\d{3}\)?[-. ]\d{3}[-.]\d{4}(?!\d)", cover, text)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)

def contract_type(title):
    low = title.lower().replace("-", " ").replace("_", " ")
    for key, label in [("affiliate", "affiliate"), ("agency", "agency"), ("co brand", "co-branding"), ("branding", "co-branding"),
                       ("consulting", "consulting"), ("development", "development"), ("distribut", "distributor"),
                       ("endorsement", "endorsement"), ("franchise", "franchise"), ("hosting", "hosting"),
                       ("intellectual property", "intellectual property"), ("joint venture", "joint venture"),
                       ("license", "license"), ("licensing", "license"), ("maintenance", "maintenance"),
                       ("manufactur", "manufacturing"), ("marketing", "marketing"), ("non compet", "non-compete"),
                       ("outsourc", "outsourcing"), ("promotion", "promotion"), ("reseller", "reseller"),
                       ("service", "service"), ("sponsorship", "sponsorship"), ("alliance", "strategic alliance"),
                       ("supply", "supply"), ("transportation", "transportation"), ("collaboration", "collaboration"),
                       ("cooperation", "collaboration")]:
        if key in low:
            return label
    return "other"

def record(doc):
    paragraph = doc["paragraphs"][0]
    gold = {}
    for qa in paragraph["qas"]:
        category = qa["id"].split("__")[-1]
        if qa["answers"]:
            gold[category] = [{"text": redact(a["text"]), "start": a["answer_start"]} for a in qa["answers"]]
    file = re.sub(r"[^A-Za-z0-9]+", "_", doc["title"]).strip("_")[:80]
    return {"title": doc["title"], "file": file, "type": contract_type(doc["title"]),
            "text": redact(paragraph["context"]), "gold": gold}

def write_file(folder, name, title, text):
    """Save one contract in the format given by the file name (format conversion of the original text)."""
    head = [f"Title: {title}", f"Source: {SOURCE}"]
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    path = folder / name
    ext = path.suffix
    if ext == ".txt":
        path.write_text("\n".join(head + lines), encoding="utf-8")
    elif ext == ".json":
        path.write_text(json.dumps({"title": title, "source": SOURCE, "text": "\n".join(lines)}), encoding="utf-8")
    elif ext == ".html":
        body = "".join(f"<p>{html.escape(l)}</p>\n" for l in lines)
        path.write_text(f"<html><head><title>{html.escape(title)}</title><meta name='source' content='{SOURCE}'>"
                        f"</head><body>\n{body}</body></html>", encoding="utf-8")
    elif ext == ".docx":
        doc = Document()
        for line in head + lines:
            doc.add_paragraph(line)
        doc.save(path)
    else:
        style = getSampleStyleSheet()["BodyText"]
        SimpleDocTemplate(str(path), invariant=1).build([Paragraph(html.escape(l), style) for l in head + lines])

# ---------------- constructed contradiction cases ----------------
STATES = ["New York", "Delaware", "California", "Texas", "Nevada", "Florida", "Illinois"]

def company_name(rec):
    """A short company name for questions: from the expert 'Parties' labels."""
    for party in rec["gold"].get("Parties", []):
        match = re.match(r"^([A-Z][\w&.'-]*(?:,? [A-Z&][\w&.'-]*){0,4},? (?:Inc|INC|Corp|CORP|LLC|Ltd|LTD|Limited|Corporation|L\.P|LP|PLC|S\.A|AG|GmbH|Company)\b\.?)",
                         party["text"].strip())
        if match:
            return match[1].rstrip(",")
    return ""

def reference(rec):
    return f"the {rec['type']} agreement of {company_name(rec)}" if rec["type"] != "other" else f"the agreement of {company_name(rec)}"

def proper_name(text):
    """A party name, not a defined role such as "Company" or a blank line."""
    return 2 < len(text) <= 80 and text[0].isupper() and bool(re.search(
        r"\b(Inc|INC|Corp|CORP|Corporation|LLC|Ltd|LTD|Limited|L\.P|LP|PLC|S\.A|AG|GmbH|Company,)\b|^\S+ \S+", text)) \
        and not re.match(r"(The |Each |Party|Parties|Schedule)", text)

def build_variants(records, folder, rng, count):
    """Two constructed cases per selected contract (clearly synthetic, used to test contradiction handling):
    'conflict'  - a second copy of the same agreement with a different governing law (genuine contradiction)
    'amendment' - a later amendment that changes the governing law (explained by version and date)"""
    usable = []
    for r in records:
        clause = " ".join(a["text"] for a in r["gold"].get("Governing Law", []))
        states = [s for s in STATES if s in clause]
        if len(states) == 1 and company_name(r) and r["text"].count(states[0]) >= 1 and len(r["text"]) < 40000:
            usable.append((r, states[0]))
    rng.shuffle(usable)
    cases = []
    for index, (r, state) in enumerate(usable[:count * 2]):
        other = rng.choice([s for s in STATES if s != state])
        clause = r["gold"]["Governing Law"][0]
        if index % 2 == 0:
            name = f"{r['file']}_second_copy.txt"
            changed = r["text"].replace(clause["text"], clause["text"].replace(state, other))
            write_file(folder, name, r["title"] + " (second copy)", changed)
            kind = "genuine"
        else:
            name = f"{r['file']}_amendment_1.txt"
            text = (f"AMENDMENT NO. 1\nThis Amendment No. 1 is made as of January 15, 2030 by {company_name(r)} and amends the "
                    f"{r['type']} agreement between the same parties.\n1. Governing Law. The governing law clause is deleted and "
                    f"replaced: This Agreement shall be governed by the laws of the State of {other}.\n"
                    f"2. All other terms remain unchanged.")
            write_file(folder, name, r["title"] + " - Amendment No. 1", text)
            kind = "explained"
        cases.append({"kind": kind, "record": r, "file": name, "old": state, "new": other})
    return cases

# ---------------- evaluation questions ----------------
# worded differently from the training phrases in src/categories.py
QUESTIONS = {
 "Governing Law": ["Under which law is {c} to be interpreted?", "What law governs {c}?"],
 "Agreement Date": ["On what date was {c} made?", "When was {c} concluded?"],
 "Effective Date": ["From when does {c} apply?", "When does {c} become effective?"],
 "Expiration Date": ["When will {c} expire?", "How long does {c} run initially?"],
 "Renewal Term": ["Does {c} renew by itself, and for how long?", "For what period is {c} extended after the first term?"],
 "Notice Period To Terminate Renewal": ["How far in advance must someone give notice so that {c} does not renew?"],
 "Anti-Assignment": ["May a party hand over {c} to someone else without permission?", "What are the limits on assigning {c}?"],
 "Cap On Liability": ["What is the most a party can be made to pay under {c}?", "How is liability limited in {c}?"],
 "Termination For Convenience": ["Can a party walk away from {c} without giving a reason?"],
 "Audit Rights": ["Is anyone allowed to examine the records of the other side under {c}?"],
 "Exclusivity": ["Does {c} tie a party exclusively to the other?"],
 "Non-Compete": ["Is a party forbidden to run a competing business under {c}?"],
 "License Grant": ["What licence is granted in {c}?"],
 "Insurance": ["What cover must a party insure itself for under {c}?"],
 "Minimum Commitment": ["Is there a minimum amount that must be bought or ordered under {c}?"],
 "No-Solicit Of Employees": ["Are the parties prevented from poaching each other's staff under {c}?"],
 "Change Of Control": ["What follows under {c} if a party is taken over?"],
 "Warranty Duration": ["For how long are defects covered under {c}?"],
}

def build_queries(records, variants, rng, answerable, unanswerable, extra):
    named = [r for r in records if company_name(r)]
    refs = collections.Counter(reference(r) for r in named)
    named = [r for r in named if refs[reference(r)] == 1]          # the question must identify one contract
    touched = {v["record"]["title"] for v in variants}
    clean = [r for r in named if r["title"] not in touched]
    queries = []

    def add(category, query, gold, files, **more):
        queries.append({"id": f"q{len(queries) + 1:03d}", "category": category, "query": query, "gold": gold,
                        "files": files, "answerable": category != "unanswerable", **more})

    def sample(present, n):
        pool = [(r, c) for r in clean for c in QUESTIONS if (c in r["gold"]) == present]
        rng.shuffle(pool)
        per_category, chosen = collections.Counter(), []
        for r, c in pool:
            if per_category[c] < max(2, n // len(QUESTIONS) + 2):
                per_category[c] += 1
                chosen.append((r, c))
            if len(chosen) == n:
                break
        return chosen

    for r, c in sample(True, answerable):
        add("clause", rng.choice(QUESTIONS[c]).format(c=reference(r)), [a["text"] for a in r["gold"][c]], [r["file"]], clause=c)
    for r, c in sample(False, unanswerable):
        add("unanswerable", rng.choice(QUESTIONS[c]).format(c=reference(r)), [], [r["file"]], clause=c)
    for r in rng.sample(clean, min(extra, len(clean))):
        names = [a["text"].strip() for a in r["gold"]["Parties"] if proper_name(a["text"].strip())]
        add("relationship", f"Who are the parties to {reference(r)}?", names, [r["file"]], clause="Parties")

    law = collections.defaultdict(list)
    for r in clean:
        states = [s for s in STATES if s in " ".join(a["text"] for a in r["gold"].get("Governing Law", []))]
        if len(states) == 1:
            law[states[0]].append(r)
    # multi-step: choose contracts by one fact, then inspect another clause in each of them
    combos = [(s, c) for s in law for c in ("Non-Compete", "Exclusivity", "Audit Rights", "Insurance", "Anti-Assignment")
              if 4 <= len(law[s]) and 0 < sum(c in r["gold"] for r in law[s]) < len(law[s])]
    rng.shuffle(combos)
    words = {"Non-Compete": "a non-compete clause", "Exclusivity": "an exclusivity commitment", "Audit Rights": "audit rights",
             "Insurance": "an insurance requirement", "Anti-Assignment": "a restriction on assignment"}
    for state, c in combos[:extra]:
        pair = rng.sample(law[state], min(4, len(law[state])))
        if not 0 < sum(c in r["gold"] for r in pair) < len(pair):
            continue
        listing = "; ".join(reference(r) for r in pair)
        add("multihop", f"Which of these contain {words[c]}: {listing}?", [r["file"] for r in pair if c in r["gold"]],
            [r["file"] for r in pair], clause=c)
    # bridge questions: find contract A's law, then the other contracts under that law, then a clause in each of them
    states_of = {r["title"]: {s for s in STATES if s in " ".join(a["text"] for a in r["gold"].get("Governing Law", []))}
                 for r in records}
    # contracts that also have a constructed second version are ignored when scoring these (their law is ambiguous)
    ignore = sorted({v["record"]["file"] for v in variants} | {v["file"].rsplit(".", 1)[0] for v in variants})
    bridges = []
    for state, group in law.items():
        for c in words:
            matching = [r for r in records if state in states_of[r["title"]] and c in r["gold"]]
            for anchor in group:
                gold = [r["file"] for r in matching if r is not anchor and r["file"] not in ignore]
                if 1 <= len(gold) <= 6:
                    bridges.append((anchor, state, c, gold))
    rng.shuffle(bridges)
    used = set()
    for anchor, state, c, gold in bridges:
        if len(used) == max(2, extra // 2):
            break
        if (state, c) not in used:
            used.add((state, c))
            add("multihop", f"Which other agreements under the same governing law as {reference(anchor)} contain {words[c]}?",
                gold, [anchor["file"]] + gold, clause=c, bridge=state, ignore=ignore)
    states = list(law)
    for _ in range(extra):
        a, b = rng.sample(states, 2) if len(states) > 1 and rng.random() < 0.6 else [rng.choice(states)] * 2
        first, second = rng.choice(law[a]), rng.choice(law[b])
        if first is not second and not any(set(q["files"]) == {first["file"], second["file"]} for q in queries):
            add("comparison", f"Do {reference(first)} and {reference(second)} have the same governing law?",
                ["same" if a == b else "different", a, b], [first["file"], second["file"]], clause="Governing Law")

    for v in variants:
        r = v["record"]
        add("contradiction" if v["kind"] == "genuine" else "apparent",
            f"Which law governs {reference(r)}?", [v["old"], v["new"]], [r["file"], v["file"].rsplit(".", 1)[0]],
            clause="Governing Law", constructed=True)
    return queries

def main():
    documents, train_titles, test_titles = load_cuad()
    rng = random.Random(42)
    by_title = {d["title"]: record(d) for d in documents}
    train_titles = sorted(t for t in train_titles if t in by_title)
    dev_titles = set(rng.sample(train_titles, 40))
    splits = {"train": [by_title[t] for t in train_titles if t not in dev_titles],
              "dev": [by_title[t] for t in sorted(dev_titles)],
              "test": [by_title[t] for t in sorted(test_titles) if t in by_title]}
    for name, records in splits.items():
        write_jsonl(DATA / "gold" / f"{name}.jsonl", records)
        print(name, len(records), "contracts")

    for name, sizes in (("dev", (60, 20, 8, 5)), ("test", (150, 50, 20, 10))):
        records = splits[name]
        folder = DATA / f"corpus_{name}"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i, r in enumerate(records):
            r["file"] = r["file"]
            write_file(folder, f"{r['file']}.{FORMATS[i % len(FORMATS)]}", r["title"], r["text"])
        answerable, unanswerable, extra, pairs = sizes
        variants = build_variants(records, folder, rng, pairs)
        queries = build_queries(records, variants, rng, answerable, unanswerable, extra)
        write_jsonl(DATA / "eval" / f"{name}_queries.jsonl", queries)
        print(f"  {len(queries)} questions:", dict(collections.Counter(q["category"] for q in queries)))

if __name__ == "__main__":
    main()
