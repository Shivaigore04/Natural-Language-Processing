"""NLI training and test pairs.

1. ContractNLI (Koreeda & Manning, 2021; CC BY 4.0): human-labelled entailment / contradiction / not-mentioned
   judgements on non-disclosure agreements, https://github.com/stanfordnlp/contract-nli (branch gh-pages).
2. Pairs built from real CUAD contract sentences by controlled edits (changed numbers and states):

entailment     the same value in another wording
contradiction  a changed number, jurisdiction or a negation
neutral        a sentence about something else
"""
import json, random, re, zipfile

from .common import ROOT, split_sentences, tokenize
from .extract import JURISDICTIONS, LAW_RE

ARCHIVE_URL = "https://raw.githubusercontent.com/stanfordnlp/contract-nli/gh-pages/resources/contract-nli.zip"

def contractnli(split, seed=0):
    """[(premise, hypothesis, label)]. Premise = the annotators' evidence spans; for 'not mentioned'
    pairs, two or three spans of the same contract that share words with the hypothesis."""
    archive = ROOT / "data" / "raw" / "contract-nli.zip"
    if not archive.exists():
        import urllib.request
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ARCHIVE_URL, archive)
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read(f"contract-nli/{split}.json"))
    rng = random.Random(seed)
    names = {"Entailment": "entailment", "Contradiction": "contradiction", "NotMentioned": "neutral"}
    out = []
    for doc in data["documents"]:
        spans = [" ".join(doc["text"][a:b].split()) for a, b in doc["spans"]]
        for key, note in sorted(doc["annotation_sets"][0]["annotations"].items()):
            hypothesis = data["labels"][key]["hypothesis"]
            if note["spans"]:
                premise = " ".join(spans[i] for i in note["spans"])
            else:
                words = set(tokenize(hypothesis))
                close = sorted((s for s in spans if len(s.split()) > 6), key=lambda s: -len(words & set(tokenize(s))))[:8]
                premise = " ".join(rng.sample(close, min(2, len(close))))
            out.append((premise, hypothesis, names[note["choice"]]))
    rng.shuffle(out)
    return out

STATES = [s for s in JURISDICTIONS if s not in ("PRC", "Wales")]

def negate(sentence):
    for pattern, repl in ((r"\b(shall|may|will|must) not\b", r"\1"), (r"\b(shall|may|will|must)\b", r"\1 not")):
        changed, n = re.subn(pattern, repl, sentence, count=1)
        if n:
            return changed
    return ""

def change_number(sentence, rng):
    numbers = [m for m in re.finditer(r"(?<![\w.])\d{1,3}(?![\w.]*\d)", sentence) if int(m[0]) > 1]
    if not numbers:
        return ""
    target = rng.choice(numbers)[0]
    new = str(int(target) * 2 + rng.randint(1, 7))
    changed = re.sub(rf"(?<![\w.]){target}(?![\w])", new, sentence)
    return re.sub(r"\b[a-z]+(?:-[a-z]+)? \((\d+)\)", r"\1", changed)     # drop the now wrong number word

def pairs_for(records, rng, limit):
    """Returns [(premise, hypothesis, label)]."""
    pool = []
    for r in records:
        for category, spans in r["gold"].items():
            if category in ("Parties", "Document Name", "Agreement Date"):
                continue
            for span in spans:
                for s in split_sentences(span["text"]):
                    if 8 <= len(s.split()) <= 70:
                        pool.append((category, s))
    rng.shuffle(pool)
    out = []
    for category, sentence in pool:
        if len(out) >= limit:
            break
        other = rng.choice(pool)
        if other[0] != category:
            out.append((sentence, other[1], "neutral"))
        simple = re.sub(r"\b[a-z]+(?:-[a-z]+)? \((\d+)\)", r"\1", sentence)
        simple = re.sub(r" ?\([^)]{0,40}\)", "", simple).replace(" shall ", " will ")
        out.append((sentence, simple, "entailment"))
        state = LAW_RE.search(sentence)
        if category == "Governing Law" and state:
            new = rng.choice([s for s in STATES if s != state[0]])
            out.append((sentence, f"This agreement is governed by the law of {state[0]}.", "entailment"))
            out.append((sentence, f"This agreement is governed by the law of {new}.", "contradiction"))
            out.append((sentence, sentence.replace(state[0], new), "contradiction"))
        changed = change_number(sentence, rng)
        if changed and changed != sentence:
            out.append((sentence, changed, "contradiction"))
        elif negate(sentence):
            out.append((sentence, negate(sentence), "contradiction"))
    rng.shuffle(out)
    return out[:limit]

# hand-written pairs: a test that does not depend on the edit rules above
HANDWRITTEN = [
 ("Either party may terminate this Agreement on thirty days written notice.", "A party can end the contract by giving a month's notice.", "entailment"),
 ("Either party may terminate this Agreement on thirty days written notice.", "The contract cannot be terminated by notice.", "contradiction"),
 ("Either party may terminate this Agreement on thirty days written notice.", "The supplier must carry liability insurance.", "neutral"),
 ("This Agreement shall be governed by the laws of the State of Delaware.", "Delaware law applies to the contract.", "entailment"),
 ("This Agreement shall be governed by the laws of the State of Delaware.", "Texas law applies to the contract.", "contradiction"),
 ("This Agreement shall be governed by the laws of the State of Delaware.", "Disputes must be settled within one year.", "neutral"),
 ("Neither party may assign this Agreement without the prior written consent of the other.", "Assignment requires the other side's permission.", "entailment"),
 ("Neither party may assign this Agreement without the prior written consent of the other.", "Either party is free to assign the contract to anyone.", "contradiction"),
 ("Neither party may assign this Agreement without the prior written consent of the other.", "The licence is royalty free.", "neutral"),
 ("Distributor shall not sell any competing products during the term.", "The distributor is barred from selling rival goods.", "entailment"),
 ("Distributor shall not sell any competing products during the term.", "The distributor may sell competing products freely.", "contradiction"),
 ("Distributor shall not sell any competing products during the term.", "The agreement was signed in January.", "neutral"),
 ("The Company's aggregate liability shall not exceed $50,000.", "The Company can be liable for at most 50,000 dollars.", "entailment"),
 ("The Company's aggregate liability shall not exceed $50,000.", "The Company's liability is unlimited.", "contradiction"),
 ("The Company's aggregate liability shall not exceed $50,000.", "The Company may audit the books once a year.", "neutral"),
 ("Licensee may audit Licensor's records once per calendar year.", "The licensee has the right to inspect the licensor's books annually.", "entailment"),
 ("Licensee may audit Licensor's records once per calendar year.", "The licensee has no audit rights.", "contradiction"),
 ("Licensee may audit Licensor's records once per calendar year.", "The term renews automatically.", "neutral"),
 ("This Agreement renews automatically for successive one year terms.", "The contract is extended by a year at a time without any action.", "entailment"),
 ("This Agreement renews automatically for successive one year terms.", "The contract ends for good after the first term.", "contradiction"),
 ("This Agreement renews automatically for successive one year terms.", "Payments are due within 45 days.", "neutral"),
 ("Supplier warrants the products for a period of twelve months from delivery.", "Goods are under warranty for one year after they arrive.", "entailment"),
 ("Supplier warrants the products for a period of twelve months from delivery.", "Goods are under warranty for five years.", "contradiction"),
 ("Supplier warrants the products for a period of twelve months from delivery.", "Supplier is located in Ohio.", "neutral"),
]
