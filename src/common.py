"""Small helpers shared by all modules."""
import json, re
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been being did do does what which
who whom where when how why its their his her this that these those it as than then there has have had any such shall
will may can could would should must not no all each other hereof herein hereunder thereof""".split())

def tokenize(text):
    """Lower-case word tokens. Numbers and references such as 12.3(b) stay together."""
    return [t for t in re.findall(r"[a-z0-9]+(?:[-.,'][a-z0-9]+)*%?", text.lower()) if t not in STOPWORDS]

def split_sentences(text, max_words=90):
    """Sentence splitting that survives legal text: abbreviations are kept, very long sentences are cut at ';'."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\b(Inc|Corp|Co|Ltd|No|Sec|Art|St|Mr|Ms|Dr|U\.S|e\.g|i\.e|L\.P|N\.A)\.", r"\1<dot>", text)
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])", text):
        parts = re.split(r"(?<=;)\s+", sentence) if len(sentence.split()) > max_words else [sentence]
        for part in parts:
            words = part.split()
            out += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return [s.replace("<dot>", ".") for s in out if s]

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

def norm(text):
    """Comparable form of a text: lower case, no punctuation, single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

def span_hit(passage, gold):
    """True if the passage contains the expert-labelled span (or the decisive part of a long one)."""
    p, g = norm(passage).split(), norm(gold).split()
    if not p or not g:
        return False
    if f" {' '.join(g)} " in f" {' '.join(p)} ":
        return True
    if len(g) < 8:
        return False
    size = SequenceMatcher(None, p, g, autojunk=False).find_longest_match().size
    return size >= min(20, 0.5 * len(g))
