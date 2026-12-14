"""Document loading (8 formats), chunking and duplicate detection (requirement A)."""
import csv, hashlib, io, json, re
from email import message_from_bytes, policy

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader

from .common import split_sentences

SUPPORTED = (".txt", ".md", ".pdf", ".docx", ".html", ".htm", ".json", ".eml", ".csv")

def load_document(name, data):
    """Return {title, date, source, text} for one file given its name and bytes."""
    ext = "." + name.lower().rsplit(".", 1)[-1]
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported format: {ext}")
    meta = {"title": name, "date": "", "source": ""}
    if ext == ".pdf":
        lines = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages).split("\n")
    elif ext == ".docx":
        doc = Document(io.BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            lines += [" | ".join(c.text for c in row.cells) + "." for row in table.rows]
    elif ext in (".html", ".htm"):
        soup = BeautifulSoup(data.decode("utf-8", "replace"), "html.parser")
        if soup.title:
            meta["title"] = soup.title.get_text()
        for key in ("date", "source"):
            tag = soup.find("meta", attrs={"name": key})
            if tag:
                meta[key] = tag.get("content", "")
        lines = [p.get_text(" ") for p in soup.find_all(["p", "li", "td"])] or [soup.get_text(" ")]
    elif ext == ".json":
        obj = json.loads(data.decode("utf-8"))
        obj = obj if isinstance(obj, dict) else {"text": json.dumps(obj)}
        meta.update({k: str(obj[k]) for k in meta if k in obj})
        lines = str(obj.get("text", obj)).split("\n")
    elif ext == ".eml":
        msg = message_from_bytes(data, policy=policy.default)
        meta.update(title=str(msg["Subject"] or name), date=dict(msg.raw_items()).get("Date", ""), source=str(msg["From"] or ""))
        body = msg.get_body(preferencelist=("plain", "html"))
        content = body.get_content() if body else ""
        lines = BeautifulSoup(content, "html.parser").get_text().split("\n")
    elif ext == ".csv":
        # every row becomes one readable sentence so that all retrievers can use it
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig", "replace"))))
        header = rows[0] if rows else []
        lines = [f"Record {r[0]}: " + ", ".join(f"{h} is {v}" for h, v in zip(header[1:], r[1:])) + "."
                 for r in rows[1:] if r]
    else:
        lines = data.decode("utf-8", "replace").split("\n")

    body = []
    for line in lines:
        found = re.match(r"\s*(Title|Date|Source):\s*(.+)", line) if len(body) < 1 else None
        if found:
            meta[found.group(1).lower()] = found.group(2).strip()
        else:
            body.append(line.strip().lstrip("#").strip())
    meta["text"] = " ".join(x for x in body if x)
    return meta

def chunk(text, max_words, overlap):
    """Groups of whole sentences of about `max_words` words; `overlap` sentences are shared."""
    chunks, current = [], []
    for sentence in split_sentences(text):
        if current and sum(len(s.split()) for s in current) + len(sentence.split()) > max_words:
            chunks.append(current)
            current = current[len(current) - overlap:] if overlap else []
        current.append(sentence)
    if current:
        chunks.append(current)
    return chunks

# ---- duplicate detection ----
def fingerprint(text):
    return hashlib.sha256(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()

def minhash(text, num_hashes=64, width=4):
    """MinHash signature of word 4-grams; equal positions estimate Jaccard similarity."""
    words = re.findall(r"\w+", text.lower())
    shingles = {" ".join(words[i:i + width]) for i in range(max(1, len(words) - width + 1))}
    return [min(int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8, salt=str(i).encode()).digest(), "big")
                for s in shingles) for i in range(num_hashes)]

def similarity(sig_a, sig_b):
    return sum(a == b for a, b in zip(sig_a, sig_b)) / len(sig_a)
