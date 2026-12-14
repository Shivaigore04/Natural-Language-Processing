"""Puts the trained models back together.

The files were too large to send in one piece. Copy all `trained_models.part*` files into the project
folder (next to this script) and run:   python join_models.py
"""
import hashlib, io, zipfile
from pathlib import Path

ROOT = Path(__file__).parent
SHA256 = "043c6b2c340314b63c4a35d5068980f28f54bb177807ab723ab8aea797cadc17"

def main():
    parts = sorted(ROOT.glob("trained_models.part*"))
    data = b"".join(p.read_bytes() for p in parts)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f"Incomplete or damaged download: found {len(parts)} parts, expected 7.")
    zipfile.ZipFile(io.BytesIO(data)).extractall(ROOT)
    print("trained models extracted into models/")

if __name__ == "__main__":
    main()
