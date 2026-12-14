"""Downloads the three pretrained models (about 80 MB) from the npm registry.

npm is used because it serves exact, versioned copies with a published SHA-512,
so every run gets byte-identical weights. Original authors and licences:
  all-MiniLM-L6-v2        sentence-transformers  Apache-2.0
  bge-small-en-v1.5       BAAI                   MIT
  ms-marco-TinyBERT-L-2   cross-encoder          Apache-2.0
"""
import base64, hashlib, io, json, tarfile, urllib.request
from pathlib import Path

MODELS = Path(__file__).parent / "models"
PACKAGES = {
    ("@lat.md/embed-minilm-fp16", "0.1.1"): {
        "package/model/config.json": "minilm/config.json",
        "package/model/tokenizer.json": "minilm/tokenizer.json",
        "package/model/model.fp16.safetensors": "minilm/model.safetensors"},
    ("vine-context-embedder-linux-x64", "0.2.0"): {
        "package/models/bge-small-en-v1.5/model_quantized.onnx": "bge/model.onnx",
        "package/models/bge-small-en-v1.5/tokenizer.json": "bge/tokenizer.json",
        "package/models/ms-marco-TinyBERT-L-2-v2/model_quantized.onnx": "reranker/model.onnx",
        "package/models/ms-marco-TinyBERT-L-2-v2/tokenizer.json": "reranker/tokenizer.json"},
}

def main():
    for (name, version), files in PACKAGES.items():
        if all((MODELS / target).exists() for target in files.values()):
            print("already present:", name)
            continue
        with urllib.request.urlopen(f"https://registry.npmjs.org/{name}/{version}") as r:
            dist = json.load(r)["dist"]
        print("downloading", name, version)
        with urllib.request.urlopen(dist["tarball"]) as r:
            blob = r.read()
        algorithm, expected = dist["integrity"].split("-", 1)
        if base64.b64encode(hashlib.new(algorithm, blob).digest()).decode() != expected:
            raise SystemExit("checksum mismatch for " + name)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for member, target in files.items():
                (MODELS / target).parent.mkdir(parents=True, exist_ok=True)
                (MODELS / target).write_bytes(tar.extractfile(member).read())
    print("models ready in", MODELS)

if __name__ == "__main__":
    main()
