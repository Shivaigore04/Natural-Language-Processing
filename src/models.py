"""Transformer models (requirement C).

All trained components start from all-MiniLM-L6-v2 (6 layers, 384 dimensions):
  encoder.pt   semantic similarity, fine-tuned on (question, expert-labelled clause) pairs
  intent.pt    which clause category a question asks about
  nli.pt       entailment / neutral / contradiction between two passages
  ner.pt       token classification: party, agreement date, governing-law jurisdiction
  tagger.npz   linear clause classifier on fine-tuned embeddings, mixed with tagger_tfidf.joblib (words)
"""
from functools import lru_cache

import joblib
import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import BertModel, PreTrainedTokenizerFast, logging as hf_logging

from .common import CONFIG, ROOT

MODELS = ROOT / "models"
NER_LABELS = ["O", "B-PARTY", "I-PARTY", "B-DATE", "I-DATE", "B-LAW", "I-LAW"]
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

@lru_cache
def tokenizer():
    return PreTrainedTokenizerFast(tokenizer_file=str(MODELS / "minilm" / "tokenizer.json"), pad_token="[PAD]",
                                   unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
                                   model_input_names=["input_ids", "token_type_ids", "attention_mask"])

def encode_batch(texts, pairs=None, max_length=192, **kwargs):
    return tokenizer()(texts, pairs, padding=True, truncation=True, max_length=max_length, return_tensors="pt", **kwargs)

def load_bert(layers=6):
    model = BertModel.from_pretrained(str(MODELS / "minilm"), dtype=torch.float32, add_pooling_layer=False)
    model.encoder.layer = model.encoder.layer[:layers]
    return model

def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

def save_weights(module, path, **extra):
    """16-bit floats halve the file size."""
    torch.save({**extra, "state": {k: v.half() if v.is_floating_point() else v for k, v in module.state_dict().items()}}, path)

def load_weights(path):
    saved = torch.load(path, weights_only=True)
    saved["state"] = {k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()}
    return saved

def require(name):
    path = MODELS / name
    if not path.exists():
        raise SystemExit(f"{name} not found - run `python train.py` first")
    return path

class MiniLMEmbedder:
    def __init__(self, finetuned=True, layers=6, max_length=None):
        self.model = load_bert(layers)
        if finetuned:
            state = load_weights(require("encoder.pt"))["state"]
            self.model.load_state_dict({k: v for k, v in state.items() if k in self.model.state_dict()})
        self.model.eval()
        self.max_length = max_length or CONFIG["max_tokens"]

    @torch.no_grad()
    def encode(self, texts, is_query=False, batch=32):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))     # similar lengths together: faster
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            enc = encode_batch([texts[i] for i in ids], max_length=self.max_length)
            vec = mean_pool(self.model(**enc).last_hidden_state, enc["attention_mask"])
            out[ids] = torch.nn.functional.normalize(vec, dim=1).numpy()
        return out

class OnnxModel:
    def __init__(self, folder, max_length=256):
        self.tokenizer = Tokenizer.from_file(str(MODELS / folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(str(MODELS / folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, batch):
        enc = self.tokenizer.encode_batch(batch)
        feed = {"input_ids": [e.ids for e in enc], "attention_mask": [e.attention_mask for e in enc],
                "token_type_ids": [e.type_ids for e in enc]}
        return self.session.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs})[0]

class BGEEmbedder(OnnxModel):
    """A second pretrained embedding model (int8), used for comparison."""
    def __init__(self):
        super().__init__("bge", CONFIG["max_tokens"])

    def encode(self, texts, is_query=False, batch=16):
        prefix = "Represent this sentence for searching relevant passages: " if is_query else ""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            vec = self.run([prefix + texts[i] for i in ids])[:, 0]
            out[ids] = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        return out

class Reranker(OnnxModel):
    def __init__(self):
        super().__init__("reranker")

    def score(self, query, passages):
        if not passages:
            return []
        return (1 / (1 + np.exp(-self.run([(query, p) for p in passages])[:, 0]))).tolist()

class Classifier(nn.Module):
    """MiniLM + one linear layer on the mean-pooled output (intent: one text, NLI: a text pair)."""
    def __init__(self, labels):
        super().__init__()
        self.labels = labels
        self.bert = load_bert()
        self.head = nn.Linear(384, len(labels))

    def forward(self, texts, pairs=None):
        enc = encode_batch(texts, pairs, max_length=160)
        return self.head(mean_pool(self.bert(**enc).last_hidden_state, enc["attention_mask"]))

    @torch.no_grad()
    def predict(self, texts, pairs=None):
        self.eval()
        probs = []
        for i in range(0, len(texts), 32):
            probs += self(texts[i:i + 32], pairs[i:i + 32] if pairs else None).softmax(1).tolist()
        return probs

class Tagger(nn.Module):
    """MiniLM + a linear layer on every token (BIO labels)."""
    def __init__(self):
        super().__init__()
        self.bert = load_bert()
        self.head = nn.Linear(384, len(NER_LABELS))

    def forward(self, enc):
        return self.head(self.bert(**enc).last_hidden_state)

    @torch.no_grad()
    def entities(self, texts):
        """For each text a list of (label, string, start, end)."""
        self.eval()
        results = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            enc = encode_batch(batch, max_length=256, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping").tolist()
            for text, offs, labels in zip(batch, offsets, self(enc).argmax(-1).tolist()):
                spans = []
                for (start, end), label in zip(offs, labels):
                    if end == start or label == 0:
                        continue
                    kind = NER_LABELS[label][2:]
                    if spans and spans[-1][0] == kind and start - spans[-1][2] <= 2:
                        spans[-1][2] = end
                    else:
                        spans.append([kind, start, end])
                results.append([(k, text[s:e].strip(" ,.\"()"), s, e) for k, s, e in spans if e - s > 2])
        return results

@lru_cache
def get_embedder(name="finetuned", layers=6, max_length=None):
    return BGEEmbedder() if name == "bge" else MiniLMEmbedder(name == "finetuned", layers, max_length)

@lru_cache
def get_reranker():
    return Reranker()

@lru_cache
def get_classifier(name):
    saved = load_weights(require(f"{name}.pt"))
    model = Classifier(saved["labels"])
    model.load_state_dict(saved["state"])
    return model.eval()

@lru_cache
def get_ner():
    model = Tagger()
    model.load_state_dict(load_weights(require("ner.pt"))["state"])
    return model.eval()

@lru_cache
def get_tagger():
    """(categories, embedding weights, bias, word-feature model, weight of the word features)."""
    data = np.load(require("tagger.npz"), allow_pickle=False)
    words = joblib.load(require("tagger_tfidf.joblib"))
    return list(data["labels"]), data["weights"], data["bias"], words, float(data["tfidf_weight"])

def clause_probabilities(texts, vectors):
    """Probability of every clause category for each passage: word features mixed with embeddings."""
    _, weights, bias, (vectoriser, word_weights, word_bias), share = get_tagger()
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    dense = sigmoid(vectors @ weights.T + bias)
    words = sigmoid(np.asarray(vectoriser.transform(texts) @ word_weights.T) + word_bias)
    return share * words + (1 - share) * dense
