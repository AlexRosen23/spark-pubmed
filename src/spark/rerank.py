"""MedCPT dense scoring (bi-encoder) and cross-encoder reranking, CPU-only by default.

MedCPT (NCBI, public domain) was trained on PubMed search logs, so it fits PubMed known-item and
evidence retrieval. Models are loaded from ./models (see scripts/fetch_models.sh); no network at run time.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODELS = os.environ.get("SPARK_MODELS", "models")


def _threads() -> None:
    n = int(os.environ.get("SPARK_TORCH_THREADS", "4"))
    torch.set_num_threads(n)


class CrossEncoder:
    def __init__(self, path: str | None = None, max_len: int = 384, batch: int = 16):
        _threads()
        path = path or os.path.join(MODELS, "MedCPT-Cross-Encoder")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.max_len, self.batch = max_len, batch

    @torch.inference_mode()
    def score(self, query: str, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i : i + self.batch]
            enc = self.tok([[query, t] for t in chunk], truncation=True, padding=True,
                           max_length=self.max_len, return_tensors="pt")
            out.append(self.model(**enc).logits[:, 0].float().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class BiEncoder:
    def __init__(self, qpath: str | None = None, dpath: str | None = None, batch: int = 32):
        _threads()
        qpath = qpath or os.path.join(MODELS, "MedCPT-Query-Encoder")
        dpath = dpath or os.path.join(MODELS, "MedCPT-Article-Encoder")
        self.qtok = AutoTokenizer.from_pretrained(qpath)
        self.qm = AutoModel.from_pretrained(qpath).eval()
        self.dtok = AutoTokenizer.from_pretrained(dpath)
        self.dm = AutoModel.from_pretrained(dpath).eval()
        self.batch = batch

    @torch.inference_mode()
    def encode_query(self, q: str) -> np.ndarray:
        enc = self.qtok([q], truncation=True, padding=True, max_length=64, return_tensors="pt")
        return self.qm(**enc).last_hidden_state[:, 0, :].float().numpy()[0]

    @torch.inference_mode()
    def encode_docs(self, docs: list[tuple[str, str]], max_len: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(docs), self.batch):
            chunk = docs[i : i + self.batch]
            enc = self.dtok([[t, a] for t, a in chunk], truncation=True, padding=True,
                            max_length=max_len, return_tensors="pt")
            out.append(self.dm(**enc).last_hidden_state[:, 0, :].float().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768))

    def score(self, query: str, docs: list[tuple[str, str]]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        return self.encode_docs(docs) @ self.encode_query(query)
