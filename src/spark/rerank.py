"""MedCPT cross-encoder reranking, CPU-only by default.

MedCPT (NCBI, public domain) was trained on PubMed search logs, so it fits PubMed known-item and
evidence retrieval. Models are loaded from ./models (see scripts/fetch_models.sh); no network at run time.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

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
