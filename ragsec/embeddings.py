"""Offline embeddings: hashed bag-of-words, L2-normalised. No model download."""
import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "what", "how",
        "do", "i", "my", "on", "be", "must", "with", "our"}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class HashingEmbeddings(Embeddings):
    def __init__(self, dim=1024):
        self.dim = dim

    def _embed(self, text):
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)
