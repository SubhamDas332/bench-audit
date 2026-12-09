import hashlib
import re
from collections import defaultdict

import numpy as np


def normalize_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def extract_ngrams(tokens: list[str], n: int) -> set[str]:
    if n <= 0:
        raise ValueError("n must be positive")
    return {" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)}


class ExactNgramDetector:
    def __init__(self, n: int = 8):
        self.n = n
        self.index = defaultdict(list)

    @staticmethod
    def _hash_ngram(ngram: str) -> int:
        digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little")

    def fit(self, corpus: list[str]):
        self.index = defaultdict(list)
        for doc_id, text in enumerate(corpus):
            grams = extract_ngrams(normalize_text(text), self.n)
            for gram in grams:
                hashed = self._hash_ngram(gram)
                if doc_id not in self.index[hashed]:
                    self.index[hashed].append(doc_id)
        return self

    def score(self, query_text: str) -> float:
        grams = extract_ngrams(normalize_text(query_text), self.n)
        if not grams:
            return 0.0
        hits = sum(self._hash_ngram(gram) in self.index for gram in grams)
        return float(np.clip(hits / len(grams), 0.0, 1.0))

    def score_batch(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self.score(q) for q in queries], dtype=np.float64)
