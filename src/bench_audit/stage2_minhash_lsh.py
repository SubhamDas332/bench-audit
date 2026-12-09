import hashlib
import time
from typing import Iterable

import numpy as np

from .stage1_ngram import normalize_text


class SlidingMinHashLSH:
    def __init__(self, shingle_n=5, num_perm=128, bands=32,
                 window_words=80, window_stride=40, seed=42):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.shingle_n = shingle_n
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.window_words = window_words
        self.window_stride = window_stride
        rng = np.random.default_rng(seed)
        prime = (1 << 61) - 1
        self.prime = prime
        self.a = rng.integers(1, prime, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, prime, size=num_perm, dtype=np.uint64)
        self.buckets = [dict() for _ in range(bands)]
        self.chunk_shingles = []
        self.chunk_text = []
        self.exact_shingle_index = {}

    @staticmethod
    def shingle(text: str, n: int) -> set[int]:
        tokens = normalize_text(text)
        if len(tokens) < n:
            if not tokens:
                return set()
            digest = hashlib.blake2b(" ".join(tokens).encode(), digest_size=8).digest()
            return {int.from_bytes(digest, "little") & ((1 << 61) - 1)}
        values = set()
        for i in range(len(tokens)-n+1):
            shingle = " ".join(tokens[i:i+n])
            digest = hashlib.blake2b(shingle.encode(), digest_size=8).digest()
            values.add(int.from_bytes(digest, "little") & ((1 << 61) - 1))
        return values

    def fit(self, corpus: list[str]):
        self.chunk_shingles = []
        self.chunk_text = []
        self.exact_shingle_index = {}
        self.buckets = [dict() for _ in range(self.bands)]
        chunk_id = 0
        for doc in corpus:
            words = normalize_text(doc)
            if len(words) <= self.window_words:
                windows = [words]
            else:
                windows = [
                    words[i:i+self.window_words]
                    for i in range(0, len(words), self.window_stride)
                    if words[i:i+self.window_words]
                ]
            for window in windows:
                text = " ".join(window)
                shingles = self.shingle(text, self.shingle_n)
                if shingles:
                    signature = self.compute_signature(shingles)
                    self.chunk_shingles.append(shingles)
                    self.chunk_text.append(text)
                    for shingle in shingles:
                        self.exact_shingle_index.setdefault(shingle, set()).add(chunk_id)
                    for band in range(self.bands):
                        start = band * self.rows
                        band_bytes = signature[start:start+self.rows].tobytes()
                        self.buckets[band].setdefault(band_bytes, set()).add(chunk_id)
                    chunk_id += 1
        return self

    def compute_signature(self, shingles: Iterable[int]) -> np.ndarray:
        values = np.fromiter(shingles, dtype=np.uint64)
        if values.size == 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        a = self.a.astype(np.uint64)
        b = self.b.astype(np.uint64)
        # Process in blocks to retain modest memory while preserving vectorization.
        signature = np.full(self.num_perm, self.prime, dtype=np.uint64)
        block = 65536
        for start in range(0, len(values), block):
            part = values[start:start+block].astype(np.uint64)
            hashes = np.mod(a[:, None] * part[None, :] + b[:, None], self.prime)
            signature = np.minimum(signature, np.min(hashes, axis=1))
        return signature

    def signature(self, text: str) -> np.ndarray:
        return self.compute_signature(self.shingle(text, self.shingle_n))

    def score(self, query_text: str) -> float:
        query_signature = self.signature(query_text)
        query_shingles = self.shingle(query_text, self.shingle_n)
        if not query_shingles:
            return 0.0
        short_query = normalize_text(query_text)
        candidates = set()
        for band in range(self.bands):
            start = band * self.rows
            band_bytes = query_signature[start:start+self.rows].tobytes()
            candidates.update(self.buckets[band].get(band_bytes, set()))
        for shingle in query_shingles:
            candidates.update(self.exact_shingle_index.get(shingle, set()))
        if len(short_query) < self.shingle_n:
            needle = " ".join(short_query)
            for chunk_id, chunk in enumerate(self.chunk_text):
                if needle in " ".join(normalize_text(chunk)):
                    return 1.0
        if not candidates:
            return 0.0
        union_max = 0.0
        for chunk_id in candidates:
            chunk = self.chunk_shingles[chunk_id]
            union = len(query_shingles | chunk)
            jaccard = len(query_shingles & chunk) / union if union else 0.0
            union_max = max(union_max, jaccard)
        return float(union_max)

    def score_batch(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self.score(q) for q in queries], dtype=np.float64)


class BruteForceJaccardBaseline:
    def __init__(self, shingle_n=5):
        self.shingle_n = shingle_n
        self.shingles = []

    def fit(self, corpus: list[str]):
        self.shingles = [SlidingMinHashLSH.shingle(text, self.shingle_n) for text in corpus]
        return self

    def score(self, query_text: str) -> float:
        query = SlidingMinHashLSH.shingle(query_text, self.shingle_n)
        best = 0.0
        for candidate in self.shingles:
            union = len(query | candidate)
            if union:
                best = max(best, len(query & candidate) / union)
        return best


def benchmark_lsh_vs_bruteforce(corpus, queries, sizes=(1000, 2000, 4000, 8000)):
    result = []
    for size in sizes:
        actual = corpus[:size]
        if not actual:
            continue
        lsh = SlidingMinHashLSH().fit(actual)
        brute = BruteForceJaccardBaseline().fit(actual)
        lsh_times, brute_times, reductions = [], [], []
        for query in queries[:min(20, len(queries))]:
            start = time.perf_counter()
            lsh.score(query)
            lsh_times.append((time.perf_counter()-start)*1000)
            start = time.perf_counter()
            brute.score(query)
            brute_times.append((time.perf_counter()-start)*1000)
            sig = lsh.signature(query)
            candidates = set()
            if lsh.shingle(query, lsh.shingle_n):
                for band in range(lsh.bands):
                    start_idx = band*lsh.rows
                    key = sig[start_idx:start_idx+lsh.rows].tobytes()
                    candidates.update(lsh.buckets[band].get(key, set()))
            reductions.append(1.0-len(candidates)/max(1, len(lsh.chunk_shingles)))
        result.append({
            "corpus_size": size,
            "lsh_mean_ms": float(np.mean(lsh_times)),
            "brute_mean_ms": float(np.mean(brute_times)),
            "candidate_reduction_ratio": float(np.mean(reductions)),
        })
    return result
