import hashlib
import logging
import re
import time

import numpy as np

from .resources import PeakRssMonitor, current_rss_gib

LOGGER = logging.getLogger(__name__)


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
        if n < 1:
            raise ValueError("n must be positive")
        self.n = n
        self.hashes = np.empty(0, dtype=np.uint64)
        self.index_build_seconds = 0.0
        self.peak_rss_gib = current_rss_gib()

    @staticmethod
    def _hash_ngram(ngram: str) -> int:
        digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little")

    def fit(self, corpus: list[str]):
        with PeakRssMonitor() as memory_monitor:
            self._fit_index(corpus)
        self.peak_rss_gib = max(self.peak_rss_gib, memory_monitor.peak_gib)
        return self

    def _fit_index(self, corpus: list[str]):
        started = time.perf_counter()
        hash_batches = []
        batch_hashes = []
        total_hashes = 0
        for doc_id, text in enumerate(corpus, start=1):
            grams = extract_ngrams(normalize_text(text), self.n)
            if grams:
                hashes = np.fromiter(
                    (self._hash_ngram(gram) for gram in grams),
                    dtype=np.uint64,
                    count=len(grams),
                )
                batch_hashes.append(hashes)
                total_hashes += hashes.size
            if doc_id % 1000 == 0:
                if batch_hashes:
                    hash_batches.append(np.concatenate(batch_hashes))
                    batch_hashes.clear()
                self.peak_rss_gib = max(self.peak_rss_gib, current_rss_gib())
                LOGGER.info(
                    "Stage 1 indexed %d docs: elapsed=%.1fs hashes=%d RSS=%.2f GiB",
                    doc_id,
                    time.perf_counter() - started,
                    total_hashes,
                    current_rss_gib(),
                )
        if batch_hashes:
            hash_batches.append(np.concatenate(batch_hashes))
        if hash_batches:
            self.hashes = np.concatenate(hash_batches)
            self.hashes.sort()
        else:
            self.hashes = np.empty(0, dtype=np.uint64)
        self.index_build_seconds = time.perf_counter() - started
        self.peak_rss_gib = max(self.peak_rss_gib, current_rss_gib())
        LOGGER.info(
            "Stage 1 index ready: docs=%d hashes=%d elapsed=%.1fs RSS=%.2f GiB",
            len(corpus), len(self.hashes), self.index_build_seconds, current_rss_gib(),
        )
        return None

    def score(self, query_text: str) -> float:
        grams = extract_ngrams(normalize_text(query_text), self.n)
        if not grams:
            return 0.0
        query_hashes = np.fromiter(
            (self._hash_ngram(gram) for gram in grams),
            dtype=np.uint64,
            count=len(grams),
        )
        positions = np.searchsorted(self.hashes, query_hashes)
        in_bounds = positions < len(self.hashes)
        hits = int(np.sum(
            in_bounds & (self.hashes[np.minimum(positions, max(0, len(self.hashes)-1))] == query_hashes)
        )) if len(self.hashes) else 0
        return float(np.clip(hits / len(grams), 0.0, 1.0))

    def score_batch(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self.score(q) for q in queries], dtype=np.float64)
