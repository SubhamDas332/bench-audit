import gc
import hashlib
import logging
import time
from typing import Iterable, Sequence

import numpy as np

from .resources import PeakRssMonitor, current_rss_gib
from .stage1_ngram import normalize_text

LOGGER = logging.getLogger(__name__)
_PRIME = (1 << 61) - 1
_MASK_31 = (1 << 31) - 1
_MASK_30 = (1 << 30) - 1
_BAND_MASK = (1 << 58) - 1
_UINT64_MASK = (1 << 64) - 1


def _window_starts(word_count: int, window_words: int, window_stride: int):
    if word_count <= window_words:
        return (0,) if word_count else ()
    return range(0, word_count, window_stride)


def _document_shingles(tokens: list[str], shingle_n: int) -> np.ndarray:
    if not tokens:
        return np.empty(0, dtype=np.uint64)
    if len(tokens) < shingle_n:
        digest = hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest()
        return np.asarray(
            [int.from_bytes(digest, "little") & _PRIME], dtype=np.uint64
        )
    hashes = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(
                    " ".join(tokens[i:i + shingle_n]).encode("utf-8"),
                    digest_size=8,
                ).digest(),
                "little",
            ) & _PRIME
            for i in range(len(tokens) - shingle_n + 1)
        ),
        dtype=np.uint64,
        count=len(tokens) - shingle_n + 1,
    )
    return hashes


def iter_sliding_windows(text: str, window_words: int = 80, window_stride: int = 40):
    """Yield the same normalized overlapping word windows to both retrieval methods."""
    words = normalize_text(text)
    for start in _window_starts(len(words), window_words, window_stride):
        yield words[start:start + window_words]


def _modular_multiply_61(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute (a*x) mod (2**61-1) without overflowing uint64 products."""
    a_low = a & np.uint64(_MASK_31)
    a_high = a >> np.uint64(31)
    x_low = x & np.uint64(_MASK_31)
    x_high = x >> np.uint64(31)

    low_product = a_low * x_low
    cross_product = a_low * x_high + a_high * x_low
    high_product = a_high * x_high

    cross_mod = cross_product % np.uint64(_PRIME)
    cross_low = cross_mod & np.uint64(_MASK_30)
    cross_high = cross_mod >> np.uint64(30)
    shifted_cross = ((cross_low << np.uint64(31)) + cross_high) % np.uint64(_PRIME)

    high_mod = high_product % np.uint64(_PRIME)
    doubled_high = high_mod << np.uint64(1)
    return (
        (low_product % np.uint64(_PRIME) + shifted_cross + doubled_high)
        % np.uint64(_PRIME)
    )


def _mix_band_rows(rows: np.ndarray) -> np.ndarray:
    """Hash each band signature to a compact 58-bit bucket key."""
    rows = np.asarray(rows, dtype=np.uint64)
    bands, row_count = rows.shape
    with np.errstate(over="ignore"):
        keys = np.full(bands, np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)
        for row_idx in range(row_count):
            value = rows[:, row_idx] + np.uint64(
                (0xD6E8FEB86659FD93 * (row_idx + 1)) & _UINT64_MASK
            )
            value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            value = value ^ (value >> np.uint64(31))
            keys ^= value
    return keys & np.uint64(_BAND_MASK)


class SlidingMinHashLSH:
    """Compact sliding-window MinHash index with exact-shingle postings.

    Persistent index storage is NumPy arrays: sorted (shingle, window) postings,
    sorted band keys/postings, and per-window shingle counts. Raw windows and
    Python shingle sets are discarded during construction.
    """

    def __init__(
        self,
        shingle_n=5,
        num_perm=128,
        bands=32,
        window_words=80,
        window_stride=40,
        seed=42,
        progress_interval=1000,
        retrieval_mode="hybrid",
    ):
        if shingle_n < 1:
            raise ValueError("shingle_n must be positive")
        if num_perm < 1 or bands < 1 or num_perm % bands:
            raise ValueError("num_perm must be positive and divisible by bands")
        if bands > 64:
            raise ValueError("bands must be <= 64 for compact band keys")
        if window_words < 1 or window_stride < 1:
            raise ValueError("window_words and window_stride must be positive")
        if progress_interval < 1:
            raise ValueError("progress_interval must be positive")
        if retrieval_mode not in {"brute-force", "pure-lsh", "exact", "hybrid"}:
            raise ValueError(
                "retrieval_mode must be one of: brute-force, pure-lsh, exact, hybrid"
            )
        self.shingle_n = shingle_n
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.window_words = window_words
        self.window_stride = window_stride
        self.progress_interval = progress_interval
        self.prime = _PRIME
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)
        self.posting_shingles = np.empty(0, dtype=np.uint64)
        self.posting_windows = np.empty(0, dtype=np.uint32)
        self.posting_offsets = np.empty(1, dtype=np.uint64)
        self.posting_unique_shingles = np.empty(0, dtype=np.uint64)
        self.short_posting_shingles = np.empty(0, dtype=np.uint64)
        self.short_posting_windows = np.empty(0, dtype=np.uint32)
        self.bucket_keys = []
        self.bucket_windows = []
        self.window_lengths = np.empty(0, dtype=np.uint16)
        self.num_windows = 0
        self._source_corpus = None
        self.index_build_seconds = 0.0
        self.peak_rss_gib = current_rss_gib()
        self.retrieval_mode = retrieval_mode

    def compute_signature(self, shingles: Iterable[int]) -> np.ndarray:
        values = np.fromiter(shingles, dtype=np.uint64)
        if values.size == 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        signature = np.full(self.num_perm, _PRIME, dtype=np.uint64)
        a = self.a[:, None]
        b = self.b[:, None]
        for start in range(0, len(values), 8192):
            part = values[None, start:start + 8192]
            products = _modular_multiply_61(a, part)
            hashes = (products + b) % np.uint64(_PRIME)
            signature = np.minimum(signature, hashes.min(axis=1))
        return signature

    def _window_band_keys(self, signature: np.ndarray) -> np.ndarray:
        rows = signature.reshape(self.bands, self.rows)
        keys = _mix_band_rows(rows)
        # Reserve the upper six bits for band ID, retaining 58 hash bits.
        return (np.arange(self.bands, dtype=np.uint64) << np.uint64(58)) | keys

    def fit(self, corpus: Sequence[str]):
        with PeakRssMonitor() as memory_monitor:
            self._fit_index(corpus)
        self.peak_rss_gib = max(self.peak_rss_gib, memory_monitor.peak_gib)
        return self

    def _fit_index(self, corpus: Sequence[str]):
        started = time.perf_counter()
        self._source_corpus = corpus
        if self.num_perm > np.iinfo(np.uint32).max or self.bands > 64:
            raise ValueError("Unsupported MinHash index dimensions")

        posting_key_batches = []
        posting_window_batches = []
        short_key_batches = []
        short_window_batches = []
        band_key_batches = []
        window_length_batches = []
        batch_posting_keys = []
        batch_posting_windows = []
        batch_short_keys = []
        batch_short_windows = []
        batch_band_keys = []
        batch_window_lengths = []
        next_window_id = 0
        self.peak_rss_gib = current_rss_gib()

        def flush_batch():
            if not batch_posting_keys:
                return
            posting_key_batches.append(np.concatenate(batch_posting_keys))
            posting_window_batches.append(np.concatenate(batch_posting_windows))
            if batch_short_keys:
                short_key_batches.append(np.concatenate(batch_short_keys))
                short_window_batches.append(np.concatenate(batch_short_windows))
            band_key_batches.append(np.stack(batch_band_keys, axis=0))
            window_length_batches.append(np.asarray(batch_window_lengths, dtype=np.uint16))
            batch_posting_keys.clear()
            batch_posting_windows.clear()
            batch_short_keys.clear()
            batch_short_windows.clear()
            batch_band_keys.clear()
            batch_window_lengths.clear()

        for doc_index, text in enumerate(corpus, start=1):
            tokens = normalize_text(text)
            doc_shingles = _document_shingles(tokens, self.shingle_n)
            doc_short_shingles = (
                _document_shingles(tokens, self.shingle_n - 1)
                if self.shingle_n > 1 else np.empty(0, dtype=np.uint64)
            )
            for start in _window_starts(
                len(tokens), self.window_words, self.window_stride
            ):
                word_end = min(start + self.window_words, len(tokens))
                if word_end - start < self.shingle_n:
                    window_hashes = _document_shingles(
                        tokens[start:word_end], self.shingle_n
                    )
                else:
                    shingle_end = word_end - self.shingle_n + 1
                    window_hashes = np.unique(doc_shingles[start:shingle_end])
                if window_hashes.size == 0:
                    continue
                if next_window_id >= np.iinfo(np.uint32).max:
                    raise OverflowError("More than 2^32-1 windows are not supported")
                signature = self.compute_signature(window_hashes)
                batch_posting_keys.append(window_hashes)
                batch_posting_windows.append(
                    np.full(window_hashes.size, next_window_id, dtype=np.uint32)
                )
                if self.shingle_n > 1:
                    short_end = word_end - (self.shingle_n - 1) + 1
                    if word_end - start < self.shingle_n - 1:
                        short_hashes = _document_shingles(
                            tokens[start:word_end], self.shingle_n - 1
                        )
                    else:
                        short_hashes = np.unique(
                            doc_short_shingles[start:short_end]
                        )
                    if short_hashes.size:
                        batch_short_keys.append(short_hashes)
                        batch_short_windows.append(
                            np.full(short_hashes.size, next_window_id, dtype=np.uint32)
                        )
                batch_band_keys.append(self._window_band_keys(signature))
                batch_window_lengths.append(int(window_hashes.size))
                next_window_id += 1

            if doc_index % self.progress_interval == 0:
                flush_batch()
                current = current_rss_gib()
                self.peak_rss_gib = max(self.peak_rss_gib, current)
                LOGGER.info(
                    "Stage 2 indexed %d docs: elapsed=%.1fs windows=%d RSS=%.2f GiB",
                    doc_index,
                    time.perf_counter() - started,
                    next_window_id,
                    current,
                )

        flush_batch()
        self.num_windows = next_window_id
        if not self.num_windows:
            raise ValueError("No non-empty windows were produced for the corpus")

        posting_keys = np.concatenate(posting_key_batches)
        posting_windows = np.concatenate(posting_window_batches)
        order = np.argsort(posting_keys, kind="quicksort")
        sorted_posting_keys = posting_keys[order]
        self.posting_windows = posting_windows[order]
        self.posting_unique_shingles, _, counts = np.unique(
            sorted_posting_keys, return_index=True, return_counts=True
        )
        self.posting_offsets = np.empty(
            len(self.posting_unique_shingles) + 1, dtype=np.uint64
        )
        self.posting_offsets[0] = 0
        np.cumsum(counts, dtype=np.uint64, out=self.posting_offsets[1:])
        del counts
        self.posting_shingles = sorted_posting_keys
        del posting_keys, posting_windows, order
        posting_key_batches.clear()
        posting_window_batches.clear()

        if short_key_batches:
            short_keys = np.concatenate(short_key_batches)
            short_windows = np.concatenate(short_window_batches)
            short_order = np.argsort(short_keys, kind="quicksort")
            self.short_posting_shingles = short_keys[short_order]
            self.short_posting_windows = short_windows[short_order]
            del short_keys, short_windows, short_order
            short_key_batches.clear()
            short_window_batches.clear()

        all_band_keys = np.concatenate(band_key_batches, axis=0).T
        self.window_lengths = np.concatenate(window_length_batches)
        del band_key_batches, window_length_batches
        self.bucket_keys = []
        self.bucket_windows = []
        window_ids = np.arange(self.num_windows, dtype=np.uint32)
        for band_idx in range(self.bands):
            keys = all_band_keys[band_idx]
            order = np.argsort(keys, kind="quicksort")
            self.bucket_keys.append(keys[order])
            self.bucket_windows.append(window_ids[order])
            del order
        del all_band_keys, window_ids
        gc.collect()

        self.index_build_seconds = time.perf_counter() - started
        self.peak_rss_gib = max(self.peak_rss_gib, current_rss_gib())
        LOGGER.info(
            "Stage 2 index ready: docs=%d windows=%d elapsed=%.1fs RSS=%.2f GiB",
            len(corpus),
            self.num_windows,
            self.index_build_seconds,
            current_rss_gib(),
        )
        return None

    @staticmethod
    def shingle(text: str, n: int) -> set[int]:
        return set(map(int, _document_shingles(normalize_text(text), n)))

    def signature(self, text: str) -> np.ndarray:
        return self.compute_signature(self.shingle(text, self.shingle_n))

    @staticmethod
    def _matching_postings(sorted_keys: np.ndarray, query_key: int):
        left = int(np.searchsorted(sorted_keys, query_key, side="left"))
        right = int(np.searchsorted(sorted_keys, query_key, side="right"))
        return left, right

    def _exact_candidate_ids(self, query_shingles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return unique exact candidates and their per-shingle intersection counts."""
        parts = []
        for shingle in query_shingles:
            pos = int(np.searchsorted(
                self.posting_unique_shingles, int(shingle), side="left"
            ))
            if (
                pos < len(self.posting_unique_shingles)
                and int(self.posting_unique_shingles[pos]) == int(shingle)
            ):
                left = int(self.posting_offsets[pos])
                right = int(self.posting_offsets[pos + 1])
                if right > left:
                    parts.append(self.posting_windows[left:right])
        if not parts:
            empty = np.empty(0, dtype=np.uint32)
            return empty, np.empty(0, dtype=np.uint32)
        candidate_ids, intersections = np.unique(
            np.concatenate(parts), return_counts=True
        )
        del parts
        return candidate_ids, intersections

    def _verify_candidates(
        self,
        candidate_ids: np.ndarray,
        query_shingles: np.ndarray,
        intersections: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        if not candidate_ids.size:
            return 0.0, np.empty(0, dtype=np.uint32)
        if intersections is None:
            exact_ids, exact_intersections = self._exact_candidate_ids(query_shingles)
            left = np.searchsorted(exact_ids, candidate_ids)
            intersections = np.zeros(candidate_ids.size, dtype=np.uint32)
            valid = left < len(exact_ids)
            candidate_positions = np.flatnonzero(valid)
            if candidate_positions.size:
                exact_positions = left[candidate_positions]
                equal = (
                    exact_ids[exact_positions] == candidate_ids[candidate_positions]
                )
                equal_positions = candidate_positions[equal]
                equal_exact_positions = exact_positions[equal]
                intersections[equal_positions] = exact_intersections[
                    equal_exact_positions
                ]
        denominators = (
            query_shingles.size
            + self.window_lengths[candidate_ids].astype(np.int64)
            - intersections
        )
        similarities = intersections / denominators
        max_score = float(similarities.max()) if similarities.size else 0.0
        best_ids = candidate_ids[similarities == max_score]
        return max_score, best_ids.astype(np.uint32, copy=False)

    def _score_with_diagnostics(self, query_text: str):
        """Return max exact Jaccard, unique evaluated candidate count, and best IDs."""
        query_tokens = normalize_text(query_text)
        if self.shingle_n > 1 and 0 < len(query_tokens) < self.shingle_n:
            if len(query_tokens) == self.shingle_n - 1:
                short_hash = int(
                    _document_shingles(query_tokens, self.shingle_n - 1)[0]
                )
                left, right = self._matching_postings(
                    self.short_posting_shingles, short_hash
                )
                matching_ids = np.unique(self.short_posting_windows[left:right])
            else:
                matching = []
                query_tuple = tuple(query_tokens)
                window_id = 0
                for document in self._source_corpus:
                    words = normalize_text(document)
                    for start in _window_starts(
                        len(words), self.window_words, self.window_stride
                    ):
                        window = words[start:start + self.window_words]
                        if any(
                            tuple(window[pos:pos + len(query_tuple)]) == query_tuple
                            for pos in range(len(window) - len(query_tuple) + 1)
                        ):
                            matching.append(window_id)
                        window_id += 1
                matching_ids = np.asarray(matching, dtype=np.uint32)
            return (
                1.0 if matching_ids.size else 0.0,
                int(matching_ids.size),
                matching_ids,
                np.empty(0, dtype=np.uint32),
            )
        query_shingles = np.fromiter(
            self.shingle(query_text, self.shingle_n), dtype=np.uint64
        )
        if query_shingles.size == 0:
            empty = np.empty(0, dtype=np.uint32)
            return 0.0, 0, empty, empty
        query_shingles.sort()
        signature = self.compute_signature(query_shingles)
        band_keys = self._window_band_keys(signature)

        lsh_parts = []
        for band_idx, key in enumerate(band_keys):
            left, right = self._matching_postings(
                self.bucket_keys[band_idx], int(key)
            )
            if right > left:
                lsh_parts.append(self.bucket_windows[band_idx][left:right])
        lsh_ids = (
            np.unique(np.concatenate(lsh_parts))
            if lsh_parts
            else np.empty(0, dtype=np.uint32)
        )
        del lsh_parts

        exact_ids, exact_intersections = self._exact_candidate_ids(query_shingles)

        if self.retrieval_mode == "exact":
            candidate_ids = exact_ids
            candidate_intersections = exact_intersections
        elif self.retrieval_mode == "pure-lsh":
            candidate_ids = lsh_ids
            candidate_intersections = None
        else:
            candidate_ids = (
                np.union1d(exact_ids, lsh_ids)
                if lsh_ids.size
                else exact_ids
            )
            candidate_intersections = None

        if self.retrieval_mode == "exact":
            denominators = (
                query_shingles.size
                + self.window_lengths[candidate_ids].astype(np.int64)
                - candidate_intersections
            )
            similarities = np.divide(
                candidate_intersections,
                denominators,
                out=np.zeros(len(denominators), dtype=np.float64),
                where=denominators > 0,
            )
            max_score = float(similarities.max()) if similarities.size else 0.0
            best_ids = (
                candidate_ids[similarities == max_score]
                if max_score > 0.0
                else np.empty(0, dtype=np.uint32)
            )
        else:
            max_score, best_ids = self._verify_candidates(
                candidate_ids, query_shingles, candidate_intersections
            )

        candidate_count = int(candidate_ids.size)
        return (
            max_score,
            candidate_count,
            best_ids.astype(np.uint32, copy=False),
            lsh_ids,
        )

    def score_with_details(self, query_text: str):
        return self._score_with_diagnostics(query_text)[:3]

    def score(self, query_text: str) -> float:
        return self.score_with_details(query_text)[0]

    def score_batch(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self.score(q) for q in queries], dtype=np.float64)


class BruteForceJaccardBaseline:
    """Exact scan over a compact window array, without retrieval postings."""

    def __init__(self, shingle_n=5, window_words=80, window_stride=40):
        self.shingle_n = shingle_n
        self.window_words = window_words
        self.window_stride = window_stride
        self.corpus = None
        self.window_shingles = np.empty((0, 0), dtype=np.uint64)
        self.window_lengths = np.empty(0, dtype=np.uint16)
        self.index_build_seconds = 0.0

    def fit(self, corpus: Sequence[str]):
        started = time.perf_counter()
        self.corpus = corpus
        window_count = sum(
            len(_window_starts(len(normalize_text(text)), self.window_words, self.window_stride))
            for text in corpus
        )
        max_shingles = max(1, self.window_words - self.shingle_n + 1)
        self.window_shingles = np.zeros(
            (window_count, max_shingles), dtype=np.uint64
        )
        self.window_lengths = np.zeros(window_count, dtype=np.uint16)
        window_id = 0
        for text in corpus:
            tokens = normalize_text(text)
            doc_shingles = _document_shingles(tokens, self.shingle_n)
            for start in _window_starts(
                len(tokens), self.window_words, self.window_stride
            ):
                word_end = min(start + self.window_words, len(tokens))
                if word_end - start < self.shingle_n:
                    shingles = _document_shingles(
                        tokens[start:word_end], self.shingle_n
                    )
                else:
                    shingle_end = word_end - self.shingle_n + 1
                    shingles = np.unique(doc_shingles[start:shingle_end])
                self.window_lengths[window_id] = shingles.size
                self.window_shingles[window_id, :shingles.size] = shingles
                window_id += 1
        self.index_build_seconds = time.perf_counter() - started
        return self

    def score_batch_with_details(self, queries: Sequence[str]):
        if self.corpus is None:
            raise RuntimeError("Call fit(corpus) before scoring")
        results = []
        best_window_ids = []
        width = self.window_shingles.shape[1]
        valid_positions = np.arange(width)
        for query in queries:
            query_tokens = normalize_text(query)
            if self.shingle_n > 1 and 0 < len(query_tokens) < self.shingle_n:
                query_tuple = tuple(query_tokens)
                matching = []
                window_id = 0
                for text in self.corpus:
                    words = normalize_text(text)
                    for start in _window_starts(
                        len(words), self.window_words, self.window_stride
                    ):
                        window = words[start:start + self.window_words]
                        if any(
                            tuple(window[pos:pos + len(query_tuple)]) == query_tuple
                            for pos in range(len(window) - len(query_tuple) + 1)
                        ):
                            matching.append(window_id)
                        window_id += 1
                results.append(1.0 if matching else 0.0)
                best_window_ids.append(np.asarray(matching, dtype=np.uint32))
                continue

            query_shingles = np.fromiter(
                SlidingMinHashLSH.shingle(query, self.shingle_n), dtype=np.uint64
            )
            if query_shingles.size == 0:
                results.append(0.0)
                best_window_ids.append(np.empty(0, dtype=np.uint32))
                continue
            intersections = np.zeros(len(self.window_lengths), dtype=np.uint16)
            for start in range(0, len(self.window_lengths), 8192):
                end = min(start + 8192, len(self.window_lengths))
                block = self.window_shingles[start:end]
                matched = np.isin(block, query_shingles)
                matched &= (
                    valid_positions[None, :]
                    < self.window_lengths[start:end, None]
                )
                intersections[start:end] = matched.sum(axis=1)
            unions = (
                query_shingles.size + self.window_lengths.astype(np.int64)
                - intersections.astype(np.int64)
            )
            scores = np.divide(
                intersections,
                unions,
                out=np.zeros(len(unions), dtype=np.float64),
                where=unions > 0,
            )
            best_score = float(scores.max()) if scores.size else 0.0
            results.append(best_score)
            best_window_ids.append(
                np.flatnonzero(scores == best_score).astype(np.uint32)
                if best_score > 0.0 else np.empty(0, dtype=np.uint32)
            )
        return (
            np.asarray(results, dtype=np.float64),
            best_window_ids,
            len(self.window_lengths),
        )

    def score(self, query_text: str) -> float:
        return float(self.score_batch_with_details([query_text])[0][0])


def benchmark_lsh_vs_bruteforce(
    corpus,
    queries,
    sizes=(1000, 2000, 4000, 8000),
    *,
    shingle_n=5,
    num_perm=128,
    bands=32,
    window_words=80,
    window_stride=40,
    seed=42,
    query_count=8,
    progress_interval=1000,
    return_largest_index=False,
    retrieval_mode="hybrid",
):
    """Benchmark sequential compact exact scans and LSH indexes at each size."""
    results = []
    selected_queries = list(queries[:min(query_count, len(queries))])
    largest_index = None
    for size in sizes:
        actual = corpus[:size]
        if not actual:
            continue
        with PeakRssMonitor() as brute_memory:
            brute = BruteForceJaccardBaseline(
                shingle_n=shingle_n,
                window_words=window_words,
                window_stride=window_stride,
            ).fit(actual)
            brute_build_seconds = brute.index_build_seconds
            brute_latencies = []
            brute_score_list = []
            brute_best_ids_list = []
            for query in selected_queries:
                started = time.perf_counter()
                details = brute.score_batch_with_details([query])
                score = float(details[0][0])
                ids = details[1][0]
                brute_latencies.append((time.perf_counter() - started) * 1000)
                brute_score_list.append(score)
                brute_best_ids_list.append(ids)
            brute_seconds = sum(value / 1000.0 for value in brute_latencies)
            brute_peak = brute_memory.peak_gib
        del brute
        gc.collect()

        detector = SlidingMinHashLSH(
            shingle_n=shingle_n,
            num_perm=num_perm,
            bands=bands,
            window_words=window_words,
            window_stride=window_stride,
            seed=seed,
            progress_interval=progress_interval,
            retrieval_mode=retrieval_mode,
        )
        detector.fit(actual)
        lsh_latencies = []
        lsh_details = []
        for query in selected_queries:
            started = time.perf_counter()
            details = detector._score_with_diagnostics(query)
            lsh_latencies.append((time.perf_counter() - started) * 1000)
            lsh_details.append(details)

        recalls = []
        lsh_bucket_recalls = []
        for (lsh_score, _, lsh_best_ids, lsh_bucket_ids), brute_score, brute_ids in zip(
            lsh_details,
            brute_score_list,
            brute_best_ids_list,
        ):
            if brute_score <= 0.0:
                recalls.append(1.0)
                lsh_bucket_recalls.append(1.0)
            elif lsh_score + 1e-12 < brute_score:
                recalls.append(0.0)
                lsh_bucket_recalls.append(0.0)
            else:
                target = set(map(int, brute_ids))
                retrieved = set(map(int, lsh_best_ids))
                recalls.append(len(target & retrieved) / max(1, len(target)))
                buckets = set(map(int, lsh_bucket_ids))
                lsh_bucket_recalls.append(len(target & buckets) / max(1, len(target)))

        candidate_ratios = [
            1.0 - details[1] / max(1, detector.num_windows)
            for details in lsh_details
        ]
        row = {
            "corpus_size": int(size),
            "num_windows": int(detector.num_windows),
            "query_count": len(selected_queries),
            "index_build_seconds": float(detector.index_build_seconds),
            "brute_index_build_seconds": float(brute_build_seconds),
            "lsh_mean_ms": float(np.mean(lsh_latencies)) if lsh_latencies else 0.0,
            "lsh_median_ms": float(np.median(lsh_latencies)) if lsh_latencies else 0.0,
            "lsh_p95_ms": float(np.percentile(lsh_latencies, 95)) if lsh_latencies else 0.0,
            "lsh_qps": float(1000.0 / np.mean(lsh_latencies)) if lsh_latencies and np.mean(lsh_latencies) > 0 else 0.0,
            "brute_mean_ms": float(np.mean(brute_latencies)) if brute_latencies else 0.0,
            "brute_median_ms": float(np.median(brute_latencies)) if brute_latencies else 0.0,
            "brute_p95_ms": float(np.percentile(brute_latencies, 95)) if brute_latencies else 0.0,
            "brute_qps": float(len(selected_queries) * 1000.0 / (brute_seconds * 1000.0)) if brute_seconds > 0 else 0.0,
            "brute_scan_seconds": float(brute_seconds),
            "candidate_reduction_ratio": float(np.mean(candidate_ratios)) if candidate_ratios else 0.0,
            "unique_candidates_mean": float(np.mean([details[1] for details in lsh_details])) if lsh_details else 0.0,
            "empty_candidate_rate": float(np.mean([details[1] == 0 for details in lsh_details])) if lsh_details else 0.0,
            "retrieval_recall": float(np.mean(recalls)) if recalls else 1.0,
            "lsh_bucket_recall": float(np.mean(lsh_bucket_recalls)) if lsh_bucket_recalls else 1.0,
            "peak_ram_gib": float(max(
                detector.peak_rss_gib, brute_peak, current_rss_gib()
            )),
        }
        results.append(row)
        del brute_score_list, brute_best_ids_list, lsh_details, lsh_latencies
        gc.collect()

        if return_largest_index and size == max(sizes):
            largest_index = detector
        else:
            del detector
        LOGGER.info(
            "LSH benchmark size=%d windows=%d build=%.1fs query=%.3fms "
            "brute=%.3fms candidates_pruned=%.6f recall=%.4f "
            "bucket_recall=%.4f peak_RSS=%.2fGiB",
            row["corpus_size"],
            row["num_windows"],
            row["index_build_seconds"],
            row["lsh_mean_ms"],
            row["brute_mean_ms"],
            row["candidate_reduction_ratio"],
            row["retrieval_recall"],
            row["lsh_bucket_recall"],
            row["peak_ram_gib"],
        )
    if return_largest_index:
        return results, largest_index
    return results
