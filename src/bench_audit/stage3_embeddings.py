import gc
import logging
import time

import numpy as np

from .resources import current_rss_gib
from .stage2_minhash_lsh import iter_sliding_windows

LOGGER = logging.getLogger(__name__)

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except Exception:
    faiss = None
    SentenceTransformer = None


class DenseEmbeddingDetector:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", window_words=80,
                 window_stride=40, batch_size=64, device=None):
        self.model_name = model_name
        self.window_words = window_words
        self.window_stride = window_stride
        self.batch_size = batch_size
        if device:
            self.device = device
        else:
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        self.model = None
        self.index = None

    def fit(self, corpus: list[str]):
        if SentenceTransformer is None or faiss is None:
            raise RuntimeError("sentence-transformers and faiss-cpu are required")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.index = None
        pending = []
        indexed_windows = 0
        started = time.perf_counter()

        def encode_pending():
            nonlocal indexed_windows
            if not pending:
                return
            embeddings = self.model.encode(
                pending,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32", copy=False)
            if self.index is None:
                self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
            indexed_windows += len(pending)
            pending.clear()
            del embeddings

        for doc_index, doc in enumerate(corpus, start=1):
            pending.extend(
                " ".join(window)
                for window in iter_sliding_windows(
                    doc, self.window_words, self.window_stride
                )
            )
            if len(pending) >= self.batch_size:
                encode_pending()
            if doc_index % 1000 == 0:
                LOGGER.info(
                    "Stage 3 embedded %d docs: elapsed=%.1fs indexed_windows=%d RSS=%.2f GiB",
                    doc_index,
                    time.perf_counter() - started,
                    indexed_windows,
                    current_rss_gib(),
                )
        encode_pending()
        if self.index is None:
            raise RuntimeError("Embedding corpus produced no chunks")
        LOGGER.info(
            "Stage 3 index ready: docs=%d windows=%d elapsed=%.1fs RSS=%.2f GiB",
            len(corpus), indexed_windows, time.perf_counter()-started, current_rss_gib(),
        )
        return self

    def score(self, query_text: str) -> float:
        if self.model is None or self.index is None:
            return 0.0
        embedding = self.model.encode(
            [query_text], normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")
        k = min(5, self.index.ntotal)
        similarities, _ = self.index.search(embedding, k)
        return float(np.clip(np.max(similarities), 0.0, 1.0))

    def score_batch(self, queries: list[str]) -> np.ndarray:
        if self.model is None or self.index is None:
            return np.zeros(len(queries), dtype=np.float64)
        embeddings = self.model.encode(
            queries, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False
        ).astype("float32")
        k = min(5, self.index.ntotal)
        similarities, _ = self.index.search(embeddings, k)
        return np.clip(np.max(similarities, axis=1), 0.0, 1.0)

    def release(self):
        self.index = None
        self.model = None
        gc.collect()
