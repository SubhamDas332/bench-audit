import numpy as np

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
        chunks = []
        for doc in corpus:
            words = doc.split()
            if len(words) <= self.window_words:
                chunks.append(doc)
            else:
                chunks.extend(" ".join(words[i:i+self.window_words])
                              for i in range(0, len(words)-self.window_words+1, self.window_stride))
        if not chunks:
            raise RuntimeError("Embedding corpus produced no chunks")
        embeddings = self.model.encode(
            chunks, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True
        ).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks = chunks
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
