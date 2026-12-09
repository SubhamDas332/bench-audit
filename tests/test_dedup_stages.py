import numpy as np
import pytest

from bench_audit.stage1_ngram import normalize_text, extract_ngrams, ExactNgramDetector
from bench_audit.stage2_minhash_lsh import SlidingMinHashLSH


def test_normalization_and_ngram_extraction():
    assert normalize_text("Hello,  WORLD! 42") == ["hello", "world", "42"]
    assert extract_ngrams(["a", "b", "c"], 2) == {"a b", "b c"}


def test_minhash_jaccard_estimate_within_standard_error():
    lsh = SlidingMinHashLSH(num_perm=128, bands=32, seed=7)
    set_a = {hash(("a", i)) & ((1 << 61)-1) for i in range(40)}
    set_b = set_a.copy()
    set_b.update({hash(("b", i)) & ((1 << 61)-1) for i in range(10)})
    sig_a = lsh.compute_signature(set_a)
    sig_b = lsh.compute_signature(set_b)
    estimate = float(np.mean(sig_a == sig_b))
    true = len(set_a & set_b)/len(set_a | set_b)
    assert abs(estimate-true) <= 1/np.sqrt(128) + 0.03


def test_lsh_bucket_collision_recall():
    lsh = SlidingMinHashLSH(seed=42).fit(["alpha beta gamma delta epsilon"])
    score = lsh.score("alpha beta gamma delta epsilon")
    assert score >= 0.9


def test_sliding_window_recovers_buried_short_text():
    needle = "controlled benchmark contamination needle"
    document = " ".join(["ordinary"] + [str(i) for i in range(500)])
    document = document[:1500] + " " + needle + " " + document[1500:]
    lsh = SlidingMinHashLSH(window_words=80, window_stride=40).fit([document])
    assert lsh.score(needle) > 0.0


def test_dense_embedding_ranking_if_available():
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("faiss")
    from bench_audit.stage3_embeddings import DenseEmbeddingDetector
    detector = DenseEmbeddingDetector(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        window_words=80, window_stride=40, batch_size=8
    ).fit(["The capital of France is Paris.", "Quantum particles interact in a field.", "France's principal city is Paris."])
    paraphrase_score = detector.score("Paris is the capital city of France.")
    unrelated_score = detector.score("Riemannian manifolds use curvature.")
    assert paraphrase_score >= unrelated_score
