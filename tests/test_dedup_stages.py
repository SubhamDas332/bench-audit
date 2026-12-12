import numpy as np
import pytest

from bench_audit.stage1_ngram import normalize_text, extract_ngrams
from bench_audit.stage2_minhash_lsh import (
    SlidingMinHashLSH,
    BruteForceJaccardBaseline,
    _modular_multiply_61,
    benchmark_lsh_vs_bruteforce,
)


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


def test_modular_multiply_avoids_uint64_overflow():
    prime = (1 << 61) - 1
    a = np.array([prime - 1, prime - 17, 1_234_567_890_123], dtype=np.uint64)[:, None]
    x = np.array([prime - 3, prime - 29, 9_876_543_210], dtype=np.uint64)[None, :]
    actual = _modular_multiply_61(a, x)
    expected = np.asarray([
        [(int(left) * int(right)) % prime for right in x[0]]
        for left in a[:, 0]
    ], dtype=np.uint64)
    np.testing.assert_array_equal(actual, expected)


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


def test_compact_lsh_matches_bruteforce_with_identical_windows():
    corpus = [
        "alpha beta gamma delta epsilon zeta eta theta",
        "unrelated words appear throughout this short source document",
        "alpha beta gamma delta epsilon in a second overlapping context",
    ]
    queries = [
        "alpha beta gamma delta epsilon",
        "unseen terms never found in the original corpus",
        "alpha",
    ]
    detector = SlidingMinHashLSH(
        shingle_n=3, num_perm=32, bands=16,
        window_words=5, window_stride=2, seed=10,
    ).fit(corpus)
    baseline = BruteForceJaccardBaseline(
        shingle_n=3, window_words=5, window_stride=2,
    ).fit(corpus)
    baseline_scores, baseline_best, window_count = baseline.score_batch_with_details(queries)
    details = [detector.score_with_details(query) for query in queries]
    np.testing.assert_allclose([row[0] for row in details], baseline_scores)
    assert detector.num_windows == window_count
    assert details[0][1] > 0
    assert details[1][1] == 0
    assert details[2][0] == 1.0
    assert details[2][1] > 0
    for (_, _, retrieved_best), expected_best in zip(details, baseline_best):
        assert set(retrieved_best.tolist()) == set(expected_best.tolist())
    assert not hasattr(detector, "chunk_shingles")
    assert not hasattr(detector, "chunk_text")
    assert not hasattr(detector, "exact_shingle_index")


def test_scaling_benchmark_reports_recall_and_resource_fields():
    corpus = [
        "one two three four five six seven eight",
        "three four five six seven eight nine ten",
    ]
    result = benchmark_lsh_vs_bruteforce(
        corpus, ["one two three four five"], sizes=[1, 2],
        shingle_n=2, num_perm=16, bands=8,
        window_words=5, window_stride=3, query_count=1,
    )
    assert [row["corpus_size"] for row in result] == [1, 2]
    for row in result:
        assert row["index_build_seconds"] >= 0
        assert row["brute_index_build_seconds"] >= 0
        assert row["lsh_mean_ms"] >= 0
        assert row["brute_mean_ms"] >= 0
        assert row["candidate_reduction_ratio"] <= 1
        assert row["retrieval_recall"] == 1
        assert row["lsh_bucket_recall"] >= 0
        assert row["peak_ram_gib"] > 0


def test_exact_and_hybrid_retrieval_modes_match_bruteforce():
    corpus = [
        "alpha beta gamma delta epsilon zeta eta theta",
        "gamma delta epsilon zeta eta theta iota kappa",
        "unrelated words for a second document",
    ]
    queries = [
        "alpha beta gamma delta epsilon",
        "gamma delta epsilon zeta",
        "completely absent query",
    ]
    baseline = BruteForceJaccardBaseline(
        shingle_n=3, window_words=5, window_stride=2,
    ).fit(corpus)
    baseline_scores, _, window_count = baseline.score_batch_with_details(queries)

    for mode in ("exact", "hybrid"):
        detector = SlidingMinHashLSH(
            shingle_n=3, num_perm=32, bands=16,
            window_words=5, window_stride=2, seed=10,
            retrieval_mode=mode,
        ).fit(corpus)
        scores = np.asarray([
            detector.score(query) for query in queries
        ])
        np.testing.assert_allclose(scores, baseline_scores)
        assert detector.num_windows == window_count


def test_randomized_exact_retrieval_matches_bruteforce():
    rng = np.random.default_rng(123)
    vocabulary = [f"w{i}" for i in range(30)]
    for shingle_n in (2, 3, 5):
        corpus = [
            " ".join(rng.choice(vocabulary, size=18, replace=True))
            for _ in range(12)
        ]
        queries = [
            " ".join(rng.choice(vocabulary, size=10, replace=True))
            for _ in range(8)
        ]
        detector = SlidingMinHashLSH(
            shingle_n=shingle_n, num_perm=32, bands=16,
            window_words=8, window_stride=3, seed=2026,
            retrieval_mode="exact",
        ).fit(corpus)
        baseline = BruteForceJaccardBaseline(
            shingle_n=shingle_n, window_words=8, window_stride=3,
        ).fit(corpus)
        indexed_scores = np.asarray([detector.score(q) for q in queries])
        brute_scores, _, _ = baseline.score_batch_with_details(queries)
        np.testing.assert_allclose(indexed_scores, brute_scores)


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
