import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench_audit.stage2_minhash_lsh import (
    SlidingMinHashLSH,
    benchmark_lsh_vs_bruteforce,
)


def main():
    parser = argparse.ArgumentParser(description="Profile Stage 2 retrieval modes")
    parser.add_argument("--corpus-size", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--output", default="reports/stage2_profile.json")
    args = parser.parse_args()

    corpus = [
        (
            f"alpha beta gamma delta epsilon zeta eta theta document_{index} "
            f"ordinary source passage {index % 97}"
        )
        for index in range(args.corpus_size)
    ]
    queries = [
        "alpha beta gamma delta epsilon zeta eta theta"
        if index % 4 == 0
        else f"ordinary source passage {index % 97}"
        for index in range(args.queries)
    ]

    payload = {"corpus_size": args.corpus_size, "query_count": args.queries, "modes": {}}
    for mode in ("exact", "pure-lsh", "hybrid"):
        detector = SlidingMinHashLSH(
            shingle_n=3,
            num_perm=32,
            bands=16,
            window_words=80,
            window_stride=40,
            seed=42,
            retrieval_mode=mode,
        ).fit(corpus)

        profiler = cProfile.Profile()
        started = time.perf_counter()
        profiler.enable()
        scores = [detector.score(query) for query in queries]
        profiler.disable()
        elapsed = time.perf_counter() - started

        stats = pstats.Stats(profiler)
        top = []
        for func, values in sorted(
            stats.stats.items(),
            key=lambda item: item[1][3],
            reverse=True,
        )[:12]:
            primitive_calls, total_calls, total_time, cumulative_time, _ = values
            top.append({
                "function": f"{Path(func[0]).name}:{func[1]}",
                "primitive_calls": primitive_calls,
                "total_calls": total_calls,
                "total_seconds": round(total_time, 6),
                "cumulative_seconds": round(cumulative_time, 6),
            })

        payload["modes"][mode] = {
            "mean_ms_query": elapsed * 1000.0 / max(1, len(queries)),
            "build_seconds": detector.index_build_seconds,
            "windows": detector.num_windows,
            "sample_scores": [float(score) for score in scores[:10]],
            "top_cprofile_calls": top,
        }

    benchmark = benchmark_lsh_vs_bruteforce(
        corpus,
        queries,
        sizes=[args.corpus_size],
        shingle_n=3,
        num_perm=32,
        bands=16,
        window_words=80,
        window_stride=40,
        seed=42,
        query_count=args.queries,
        progress_interval=1000,
        retrieval_mode="hybrid",
    )
    payload["brute_force_comparison"] = benchmark

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
