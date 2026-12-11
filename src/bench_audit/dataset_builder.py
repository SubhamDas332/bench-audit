import json
import hashlib
import logging
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

from .resources import current_rss_gib

LOGGER = logging.getLogger(__name__)


def _dataset_cache_signature(config):
    keys = (
        "seed", "corpus_dataset", "corpus_config", "num_corpus_docs",
        "eval_dataset", "num_eval_items", "leaks_per_type", "val_ratio",
    )
    return {key: getattr(config, key) for key in keys}


def _write_truth_table(df, report_dir):
    truth = df[[
        "item_id", "subject", "split", "leak_type", "is_contaminated",
        "injected_doc_id", "question", "choices_json", "answer_idx", "formatted_text"
    ]]
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth.to_csv(out / "ground_truth.csv", index=False)
    with (out / "ground_truth.jsonl").open("w", encoding="utf-8") as handle:
        for record in truth.to_dict(orient="records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_dataset_cache(cache_dir, signature, report_dir):
    manifest_path = cache_dir / "dataset_manifest.json"
    corpus_path = cache_dir / "corpus.jsonl"
    evaluation_path = cache_dir / "evaluation.jsonl"
    if not (manifest_path.is_file() and corpus_path.is_file() and evaluation_path.is_file()):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("signature") != signature:
        return None
    corpus = []
    digest = hashlib.sha256()
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)
            corpus.append(text)
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
    if digest.hexdigest() != manifest.get("corpus_sha256"):
        LOGGER.warning("Dataset checkpoint corpus checksum mismatch; rebuilding it")
        return None
    df = pd.read_json(evaluation_path, lines=True)
    df["choices"] = df["choices"].apply(list)
    df["is_contaminated"] = df["is_contaminated"].astype(int)
    df["injected_doc_id"] = df["injected_doc_id"].astype(int)
    df["answer_idx"] = df["answer_idx"].astype(int)
    df.attrs["corpus_sha256"] = digest.hexdigest()
    _write_truth_table(df, report_dir)
    LOGGER.info(
        "Loaded dataset checkpoint: docs=%d eval_items=%d RSS=%.2f GiB",
        len(corpus), len(df), current_rss_gib(),
    )
    return corpus, df

def _format_mmlu(row):
    choices = list(row["choices"])
    if len(choices) != 4:
        return None
    question = str(row["question"]).strip()
    return f"{question} (A) {choices[0]} (B) {choices[1]} (C) {choices[2]} (D) {choices[3]}"


def _lexical_paraphrase(text: str, rng: random.Random) -> str:
    replacements = {
        "which": "what", "following": "listed", "statement": "claim",
        "best": "most suitable", "answer": "response", "correct": "accurate",
        "choose": "select", "one": "single", "about": "regarding",
        "is": "represents", "of": "for", "and": "along with",
    }
    words = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", text)
    out = []
    for token in words:
        low = token.lower()
        replacement = replacements.get(low)
        out.append(replacement if replacement and rng.random() < 0.65 else token)
    paraphrase = "".join(out)
    paraphrase = paraphrase.replace(" .", ".").replace(" ,", ",")
    return paraphrase


def _noise(text: str, rng: random.Random) -> str:
    words = text.replace("\n", " ").split()
    keep = [w for w in words if rng.random() >= 0.15]
    for i in range(len(keep) - 1):
        if rng.random() < 0.12:
            keep[i], keep[i + 1] = keep[i + 1], keep[i]
    if keep:
        for i in range(0, len(keep), 17):
            keep[i] = keep[i].lower()
        keep[-1] = keep[-1].replace(".", "...")
    return " ".join(keep)


def build_real_datasets(config, report_dir: str = "reports", cache_dir=None):
    """Download real FineWeb/MMLU data and create contaminated corpus plus truth table."""
    cache_path = Path(cache_dir) if cache_dir else None
    cache_signature = _dataset_cache_signature(config)
    if cache_path is not None:
        cached = _load_dataset_cache(cache_path, cache_signature, report_dir)
        if cached is not None:
            return cached

    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)

    corpus_ds = load_dataset(
        config.corpus_dataset, config.corpus_config,
        split="train", streaming=True
    )
    corpus_docs = []
    started = time.perf_counter()
    for row in corpus_ds:
        text = str(row.get("text", "")).strip()
        if 250 <= len(text) <= 4000:
            corpus_docs.append(text)
            if len(corpus_docs) % 1000 == 0:
                LOGGER.info(
                    "Downloaded %d corpus docs: elapsed=%.1fs RSS=%.2f GiB",
                    len(corpus_docs), time.perf_counter()-started, current_rss_gib(),
                )
        if len(corpus_docs) >= config.num_corpus_docs:
            break
    if len(corpus_docs) < config.num_corpus_docs:
        raise RuntimeError(
            f"FineWeb stream yielded only {len(corpus_docs)} usable docs; "
            f"requested {config.num_corpus_docs}"
        )

    mmlu = load_dataset(config.eval_dataset, "all", split="test")
    indices = np_rng.permutation(len(mmlu)).tolist()
    eval_rows = []
    for idx in indices:
        row = mmlu[int(idx)]
        formatted = _format_mmlu(row)
        if formatted:
            eval_rows.append({
                "item_id": len(eval_rows),
                "subject": str(row["subject"]),
                "question": str(row["question"]),
                "choices": list(row["choices"]),
                "answer_idx": int(row["answer"]),
                "formatted_text": formatted,
            })
        if len(eval_rows) >= config.num_eval_items:
            break
    if len(eval_rows) < config.num_eval_items:
        raise RuntimeError(
            f"MMLU test split yielded only {len(eval_rows)} complete items; "
            f"requested {config.num_eval_items}"
        )

    class_names = ["exact", "buried", "noisy", "paraphrased"]
    contaminated_count = config.leaks_per_type * 4
    contaminated_indices = rng.sample(range(len(eval_rows)), contaminated_count)
    type_assignments = {}
    cursor = 0
    for leak_type in class_names:
        for _ in range(config.leaks_per_type):
            type_assignments[contaminated_indices[cursor]] = leak_type
            cursor += 1

    # Stratified 25/75 split: five classes, including clean.
    df = pd.DataFrame(eval_rows)
    df["leak_type"] = "clean"
    df["is_contaminated"] = 0
    df["injected_doc_id"] = -1
    df["split"] = ""
    for idx, leak_type in type_assignments.items():
        df.at[idx, "leak_type"] = leak_type
        df.at[idx, "is_contaminated"] = 1

    split_rng = np.random.default_rng(config.seed)
    for class_name in class_names + ["clean"]:
        positions = np.flatnonzero(df["leak_type"].to_numpy() == class_name).tolist()
        split_rng.shuffle(positions)
        val_count = int(round(len(positions) * config.val_ratio))
        for pos in positions[:val_count]:
            df.at[pos, "split"] = "val"
        for pos in positions[val_count:]:
            df.at[pos, "split"] = "test"

    available_doc_ids = rng.sample(range(len(corpus_docs)), contaminated_count)
    for offset, idx in enumerate(contaminated_indices):
        leak_type = type_assignments[idx]
        doc_id = available_doc_ids[offset]
        text = str(df.at[idx, "formatted_text"])
        original_doc = corpus_docs[doc_id]
        if leak_type == "exact":
            corpus_docs[doc_id] = text
        elif leak_type == "buried":
            words = original_doc.split()
            paragraphs = " ".join(words[: max(1, len(words) // 2)])
            corpus_docs[doc_id] = f"{paragraphs}\n\n{text}\n\n" + original_doc[len(paragraphs):]
        elif leak_type == "noisy":
            injected = _noise(text, rng)
            corpus_docs[doc_id] = original_doc[:len(original_doc)//2] + "\n\n" + injected + "\n\n" + original_doc[len(original_doc)//2:]
        else:
            injected = _lexical_paraphrase(text, rng)
            corpus_docs[doc_id] = original_doc[:len(original_doc)//2] + "\n\n" + injected + "\n\n" + original_doc[len(original_doc)//2:]
        df.at[idx, "injected_doc_id"] = doc_id

    df["choices_json"] = df["choices"].apply(lambda c: json.dumps(c, ensure_ascii=False))
    corpus_digest = hashlib.sha256()
    for text in corpus_docs:
        corpus_digest.update(text.encode("utf-8"))
        corpus_digest.update(b"\0")
    df.attrs["corpus_sha256"] = corpus_digest.hexdigest()
    _write_truth_table(df, report_dir)

    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)
        corpus_tmp = cache_path / "corpus.jsonl.tmp"
        evaluation_tmp = cache_path / "evaluation.jsonl.tmp"
        with corpus_tmp.open("w", encoding="utf-8") as handle:
            for text in corpus_docs:
                handle.write(json.dumps(text, ensure_ascii=False) + "\n")
        df.to_json(evaluation_tmp, orient="records", lines=True, force_ascii=False)
        corpus_tmp.replace(cache_path / "corpus.jsonl")
        evaluation_tmp.replace(cache_path / "evaluation.jsonl")
        manifest_tmp = cache_path / "dataset_manifest.json.tmp"
        manifest_tmp.write_text(json.dumps({
            "signature": cache_signature,
            "corpus_sha256": corpus_digest.hexdigest(),
            "corpus_docs": len(corpus_docs),
            "eval_items": len(df),
        }, indent=2), encoding="utf-8")
        manifest_tmp.replace(cache_path / "dataset_manifest.json")
    return corpus_docs, df
