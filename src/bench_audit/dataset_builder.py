import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset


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


def build_real_datasets(config, report_dir: str = "reports"):
    """Download real FineWeb/MMLU data and create contaminated corpus plus truth table."""
    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)

    corpus_ds = load_dataset(
        config.corpus_dataset, config.corpus_config,
        split="train", streaming=True
    )
    corpus_docs = []
    seen_text = set()
    for row in corpus_ds:
        text = str(row.get("text", "")).strip()
        if 250 <= len(text) <= 4000 and text not in seen_text:
            corpus_docs.append(text)
            seen_text.add(text)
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
    return corpus_docs, df
