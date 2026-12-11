import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint_json(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_cache_key(stage_name, config, corpus_sha256, queries):
    return fingerprint_json({
        "stage": stage_name,
        "config": config,
        "corpus_sha256": corpus_sha256,
        "queries_sha256": fingerprint_json(queries),
    })


def load_array_checkpoint(path, key):
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    if not path.is_file() or not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("key") != key:
        return None
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def save_array_checkpoint(path, key, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary_path.replace(path)
    metadata_path = path.with_suffix(".json")
    metadata_tmp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    metadata_tmp.write_text(json.dumps({"key": key}, indent=2), encoding="utf-8")
    metadata_tmp.replace(metadata_path)
