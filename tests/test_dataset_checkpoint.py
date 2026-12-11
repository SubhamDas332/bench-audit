from bench_audit import dataset_builder
from bench_audit.config import AuditConfig


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def __len__(self):
        return len(self.rows)


def test_dataset_checkpoint_round_trip_skips_remote_load(monkeypatch, tmp_path):
    corpus = FakeDataset([
        {"text": f"FineWeb document {i}. " + ("source words " * 40)}
        for i in range(4)
    ])
    benchmark = FakeDataset([
        {
            "question": f"Question {i} asks which answer is correct?",
            "choices": [f"option {i}-{choice}" for choice in range(4)],
            "answer": i % 4,
            "subject": "test_subject",
        }
        for i in range(8)
    ])

    def fake_load_dataset(name, *args, **kwargs):
        if name == "HuggingFaceFW/fineweb":
            return corpus
        if name == "cais/mmlu":
            return benchmark
        raise AssertionError(f"Unexpected dataset: {name}")

    monkeypatch.setattr(dataset_builder, "load_dataset", fake_load_dataset)
    config = AuditConfig(
        num_corpus_docs=4,
        num_eval_items=8,
        leaks_per_type=1,
        output_dir=str(tmp_path / "reports"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )
    first_corpus, first_truth = dataset_builder.build_real_datasets(
        config, str(tmp_path / "reports"), str(tmp_path / "checkpoints")
    )

    def unexpected_download(*args, **kwargs):
        raise AssertionError("A valid dataset checkpoint should avoid downloading")

    monkeypatch.setattr(dataset_builder, "load_dataset", unexpected_download)
    second_corpus, second_truth = dataset_builder.build_real_datasets(
        config, str(tmp_path / "reports"), str(tmp_path / "checkpoints")
    )
    assert second_corpus == first_corpus
    assert second_truth["formatted_text"].tolist() == first_truth["formatted_text"].tolist()
    assert second_truth.attrs["corpus_sha256"] == first_truth.attrs["corpus_sha256"]
