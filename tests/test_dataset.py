from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pfpred.dataset as dataset_module
from pfpred.config import load_config
from pfpred.dataset import (
    DatasetError,
    aligned_split_labels,
    dataset_summary,
    load_aspect_dataset,
)


def smoke_config(root: Path):
    return load_config(root / "configs" / "track_a.yaml", root=root)


def test_aligned_split_labels_is_independent_of_assignment_order() -> None:
    accessions = ["P1", "P2", "P3"]
    assignments = {
        "P3": {"split": "test"},
        "P1": {"split": "train"},
        "P2": {"split": "validation"},
    }
    assert aligned_split_labels(accessions, assignments) == ["train", "validation", "test"]


def test_aligned_split_labels_rejects_duplicate_missing_and_extra_ids() -> None:
    with pytest.raises(DatasetError, match="duplicates"):
        aligned_split_labels(["P1", "P1"], {"P1": {"split": "train"}})
    with pytest.raises(DatasetError, match="lack a split"):
        aligned_split_labels(["P1", "P2"], {"P1": {"split": "train"}})
    with pytest.raises(DatasetError, match="lack embeddings"):
        aligned_split_labels(["P1"], {"P1": {"split": "train"}, "P2": {"split": "test"}})
    with pytest.raises(DatasetError, match="invalid split label"):
        aligned_split_labels(["P1"], {"P1": {"split": "holdout"}})


def test_dataset_uses_aspect_specific_proteins_and_sparse_targets(
    track_a_smoke_root: Path,
) -> None:
    config = smoke_config(track_a_smoke_root)
    dataset = load_aspect_dataset(config, "MF", splits=("train", "validation"))
    assert dataset.terms == ("GO:0001", "GO:0002", "GO:0003", "GO:0004")
    assert dataset.term_support.tolist() == [6, 5, 5, 5]
    assert set(dataset.splits) == {"train", "validation"}

    train = dataset.splits["train"]
    assert train.accessions == tuple(f"T{i}" for i in range(1, 8))
    assert train.features.shape == (7, 4)
    assert train.features.dtype == np.float32
    assert train.targets.shape == (7, 4)
    assert int(train.targets.sum()) == 21
    assert train.counts["proteins_in_split"] == 8
    assert train.counts["proteins_with_aspect_labels"] == 8
    assert train.counts["proteins_dropped_zero_retained"] == 1
    assert train.counts["annotation_pairs_all"] == 23
    assert train.counts["annotation_pairs_covered"] == 21
    assert train.counts["coverage"] == pytest.approx(21 / 23)

    validation = dataset.splits["validation"]
    assert validation.accessions == ("V1", "V2")
    assert int(validation.targets.sum()) == 3
    assert validation.counts["proteins_dropped_zero_retained"] == 1
    assert validation.counts["coverage"] == pytest.approx(3 / 4)
    assert validation.truncated.tolist() == [False, True]


def test_test_split_has_expected_coverage_and_truncation(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    dataset = load_aspect_dataset(config, "F", splits=("test",))
    test = dataset.splits["test"]
    assert test.accessions == ("E1", "E2")
    assert int(test.targets.sum()) == 4
    assert test.counts["proteins_dropped_zero_retained"] == 1
    assert test.counts["annotation_pairs_all"] == 5
    assert test.counts["annotation_pairs_covered"] == 4
    assert test.truncated.tolist() == [False, True]


def test_training_load_never_requests_test_label_entries(
    track_a_smoke_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = smoke_config(track_a_smoke_root)
    captured: dict[str, set[str]] = {}
    real_loader = dataset_module.load_labels

    def spy(path, *, aspect, entries):
        captured["entries"] = set(entries)
        return real_loader(path, aspect=aspect, entries=entries)

    monkeypatch.setattr(dataset_module, "load_labels", spy)
    load_aspect_dataset(config, "MF", splits=("train", "validation"))
    assert "E1" not in captured["entries"]
    assert "E2" not in captured["entries"]
    assert "E3" not in captured["entries"]
    assert captured["entries"] == {f"T{i}" for i in range(1, 9)} | {"V1", "V2", "V3"}


def test_vocabulary_provenance_mismatch_is_rejected(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    vocabulary_path = config.paths.vocabulary
    payload = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    payload["provenance"]["split_sha256"] = "0" * 64
    vocabulary_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="provenance mismatch: split_sha256"):
        load_aspect_dataset(config, "MF", splits=("train",))


def test_dataset_summary_records_term_identity_and_coverage(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    dataset = load_aspect_dataset(config, "MF", splits=("train",))
    summary = dataset_summary(dataset)
    assert summary["vocabulary_size"] == 4
    assert len(summary["terms_sha256"]) == 64
    assert summary["term_support"] == {"min": 5, "median": 5.0, "max": 6}
    assert summary["splits"]["train"]["positive_pairs"] == 21
    assert dataset.provenance["embedding_cache"]["final"]["rows"] == 14
