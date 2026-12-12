from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pfpred.config import load_config
from pfpred.paths import sha256_file
from pfpred.training import RunError, run_evaluation, run_training


def smoke_config(root: Path):
    return load_config(root / "configs" / "track_a.yaml", root=root)


def model_arrays(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "model.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def test_training_records_all_lr_candidates_and_threshold_sweep(
    track_a_smoke_root: Path,
) -> None:
    run_dir = run_training(
        smoke_config(track_a_smoke_root), aspect="MF", model="lr", run_id="candidate-smoke"
    )
    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    assert len(training["candidates"]) == 4
    assert {(c["C"], c["class_weight"]) for c in training["candidates"]} == {
        (0.1, None),
        (0.1, "balanced"),
        (1.0, None),
        (1.0, "balanced"),
    }
    for candidate in training["candidates"]:
        assert "validation_macro_ap" in candidate
        assert "validation_macro_ap_min5" in candidate
        assert "validation_micro_ap" in candidate
        assert "nonconverged_terms" in candidate
    assert training["selected"]["C"] in {0.1, 1.0}
    assert training["convergence"]["all_terms_converged"] is True
    sweep = json.loads((run_dir / "threshold_sweep.json").read_text(encoding="utf-8"))["sweep"]
    assert [row["threshold"] for row in sweep] == [0.0, 0.25, 0.5, 0.75, 1.0]
    dataset = json.loads((run_dir / "dataset.json").read_text(encoding="utf-8"))
    assert dataset["splits"]["train"]["proteins"] == 7
    assert dataset["splits"]["validation"]["proteins"] == 2
    assert "test" not in dataset["splits"]


def test_lr_rerun_is_deterministic(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    first = run_training(config, aspect="MF", model="lr", run_id="deterministic-1")
    second = run_training(config, aspect="MF", model="lr", run_id="deterministic-2")
    first_arrays = model_arrays(first)
    second_arrays = model_arrays(second)
    assert first_arrays.keys() == second_arrays.keys()
    for key in first_arrays:
        np.testing.assert_array_equal(first_arrays[key], second_arrays[key])
    assert json.loads((first / "threshold.json").read_text()) == json.loads(
        (second / "threshold.json").read_text()
    )
    with (
        np.load(first / "scores_validation.npz") as a,
        np.load(second / "scores_validation.npz") as b,
    ):
        np.testing.assert_array_equal(a["scores"], b["scores"])


def test_existing_run_directory_is_not_overwritten(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    run_training(config, aspect="MF", model="lr", run_id="collision")
    with pytest.raises(RunError, match="already exists"):
        run_training(config, aspect="MF", model="lr", run_id="collision")


def mutate_only_test_labels(config) -> None:
    """Change test MF labels and refresh only the vocabulary's file digest."""
    annotation_path = config.paths.annotations
    with gzip.open(annotation_path, "rt", encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    replacement = {"E1": "GO:0003", "E2": "GO:0001", "E3": "GO:0004"}
    changed = []
    for line in lines:
        fields = line.rstrip("\n").split("\t")
        if fields[0] in replacement and fields[2] == "F":
            fields[1] = replacement[fields[0]]
            line = "\t".join(fields) + "\n"
        changed.append(line)
    with gzip.open(annotation_path, "wt", encoding="utf-8", newline="") as handle:
        handle.writelines(changed)
    vocabulary_path = config.paths.vocabulary
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    vocabulary["provenance"]["annotations_sha256"] = sha256_file(annotation_path)
    vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")


def test_test_labels_cannot_change_model_hyperparameters_or_threshold(
    track_a_smoke_root: Path,
) -> None:
    config = smoke_config(track_a_smoke_root)
    baseline = run_training(config, aspect="MF", model="lr", run_id="leak-baseline")
    baseline_arrays = model_arrays(baseline)
    baseline_threshold = json.loads((baseline / "threshold.json").read_text())
    baseline_training = json.loads((baseline / "training.json").read_text())
    mutate_only_test_labels(config)

    mutated = run_training(config, aspect="MF", model="lr", run_id="leak-mutated")
    mutated_arrays = model_arrays(mutated)
    assert baseline_arrays.keys() == mutated_arrays.keys()
    for key in baseline_arrays:
        np.testing.assert_array_equal(baseline_arrays[key], mutated_arrays[key])
    assert json.loads((mutated / "threshold.json").read_text()) == baseline_threshold
    mutated_training = json.loads((mutated / "training.json").read_text())
    assert {key: mutated_training["selected"][key] for key in ("C", "class_weight")} == {
        key: baseline_training["selected"][key] for key in ("C", "class_weight")
    }

    run_evaluation(mutated)
    assert json.loads((mutated / "threshold.json").read_text()) == baseline_threshold
    with np.load(mutated / "scores_test.npz", allow_pickle=False) as scores:
        assert scores["accessions"].tolist() == ["E1", "E2", "E3"]


def test_evaluation_rejects_drifted_embedding_cache(track_a_smoke_root: Path) -> None:
    from pfpred.features.cache import build_cache, validate_cache

    config = smoke_config(track_a_smoke_root)
    run_dir = run_training(config, aspect="MF", model="lr", run_id="drift-check")
    original_cache = config.paths.embeddings_cache
    identity = json.loads((original_cache / "manifest.json").read_text())["identity"]

    class DriftEmbedder:
        name = "fake"
        dim = 4

        def cache_key(self):
            return identity["embedder_key"]

        def transform(self, sequences):
            return np.full((len(sequences), 4), 7.0, dtype=np.float16)

    alternate = build_cache(
        config.paths.fasta,
        track_a_smoke_root / "data" / "derived" / "alternate_cache",
        DriftEmbedder(),
        execution=identity["execution"],
        model=identity["model"],
        shard_size=identity["shard_size"],
        raw_root=track_a_smoke_root / "data" / "raw",
    )
    shutil.copytree(alternate, original_cache, dirs_exist_ok=True)
    validate_cache(original_cache)
    with pytest.raises(RunError, match="drifted data"):
        run_evaluation(run_dir)
    assert not (run_dir / "metrics.json").exists()


def test_evaluation_refuses_run_directory_under_raw(track_a_smoke_root: Path) -> None:
    config = smoke_config(track_a_smoke_root)
    run_dir = run_training(config, aspect="MF", model="lr", run_id="raw-guard")
    raw_run = config.root / "data" / "raw" / "runs" / "raw-guard"
    raw_run.parent.mkdir(parents=True)
    shutil.copytree(run_dir, raw_run)
    with pytest.raises(ValueError, match="read-only"):
        run_evaluation(raw_run)
    assert not (raw_run / "metrics.json").exists()


def test_mlp_train_and_evaluate_smoke(track_a_smoke_root: Path) -> None:
    pytest.importorskip("torch")
    run_dir = run_training(
        smoke_config(track_a_smoke_root), aspect="MF", model="mlp", run_id="mlp-smoke"
    )
    run_evaluation(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"] == "mlp"
    assert metrics["splits"]["test"]["proteins"] == 2
    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    assert training["epochs_run"] >= 1
    assert len(training["history"]) == training["epochs_run"]
    assert 1 <= training["best_epoch"] <= training["epochs_run"]


def test_mlp_test_labels_cannot_change_training_or_threshold(
    track_a_smoke_root: Path,
) -> None:
    pytest.importorskip("torch")
    config = smoke_config(track_a_smoke_root)
    baseline = run_training(config, aspect="MF", model="mlp", run_id="mlp-leak-baseline")
    baseline_arrays = model_arrays(baseline)
    baseline_threshold = json.loads((baseline / "threshold.json").read_text())
    baseline_training = json.loads((baseline / "training.json").read_text())
    mutate_only_test_labels(config)

    mutated = run_training(config, aspect="MF", model="mlp", run_id="mlp-leak-mutated")
    mutated_arrays = model_arrays(mutated)
    assert baseline_arrays.keys() == mutated_arrays.keys()
    for key in baseline_arrays:
        np.testing.assert_array_equal(baseline_arrays[key], mutated_arrays[key])
    assert json.loads((mutated / "threshold.json").read_text()) == baseline_threshold
    mutated_training = json.loads((mutated / "training.json").read_text())
    for key in ("best_epoch", "epochs_run", "stopped_early", "converged"):
        assert mutated_training[key] == baseline_training[key]
    for baseline_row, mutated_row in zip(
        baseline_training["history"], mutated_training["history"], strict=True
    ):
        for key in ("epoch", "train_loss", "val_loss", "val_macro_ap", "val_micro_ap"):
            assert mutated_row[key] == baseline_row[key]

    run_evaluation(mutated)
    assert json.loads((mutated / "threshold.json").read_text()) == baseline_threshold
    with np.load(mutated / "scores_test.npz", allow_pickle=False) as scores:
        assert scores["accessions"].tolist() == ["E1", "E2", "E3"]
