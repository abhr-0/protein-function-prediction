from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pfpred.cli import main
from pfpred.paths import sha256_file

REQUIRED_TRAIN_ARTIFACTS = {
    "config.json",
    "provenance.json",
    "dataset.json",
    "training.json",
    "threshold.json",
    "threshold_sweep.json",
    "validation_metrics.json",
    "scores_validation.npz",
    "model.npz",
    "model.json",
}


def test_lr_train_and_evaluate_end_to_end(track_a_smoke_root: Path, capsys) -> None:
    config_path = track_a_smoke_root / "configs" / "track_a.yaml"
    assert (
        main(
            [
                "train",
                "--root",
                str(track_a_smoke_root),
                "--config",
                str(config_path),
                "--aspect",
                "MF",
                "--model",
                "lr",
                "--run-id",
                "lr-smoke",
            ]
        )
        == 0
    )
    run_dir = track_a_smoke_root / "artifacts" / "runs" / "lr-smoke"
    assert REQUIRED_TRAIN_ARTIFACTS <= {path.name for path in run_dir.iterdir()}
    assert "validation_micro_f1" in capsys.readouterr().out

    assert main(["evaluate", "--run", str(run_dir)]) == 0
    assert "test_micro_f1" in capsys.readouterr().out
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["complete"] is True
    assert metrics["track"] == "A"
    assert metrics["aspect"] == "MF"
    assert metrics["model"] == "lr"
    assert metrics["not_cafa_comparable"] is True
    assert metrics["vocabulary"]["size"] == 4
    assert 0.0 <= metrics["threshold"]["threshold"] <= 1.0
    assert set(metrics["splits"]) == {"validation", "test"}
    for split in metrics["splits"].values():
        assert set(split["micro"]) == {"precision", "recall", "f1", "tp", "fp", "fn"}
        assert set(split["macro"]) == {"precision", "recall", "f1"}
        assert split["supported_macro"]["terms"] >= 1
        assert split["zero_positive_terms"] >= 0
        assert set(split["diagnostics"]) == {"truncated", "untruncated"}
    assert metrics["splits"]["test"]["coverage"]["fraction"] == pytest.approx(0.8)
    assert metrics["convergence"]["all_terms_converged"] is True
    assert metrics["provenance"]["config_sha256"] == sha256_file(config_path)
    assert "commit" in metrics["provenance"]["git"]

    with np.load(run_dir / "scores_validation.npz", allow_pickle=False) as scores:
        assert scores["scores"].shape == (2, 4)
        assert scores["accessions"].tolist() == ["V1", "V2"]
        assert scores["terms"].tolist() == ["GO:0001", "GO:0002", "GO:0003", "GO:0004"]
    with np.load(run_dir / "scores_test.npz", allow_pickle=False) as scores:
        assert scores["scores"].shape == (2, 4)
        assert scores["accessions"].tolist() == ["E1", "E2"]
        assert np.isfinite(scores["scores"]).all()
        assert ((scores["scores"] >= 0.0) & (scores["scores"] <= 1.0)).all()
