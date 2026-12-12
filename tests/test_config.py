from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from pfpred.config import (
    CONFIG_SCHEMA_VERSION,
    ConfigError,
    load_config,
    make_run_id,
    normalize_aspect,
    normalize_model,
    resolved_config_payload,
)
from pfpred.paths import Layout


def config_dict() -> dict[str, object]:
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "track": "A",
        "dataset": "fixture",
        "seed": 42,
        "evidence_policy": "curated",
        "paths": {
            "fasta": "data/raw/uniprot/human.fasta.gz",
            "annotations": "data/raw/uniprot/annotations.tsv.gz",
            "split": "data/derived/split.json",
            "vocabulary": "data/derived/vocab.json",
            "embeddings_cache": "data/derived/cache",
            "runs": "artifacts/runs",
        },
        "features": {"name": "fake", "dimension": 4, "dtype": "float16", "max_residues": 1024},
        "metrics": {"threshold_grid": {"start": 0.0, "stop": 1.0, "step": 0.25}},
        "models": {
            "lr": {
                "C": [0.1, 1.0, 10.0],
                "class_weight": [None, "balanced"],
                "solver": "lbfgs",
                "max_iter": 200,
                "tol": 0.0001,
                "n_jobs": 1,
                "selection_metric": "validation_macro_ap",
            },
            "mlp": {
                "hidden": 8,
                "dropout": 0.1,
                "batch_size": 4,
                "learning_rate": 0.001,
                "weight_decay": 0.01,
                "max_epochs": 5,
                "patience": 2,
                "device": "cpu",
                "standardize": True,
                "selection_metric": "validation_macro_ap",
            },
        },
    }


def write_config(tmp_path: Path, payload: dict[str, object] | None = None) -> Path:
    path = tmp_path / "configs" / "track_a.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload or config_dict()), encoding="utf-8")
    return path


def test_load_config_resolves_paths_and_model_grids(tmp_path: Path) -> None:
    source = write_config(tmp_path)
    config = load_config(source, root=tmp_path)
    assert config.track == "A"
    assert config.lr.C == (0.1, 1.0, 10.0)
    assert config.lr.class_weight == (None, "balanced")
    assert config.paths.fasta == (tmp_path / "data/raw/uniprot/human.fasta.gz").resolve()
    assert config.paths.runs == (tmp_path / "artifacts/runs").resolve()
    assert config.threshold_grid.candidates().tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(config.source_sha256) == 64


def test_aspect_and_model_normalization() -> None:
    assert normalize_aspect("MF") == "F"
    assert normalize_aspect("f") == "F"
    assert normalize_aspect("BP") == "P"
    assert normalize_aspect("CC") == "C"
    assert normalize_model("LR") == "lr"
    assert normalize_model("logistic_regression") == "lr"
    assert normalize_model("mlp") == "mlp"
    with pytest.raises(ConfigError, match="unknown aspect"):
        normalize_aspect("MFO")
    with pytest.raises(ConfigError, match="unknown model"):
        normalize_model("knn")


def test_run_id_and_resolved_payload_are_run_specific(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path), root=tmp_path)
    now = datetime(2026, 12, 12, 10, 11, 12, tzinfo=UTC)
    run_id = make_run_id(config, "MF", "lr", now=now)
    assert run_id == "A-MF-lr-20261212T101112Z"
    payload = resolved_config_payload(config, aspect="F", model="lr", run_id=run_id)
    assert payload["aspect"] == "F"
    assert payload["aspect_name"] == "MF"
    assert payload["run_id"] == run_id
    assert payload["models"]["lr"]["C"] == [0.1, 1.0, 10.0]
    assert payload["metrics"]["threshold_grid"]["candidates"] == 5
    assert payload["metrics"]["threshold_objective"] == "validation_micro_f1"


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (("schema_version",), "schema_version"),
        (("track",), "track 'A' only"),
        (("evidence_policy",), "curated"),
        (("features", "dtype"), "float16"),
        (("models", "lr", "solver"), "lbfgs"),
        (("models", "lr", "n_jobs"), "non-zero"),
    ],
)
def test_invalid_scalar_settings_are_rejected(
    tmp_path: Path, path: tuple[str, ...], message: str
) -> None:
    payload = config_dict()
    section = payload
    for key in path[:-1]:
        section = section[key]
    if path == ("schema_version",):
        section[path[-1]] = 99
    elif path == ("track",):
        section[path[-1]] = "B"
    elif path == ("evidence_policy",):
        section[path[-1]] = "all"
    elif path == ("features", "dtype"):
        section[path[-1]] = "float32"
    elif path == ("models", "lr", "solver"):
        section[path[-1]] = "saga"
    else:
        section[path[-1]] = 0
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, payload), root=tmp_path)


def test_unknown_and_missing_keys_are_rejected(tmp_path: Path) -> None:
    payload = config_dict()
    payload["unexpected"] = True
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(write_config(tmp_path, payload), root=tmp_path)
    payload = config_dict()
    del payload["paths"]["split"]
    with pytest.raises(ConfigError, match="missing required key"):
        load_config(write_config(tmp_path, payload), root=tmp_path)


def test_threshold_grid_must_have_exact_inclusive_endpoints(tmp_path: Path) -> None:
    payload = config_dict()
    payload["metrics"]["threshold_grid"]["step"] = 0.3
    with pytest.raises(ConfigError, match="divide"):
        load_config(write_config(tmp_path, payload), root=tmp_path)


def test_lr_grid_contents_are_validated(tmp_path: Path) -> None:
    payload = config_dict()
    payload["models"]["lr"]["class_weight"] = ["auto"]
    with pytest.raises(ConfigError, match="class_weight"):
        load_config(write_config(tmp_path, payload), root=tmp_path)
    payload = config_dict()
    payload["models"]["lr"]["C"] = []
    with pytest.raises(ConfigError, match="non-empty"):
        load_config(write_config(tmp_path, payload), root=tmp_path)


def test_missing_config_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not read config"):
        load_config(tmp_path / "missing.yaml", root=tmp_path)


def test_production_track_a_config_matches_repository_layout() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "track_a.yaml", root=root)
    layout = Layout(root)
    assert config.paths.fasta == layout.human_fasta
    assert config.paths.annotations == layout.human_annotations
    assert config.paths.split == layout.human_split
    assert config.paths.vocabulary == layout.human_vocabulary
    assert config.paths.runs == layout.artifacts / "runs"
    assert config.features.name == "esm2"
    assert config.features.dimension == 1280
    assert config.features.max_residues == 1024
    assert config.lr.C == (0.1, 1.0, 10.0)
    assert config.lr.class_weight == (None, "balanced")
    assert len(config.threshold_grid.candidates()) == 1001
