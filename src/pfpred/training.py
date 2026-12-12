"""Phase 4 run orchestration and artifact generation.

``run_training`` fits and selects on train/validation, freezes one global
threshold on validation micro-F1, and never loads test labels.
``run_evaluation`` loads that frozen run, applies it to test only, and publishes
the combined metrics artifact.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from pfpred.config import (
    TrackConfig,
    load_config,
    make_run_id,
    normalize_aspect,
    normalize_model,
    resolved_config_payload,
)
from pfpred.dataset import AspectDataset, SplitData, dataset_summary, load_aspect_dataset
from pfpred.evaluate import evaluate_at_threshold, select_threshold
from pfpred.io import write_json_atomic, write_json_atomic_many, write_npz_atomic
from pfpred.models import BinaryRelevanceLR, SingleHeadMLP, fit_lr_grid
from pfpred.paths import ensure_not_raw, sha256_file

RUN_SCHEMA_VERSION = 1
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class RunError(ValueError):
    """Raised when a training or evaluation run cannot be completed."""


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError(f"could not read run artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RunError(f"run artifact {path} must contain an object")
    return payload


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_provenance(root: Path) -> dict[str, object]:
    result: dict[str, object] = {"repository": str(root)}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.splitlines()
        result.update(
            {
                "commit": commit,
                "branch": branch,
                "dirty": bool(status),
                "dirty_files": status,
            }
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        result.update({"commit": None, "branch": None, "dirty": None, "error": str(exc)})
    return result


def _provenance(config: TrackConfig, dataset: AspectDataset, model: str) -> dict[str, object]:
    uv_lock = config.root / "uv.lock"
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "git": _git_provenance(config.root),
        "platform": {
            "system": sys.platform,
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "versions": {
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "scikit-learn": _package_version("scikit-learn"),
            "torch": _package_version("torch") if model == "mlp" else None,
        },
        "config_sha256": config.source_sha256,
        "uv_lock_sha256": sha256_file(uv_lock) if uv_lock.is_file() else None,
        "inputs": dataset.provenance,
        "reproducibility": {
            "phase_3b_closed": False,
            "fully_reproducible_claim": False,
            "note": "Phase 3B fresh-inference reproducibility is still open.",
        },
    }


def _coverage(split: SplitData) -> dict[str, object]:
    counts = split.counts
    return {
        "proteins_in_split": counts["proteins_in_split"],
        "proteins_with_aspect_labels": counts["proteins_with_aspect_labels"],
        "proteins_dropped_zero_retained": counts["proteins_dropped_zero_retained"],
        "proteins_evaluated": counts["proteins"],
        "annotation_pairs_all": counts["annotation_pairs_all"],
        "annotation_pairs_covered": counts["annotation_pairs_covered"],
        "fraction": counts["coverage"],
        "truncated_proteins": counts["truncated_proteins"],
    }


def _split_metrics(
    dataset: AspectDataset, split: SplitData, scores: np.ndarray, threshold: float
) -> dict[str, object]:
    metrics = evaluate_at_threshold(split.targets, scores, threshold, truncated=split.truncated)
    metrics.update(
        {
            "track": "A",
            "aspect": dataset.aspect_name,
            "aspect_code": dataset.aspect,
            "split": split.name,
            "not_cafa_comparable": True,
            "coverage": _coverage(split),
        }
    )
    return metrics


def _write_scores(path: Path, dataset: AspectDataset, split: SplitData, scores: np.ndarray) -> None:
    write_npz_atomic(
        path,
        scores=np.asarray(scores, dtype=np.float32),
        accessions=np.asarray(split.accessions),
        terms=np.asarray(dataset.terms),
    )


def _validate_run_id(run_id: str) -> str:
    if not _RUN_ID_PATTERN.fullmatch(run_id) or run_id in {".", ".."}:
        raise RunError("run_id may contain only letters, digits, underscore, dot, and hyphen")
    return run_id


def run_training(
    config: TrackConfig, *, aspect: str, model: str, run_id: str | None = None
) -> Path:
    """Fit one (Track A, aspect, model) run and freeze its validation threshold."""
    aspect = normalize_aspect(aspect)
    model = normalize_model(model)
    run_id = _validate_run_id(run_id or make_run_id(config, aspect, model))
    run_dir = config.paths.runs / run_id
    ensure_not_raw(run_dir, raw_root=config.root / "data" / "raw")
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RunError(f"run directory already exists: {run_dir}") from exc
    started = time.perf_counter()
    write_json_atomic(
        run_dir / "config.json",
        resolved_config_payload(config, aspect=aspect, model=model, run_id=run_id),
    )
    dataset = load_aspect_dataset(config, aspect, splits=("train", "validation"))
    train = dataset.splits["train"]
    validation = dataset.splits["validation"]
    if not train.accessions or not validation.accessions:
        raise RunError("train and validation must both contain retained aspect proteins")

    if model == "lr":
        search = fit_lr_grid(
            train.features,
            train.targets,
            validation.features,
            validation.targets,
            C_values=config.lr.C,
            class_weights=config.lr.class_weight,
            solver=config.lr.solver,
            max_iter=config.lr.max_iter,
            tol=config.lr.tol,
            n_jobs=config.lr.n_jobs,
            seed=config.seed,
        )
        fitted = search.model
        validation_scores = search.validation_scores
        convergence = search.convergence
        training_payload: dict[str, object] = {
            "selection_metric": config.lr.selection_metric,
            "candidates": search.candidates,
            "selected": search.selected,
            "convergence": convergence,
        }
        hyperparameters = {key: search.selected[key] for key in ("C", "class_weight")}
        hyperparameters.update(
            {
                "solver": config.lr.solver,
                "penalty": "l2",
                "max_iter": config.lr.max_iter,
                "tol": config.lr.tol,
                "n_jobs": config.lr.n_jobs,
            }
        )
        architecture = {"input_dim": train.features.shape[1], "n_terms": len(dataset.terms)}
        preprocessing = {"name": "none", "input_dtype": "float32"}
    else:
        fitted = SingleHeadMLP(
            input_dim=train.features.shape[1],
            hidden=config.mlp.hidden,
            n_terms=len(dataset.terms),
            dropout=config.mlp.dropout,
            device=config.mlp.device,
            seed=config.seed,
            standardize=config.mlp.standardize,
        )
        fit_report = fitted.fit(
            train.features,
            train.targets,
            validation.features,
            validation.targets,
            batch_size=config.mlp.batch_size,
            learning_rate=config.mlp.learning_rate,
            weight_decay=config.mlp.weight_decay,
            max_epochs=config.mlp.max_epochs,
            patience=config.mlp.patience,
        )
        validation_scores = fitted.predict_proba(validation.features)
        convergence = {
            key: fit_report[key]
            for key in ("best_epoch", "epochs_run", "stopped_early", "converged")
        }
        training_payload = {
            "selection_metric": config.mlp.selection_metric,
            **fit_report,
        }
        hyperparameters = {
            "batch_size": config.mlp.batch_size,
            "learning_rate": config.mlp.learning_rate,
            "weight_decay": config.mlp.weight_decay,
            "max_epochs": config.mlp.max_epochs,
            "patience": config.mlp.patience,
            "optimizer": "AdamW",
            "loss": "BCEWithLogitsLoss",
        }
        architecture = {
            "input_dim": train.features.shape[1],
            "hidden": config.mlp.hidden,
            "n_terms": len(dataset.terms),
            "dropout": config.mlp.dropout,
        }
        preprocessing = {
            "name": "train_mean_std" if config.mlp.standardize else "none",
            "standardize": config.mlp.standardize,
            "input_dtype": "float32",
        }

    selection = select_threshold(
        validation.targets, validation_scores, config.threshold_grid.candidates()
    )
    validation_metrics = _split_metrics(dataset, validation, validation_scores, selection.threshold)
    fitted.save_weights(run_dir / "model.npz")
    _write_scores(run_dir / "scores_validation.npz", dataset, validation, validation_scores)
    model_payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "track": "A",
        "aspect": dataset.aspect,
        "aspect_name": dataset.aspect_name,
        "model": model,
        "terms": list(dataset.terms),
        "terms_sha256": dataset.terms_sha256,
        "architecture": architecture,
        "hyperparameters": hyperparameters,
        "feature_preprocessing": preprocessing,
        "convergence": convergence,
        "seed": config.seed,
        "weights_file": "model.npz",
    }
    threshold_payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "objective": "validation_micro_f1",
        "tie_break": "higher f1, higher precision, higher recall, then lower threshold",
        "threshold": selection.threshold,
        "best": selection.best,
        "candidates": len(selection.sweep),
        "sweep_file": "threshold_sweep.json",
    }
    training_payload.update(
        {
            "schema_version": RUN_SCHEMA_VERSION,
            "track": "A",
            "aspect": dataset.aspect,
            "aspect_name": dataset.aspect_name,
            "model": model,
            "seed": config.seed,
            "runtime_seconds": time.perf_counter() - started,
        }
    )
    write_json_atomic_many(
        {
            run_dir / "dataset.json": dataset_summary(dataset),
            run_dir / "model.json": model_payload,
            run_dir / "training.json": training_payload,
            run_dir / "threshold.json": threshold_payload,
            run_dir / "threshold_sweep.json": {"sweep": selection.sweep},
            run_dir / "validation_metrics.json": validation_metrics,
            run_dir / "provenance.json": _provenance(config, dataset, model),
        }
    )
    return run_dir


def _load_frozen_config(run_dir: Path) -> tuple[TrackConfig, dict[str, object]]:
    payload = _read_json(run_dir / "config.json")
    source = Path(str(payload["source_path"]))
    root = Path(str(payload["root"]))
    config = load_config(source, root=root)
    if config.source_sha256 != payload["source_sha256"]:
        raise RunError("the source YAML config changed after the run was frozen")
    return config, payload


def run_evaluation(run_dir: Path) -> Path:
    """Apply a frozen model and threshold to the test split and write final metrics."""
    run_dir = run_dir.expanduser().resolve()
    config, config_payload = _load_frozen_config(run_dir)
    ensure_not_raw(run_dir, raw_root=config.root / "data" / "raw")
    model_payload = _read_json(run_dir / "model.json")
    threshold_payload = _read_json(run_dir / "threshold.json")
    validation_metrics = _read_json(run_dir / "validation_metrics.json")
    provenance = _read_json(run_dir / "provenance.json")
    aspect = normalize_aspect(str(config_payload["aspect"]))
    model = normalize_model(str(config_payload["model"]))
    dataset = load_aspect_dataset(config, aspect, splits=("test",))
    frozen_inputs = provenance.get("inputs")
    if frozen_inputs != dataset.provenance:
        raise RunError(
            "evaluation inputs differ from the frozen training provenance; "
            "refusing to score drifted data"
        )
    test = dataset.splits["test"]
    if not test.accessions:
        raise RunError("test split contains no retained aspect proteins")
    if list(dataset.terms) != model_payload["terms"]:
        raise RunError("frozen model term order does not match the vocabulary")
    if dataset.terms_sha256 != model_payload["terms_sha256"]:
        raise RunError("frozen model term-order digest does not match the vocabulary")

    with np.load(run_dir / "model.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if model == "lr":
        fitted = BinaryRelevanceLR.from_arrays(arrays, max_iter=config.lr.max_iter)
    else:
        architecture = model_payload["architecture"]
        fitted = SingleHeadMLP.from_arrays(
            arrays,
            input_dim=int(architecture["input_dim"]),
            hidden=int(architecture["hidden"]),
            n_terms=int(architecture["n_terms"]),
            dropout=float(architecture["dropout"]),
            device=config.mlp.device,
            seed=config.seed,
            standardize=config.mlp.standardize,
        )
    scores = fitted.predict_proba(test.features)
    threshold = float(threshold_payload["threshold"])
    test_metrics = _split_metrics(dataset, test, scores, threshold)
    _write_scores(run_dir / "scores_test.npz", dataset, test, scores)
    final_metrics = {
        "schema_version": RUN_SCHEMA_VERSION,
        "track": "A",
        "aspect": dataset.aspect_name,
        "aspect_code": dataset.aspect,
        "model": model,
        "run_id": config_payload["run_id"],
        "complete": True,
        "not_cafa_comparable": True,
        "threshold": threshold_payload,
        "vocabulary": {
            "size": len(dataset.terms),
            "terms_sha256": dataset.terms_sha256,
            "path": dataset.provenance["vocabulary"]["path"],
            "sha256": dataset.provenance["vocabulary"]["sha256"],
        },
        "splits": {"validation": validation_metrics, "test": test_metrics},
        "convergence": model_payload["convergence"],
        "provenance": provenance,
        "reproducibility": {
            "phase_3b_closed": False,
            "fully_reproducible_claim": False,
            "note": "Track A internal F1; not CAFA-comparable; Phase 3B remains open.",
        },
    }
    write_json_atomic_many(
        {
            run_dir / "test_metrics.json": test_metrics,
            run_dir / "metrics.json": final_metrics,
        }
    )
    return run_dir
