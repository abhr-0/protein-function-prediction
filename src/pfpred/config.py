"""Versioned YAML configuration for Track A model runs.

The configuration fixes every input and every modelling choice before a run
starts.  The resolved copy written into a run directory is the contract used by
both ``pfpred train`` and ``pfpred evaluate``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pfpred.paths import Layout, sha256_file
from pfpred.records import ASPECT_CODES, ASPECT_NAMES, VALID_ASPECTS

CONFIG_SCHEMA_VERSION = 1
SELECTION_METRIC = "validation_macro_ap"
MODEL_NAMES = ("lr", "mlp")


class ConfigError(ValueError):
    """Raised when a run configuration is missing, malformed, or inconsistent."""


@dataclass(frozen=True, slots=True)
class PathsConfig:
    fasta: Path
    annotations: Path
    split: Path
    vocabulary: Path
    embeddings_cache: Path
    runs: Path


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    name: str
    dimension: int
    dtype: str
    max_residues: int


@dataclass(frozen=True, slots=True)
class ThresholdGridConfig:
    start: float
    stop: float
    step: float

    def candidates(self) -> np.ndarray:
        """Return the inclusive, deterministic threshold grid."""
        intervals = (self.stop - self.start) / self.step
        count = int(round(intervals))
        if not math.isclose(intervals, count, rel_tol=0.0, abs_tol=1e-9):
            raise ConfigError("threshold grid step must divide stop - start exactly")
        return np.linspace(self.start, self.stop, count + 1, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class LRConfig:
    C: tuple[float, ...]
    class_weight: tuple[str | None, ...]
    solver: str
    max_iter: int
    tol: float
    n_jobs: int | None
    selection_metric: str


@dataclass(frozen=True, slots=True)
class MLPConfig:
    hidden: int
    dropout: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int
    device: str
    standardize: bool
    selection_metric: str


@dataclass(frozen=True, slots=True)
class TrackConfig:
    schema_version: int
    track: str
    dataset: str
    root: Path
    seed: int
    evidence_policy: str
    paths: PathsConfig
    features: FeatureConfig
    threshold_grid: ThresholdGridConfig
    lr: LRConfig
    mlp: MLPConfig
    source_path: Path
    source_sha256: str


def normalize_aspect(value: str) -> str:
    """Return the F/P/C aspect code for an aspect code or MF/BP/CC name."""
    if not isinstance(value, str):
        raise ConfigError("aspect must be a string")
    token = value.strip()
    code = ASPECT_CODES.get(token.upper(), token.upper())
    if code not in VALID_ASPECTS:
        raise ConfigError(f"unknown aspect {value!r}; expected MF/F, BP/P, or CC/C")
    return code


def normalize_model(value: str) -> str:
    """Return the canonical model name."""
    if not isinstance(value, str):
        raise ConfigError("model must be a string")
    token = value.strip().lower()
    aliases = {"lr": "lr", "logistic": "lr", "logistic_regression": "lr", "mlp": "mlp"}
    if token not in aliases:
        raise ConfigError(f"unknown model {value!r}; expected one of {MODEL_NAMES}")
    return aliases[token]


def make_run_id(
    config: TrackConfig, aspect: str, model: str, *, now: datetime | None = None
) -> str:
    """Return ``A-MF-lr-YYYYMMDDTHHMMSSZ`` for one resolved run."""
    aspect = normalize_aspect(aspect)
    model = normalize_model(model)
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{config.track}-{ASPECT_NAMES[aspect]}-{model}-{stamp}"


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{context} must be a mapping")
    return value


def _keys(section: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"{context} has unknown key(s): {', '.join(unknown)}")


def _required(section: dict[str, Any], keys: set[str], context: str) -> None:
    missing = sorted(keys - set(section))
    if missing:
        raise ConfigError(f"{context} is missing required key(s): {', '.join(missing)}")


def _string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty string")
    return value


def _integer(value: object, context: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigError(f"{context} must be an integer >= {minimum}")
    return value


def _number(value: object, context: str, *, minimum: float | None = None) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ConfigError(f"{context} must be a finite number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ConfigError(f"{context} must be >= {minimum}")
    return result


def _path(root: Path, value: object, context: str) -> Path:
    text = _string(value, context)
    path = Path(text).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _selection_metric(section: dict[str, Any], context: str) -> str:
    metric = section.get("selection_metric", SELECTION_METRIC)
    if metric != SELECTION_METRIC:
        raise ConfigError(f"{context}.selection_metric must be {SELECTION_METRIC!r}")
    return str(metric)


def _parse_paths(root: Path, value: object) -> PathsConfig:
    section = _mapping(value, "paths")
    required = {"fasta", "annotations", "split", "vocabulary", "embeddings_cache", "runs"}
    _keys(section, required, "paths")
    _required(section, required, "paths")
    return PathsConfig(
        **{key: _path(root, section[key], f"paths.{key}") for key in sorted(required)}
    )


def _parse_features(value: object) -> FeatureConfig:
    section = _mapping(value, "features")
    required = {"name", "dimension", "dtype", "max_residues"}
    _keys(section, required, "features")
    _required(section, required, "features")
    name = _string(section["name"], "features.name")
    dtype = _string(section["dtype"], "features.dtype")
    if dtype != "float16":
        raise ConfigError("features.dtype must be 'float16' (the embedding cache contract)")
    return FeatureConfig(
        name=name,
        dimension=_integer(section["dimension"], "features.dimension", minimum=1),
        dtype=dtype,
        max_residues=_integer(section["max_residues"], "features.max_residues", minimum=1),
    )


def _parse_threshold_grid(value: object) -> ThresholdGridConfig:
    section = _mapping(value, "metrics.threshold_grid")
    required = {"start", "stop", "step"}
    _keys(section, required, "metrics.threshold_grid")
    _required(section, required, "metrics.threshold_grid")
    start = _number(section["start"], "metrics.threshold_grid.start")
    stop = _number(section["stop"], "metrics.threshold_grid.stop")
    step = _number(section["step"], "metrics.threshold_grid.step")
    if not 0.0 <= start <= stop <= 1.0:
        raise ConfigError("threshold grid must satisfy 0 <= start <= stop <= 1")
    if step <= 0.0:
        raise ConfigError("metrics.threshold_grid.step must be > 0")
    grid = ThresholdGridConfig(start=start, stop=stop, step=step)
    grid.candidates()
    return grid


def _parse_lr(value: object) -> LRConfig:
    section = _mapping(value, "models.lr")
    required = {"C", "class_weight", "solver", "max_iter", "tol", "n_jobs"}
    _keys(section, required | {"selection_metric"}, "models.lr")
    _required(section, required, "models.lr")
    raw_c = section["C"]
    if not isinstance(raw_c, list) or not raw_c:
        raise ConfigError("models.lr.C must be a non-empty list")
    c_values = tuple(_number(item, "models.lr.C", minimum=0.0) for item in raw_c)
    if any(item <= 0.0 for item in c_values):
        raise ConfigError("models.lr.C values must be > 0")
    raw_weights = section["class_weight"]
    if not isinstance(raw_weights, list) or not raw_weights:
        raise ConfigError("models.lr.class_weight must be a non-empty list")
    if any(item is not None and item != "balanced" for item in raw_weights):
        raise ConfigError("models.lr.class_weight values must be null or 'balanced'")
    solver = _string(section["solver"], "models.lr.solver")
    if solver != "lbfgs":
        raise ConfigError("models.lr.solver must be 'lbfgs' for the frozen Phase 4 protocol")
    n_jobs = section["n_jobs"]
    if n_jobs is not None:
        n_jobs = _integer(n_jobs, "models.lr.n_jobs", minimum=-1000)
        if n_jobs == 0:
            raise ConfigError("models.lr.n_jobs must be non-zero or null")
    return LRConfig(
        C=c_values,
        class_weight=tuple(raw_weights),
        solver=solver,
        max_iter=_integer(section["max_iter"], "models.lr.max_iter", minimum=1),
        tol=_number(section["tol"], "models.lr.tol", minimum=0.0),
        n_jobs=n_jobs,
        selection_metric=_selection_metric(section, "models.lr"),
    )


def _parse_mlp(value: object) -> MLPConfig:
    section = _mapping(value, "models.mlp")
    required = {
        "hidden",
        "dropout",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "patience",
        "device",
        "standardize",
    }
    _keys(section, required | {"selection_metric"}, "models.mlp")
    _required(section, required, "models.mlp")
    dropout = _number(section["dropout"], "models.mlp.dropout")
    if not 0.0 <= dropout < 1.0:
        raise ConfigError("models.mlp.dropout must be in [0, 1)")
    device = _string(section["device"], "models.mlp.device")
    if (
        device != "cpu"
        and device != "cuda"
        and not (device.startswith("cuda:") and device[5:].isdigit())
    ):
        raise ConfigError("models.mlp.device must be cpu, cuda, or cuda:<index>")
    standardize = section["standardize"]
    if not isinstance(standardize, bool):
        raise ConfigError("models.mlp.standardize must be a boolean")
    return MLPConfig(
        hidden=_integer(section["hidden"], "models.mlp.hidden", minimum=1),
        dropout=dropout,
        batch_size=_integer(section["batch_size"], "models.mlp.batch_size", minimum=1),
        learning_rate=_number(section["learning_rate"], "models.mlp.learning_rate", minimum=0.0),
        weight_decay=_number(section["weight_decay"], "models.mlp.weight_decay", minimum=0.0),
        max_epochs=_integer(section["max_epochs"], "models.mlp.max_epochs", minimum=1),
        patience=_integer(section["patience"], "models.mlp.patience", minimum=1),
        device=device,
        standardize=standardize,
        selection_metric=_selection_metric(section, "models.mlp"),
    )


def load_config(path: Path, *, root: Path | None = None) -> TrackConfig:
    """Load and validate a Track A YAML config, resolving paths against ``root``."""
    source = path.expanduser().resolve()
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"could not read config {source}: {exc}") from exc
    section = _mapping(raw, "config")
    allowed = {
        "schema_version",
        "track",
        "dataset",
        "seed",
        "evidence_policy",
        "paths",
        "features",
        "metrics",
        "models",
    }
    required = allowed - {"seed", "evidence_policy"}
    _keys(section, allowed, "config")
    _required(section, required, "config")
    if section["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ConfigError(f"config schema_version must be {CONFIG_SCHEMA_VERSION}")
    track = _string(section["track"], "track")
    if track != "A":
        raise ConfigError("Phase 4A configuration supports track 'A' only")
    evidence = section.get("evidence_policy", "curated")
    if evidence != "curated":
        raise ConfigError("evidence_policy must be 'curated' for Track A")
    resolved_root = (root or Layout.from_env().root).expanduser().resolve()
    metrics = _mapping(section["metrics"], "metrics")
    _keys(metrics, {"threshold_grid"}, "metrics")
    _required(metrics, {"threshold_grid"}, "metrics")
    models = _mapping(section["models"], "models")
    _keys(models, {"lr", "mlp"}, "models")
    _required(models, {"lr", "mlp"}, "models")
    seed = _integer(section.get("seed", 42), "seed", minimum=0)
    return TrackConfig(
        schema_version=CONFIG_SCHEMA_VERSION,
        track=track,
        dataset=_string(section["dataset"], "dataset"),
        root=resolved_root,
        seed=seed,
        evidence_policy=str(evidence),
        paths=_parse_paths(resolved_root, section["paths"]),
        features=_parse_features(section["features"]),
        threshold_grid=_parse_threshold_grid(metrics["threshold_grid"]),
        lr=_parse_lr(models["lr"]),
        mlp=_parse_mlp(models["mlp"]),
        source_path=source,
        source_sha256=sha256_file(source),
    )


def resolved_config_payload(
    config: TrackConfig, *, aspect: str, model: str, run_id: str
) -> dict[str, object]:
    """Return the JSON-safe resolved configuration written into a run directory."""
    aspect = normalize_aspect(aspect)
    model = normalize_model(model)
    return {
        "schema_version": config.schema_version,
        "track": config.track,
        "dataset": config.dataset,
        "root": str(config.root),
        "run_id": run_id,
        "aspect": aspect,
        "aspect_name": ASPECT_NAMES[aspect],
        "model": model,
        "seed": config.seed,
        "evidence_policy": config.evidence_policy,
        "source_path": str(config.source_path),
        "source_sha256": config.source_sha256,
        "paths": {
            key: str(getattr(config.paths, key))
            for key in ("fasta", "annotations", "split", "vocabulary", "embeddings_cache", "runs")
        },
        "features": {
            "name": config.features.name,
            "dimension": config.features.dimension,
            "dtype": config.features.dtype,
            "max_residues": config.features.max_residues,
        },
        "metrics": {
            "threshold_grid": {
                "start": config.threshold_grid.start,
                "stop": config.threshold_grid.stop,
                "step": config.threshold_grid.step,
                "candidates": len(config.threshold_grid.candidates()),
            },
            "threshold_objective": "validation_micro_f1",
            "threshold_tie_break": "f1, precision, recall, then lower threshold",
        },
        "models": {
            "lr": {
                "C": list(config.lr.C),
                "class_weight": list(config.lr.class_weight),
                "solver": config.lr.solver,
                "penalty": "l2",
                "max_iter": config.lr.max_iter,
                "tol": config.lr.tol,
                "n_jobs": config.lr.n_jobs,
                "selection_metric": config.lr.selection_metric,
                "feature_preprocessing": "none; FP16 cache cast to FP32",
            },
            "mlp": {
                "hidden": config.mlp.hidden,
                "dropout": config.mlp.dropout,
                "batch_size": config.mlp.batch_size,
                "learning_rate": config.mlp.learning_rate,
                "weight_decay": config.mlp.weight_decay,
                "max_epochs": config.mlp.max_epochs,
                "patience": config.mlp.patience,
                "device": config.mlp.device,
                "standardize": config.mlp.standardize,
                "selection_metric": config.mlp.selection_metric,
                "loss": "BCEWithLogitsLoss",
                "feature_preprocessing": "train-only mean/std standardization, FP32",
            },
        },
    }
