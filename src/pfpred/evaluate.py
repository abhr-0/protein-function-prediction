"""Pure multilabel metrics for Track A validation and test predictions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score


class EvaluationError(ValueError):
    """Raised when evaluation inputs or thresholds are invalid."""


def as_dense_bool(targets: object) -> np.ndarray:
    """Return a two-dimensional dense boolean view of dense or sparse targets."""
    if sparse.issparse(targets):
        if targets.ndim != 2:
            raise EvaluationError("targets must be a two-dimensional array")
        dense = targets.toarray()
    else:
        try:
            dense = np.asarray(targets)
        except (TypeError, ValueError) as exc:
            raise EvaluationError("targets must be a rectangular numeric array") from exc
    if dense.ndim != 2:
        raise EvaluationError("targets must be a two-dimensional array")
    return np.asarray(dense, dtype=bool)


def _prepare_inputs(targets: object, scores: object) -> tuple[np.ndarray, np.ndarray]:
    target_array = as_dense_bool(targets)
    if sparse.issparse(scores):
        raise EvaluationError("scores must be a dense two-dimensional array")
    try:
        score_array = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("scores must be a rectangular numeric array") from exc
    if score_array.ndim != 2:
        raise EvaluationError("scores must be a two-dimensional array")
    if score_array.shape != target_array.shape:
        raise EvaluationError(
            f"targets and scores must have the same shape; got "
            f"{target_array.shape} and {score_array.shape}"
        )
    if not np.isfinite(score_array).all():
        raise EvaluationError("scores must contain only finite values")
    return target_array, score_array


def _average_precision_prepared(
    targets: np.ndarray,
    scores: np.ndarray,
    positive_counts: np.ndarray,
) -> np.ndarray:
    result = np.full(targets.shape[1], np.nan, dtype=np.float64)
    for term in np.flatnonzero(positive_counts):
        result[term] = average_precision_score(targets[:, term], scores[:, term])
    return result


def average_precision_per_term(targets: object, scores: object) -> np.ndarray:
    """Compute AP independently for each term, with NaN for unsupported terms."""
    target_array, score_array = _prepare_inputs(targets, scores)
    positive_counts = target_array.sum(axis=0, dtype=np.int64)
    return _average_precision_prepared(target_array, score_array, positive_counts)


def _validate_min_positives(min_positives: int) -> int:
    if (
        not isinstance(min_positives, Integral)
        or isinstance(min_positives, bool)
        or min_positives < 1
    ):
        raise EvaluationError("min_positives must be an integer >= 1")
    return int(min_positives)


def macro_average_precision(
    targets: object,
    scores: object,
    *,
    min_positives: int = 1,
) -> float:
    """Return unweighted macro AP over terms meeting the support threshold."""
    minimum = _validate_min_positives(min_positives)
    target_array, score_array = _prepare_inputs(targets, scores)
    positive_counts = target_array.sum(axis=0, dtype=np.int64)
    per_term = _average_precision_prepared(target_array, score_array, positive_counts)
    supported = per_term[positive_counts >= minimum]
    return float(supported.mean()) if supported.size else 0.0


def micro_average_precision(targets: object, scores: object) -> float:
    """Compute AP after pooling all protein-term pairs."""
    target_array, score_array = _prepare_inputs(targets, scores)
    if not target_array.any():
        return 0.0
    return float(average_precision_score(target_array.ravel(), score_array.ravel()))


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _micro_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict:
    tp = int(np.count_nonzero(targets & predictions))
    fp = int(np.count_nonzero(~targets & predictions))
    fn = int(np.count_nonzero(targets & ~predictions))
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _coerce_thresholds(thresholds: Iterable[float]) -> list[float]:
    try:
        raw_values = list(thresholds)
        values = np.asarray(raw_values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("thresholds must be a one-dimensional numeric iterable") from exc
    if values.ndim != 1:
        raise EvaluationError("thresholds must be a one-dimensional numeric iterable")
    if not np.isfinite(values).all():
        raise EvaluationError("thresholds must contain only finite values")
    if np.any((values < 0.0) | (values > 1.0)):
        raise EvaluationError("thresholds must be within [0, 1]")
    return [float(value) for value in values]


def sweep_thresholds(
    targets: object,
    scores: object,
    thresholds: Iterable[float],
) -> list[dict]:
    """Compute pooled confusion counts and micro metrics at each threshold."""
    target_array, score_array = _prepare_inputs(targets, scores)
    threshold_values = _coerce_thresholds(thresholds)
    rows = []
    for threshold in threshold_values:
        predictions = score_array >= threshold
        rows.append(
            {
                "threshold": threshold,
                **_micro_metrics(target_array, predictions),
                "predicted_positives": int(np.count_nonzero(predictions)),
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class ThresholdSelection:
    """The selected validation threshold and the complete threshold sweep."""

    threshold: float
    best: dict
    sweep: list[dict]


def select_threshold(
    targets: object,
    scores: object,
    thresholds: Iterable[float],
) -> ThresholdSelection:
    """Select validation micro-F1 with deterministic precision/recall tie-breaks."""
    threshold_values = _coerce_thresholds(thresholds)
    if not threshold_values:
        raise EvaluationError("thresholds must not be empty")
    sweep = sweep_thresholds(targets, scores, threshold_values)
    best = max(
        sweep,
        key=lambda row: (
            row["f1"],
            row["precision"],
            row["recall"],
            -row["threshold"],
        ),
    )
    return ThresholdSelection(threshold=best["threshold"], best=best, sweep=sweep)


def _safe_array_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros(numerator.shape, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def _mean_or_zero(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def _classification_summary(targets: np.ndarray, predictions: np.ndarray) -> dict:
    positive_counts = targets.sum(axis=0, dtype=np.int64)
    tp = (targets & predictions).sum(axis=0, dtype=np.int64)
    fp = (~targets & predictions).sum(axis=0, dtype=np.int64)
    fn = (targets & ~predictions).sum(axis=0, dtype=np.int64)

    precision = _safe_array_ratio(tp, tp + fp)
    recall = _safe_array_ratio(tp, tp + fn)
    f1 = _safe_array_ratio(2 * tp, 2 * tp + fp + fn)

    def macro_block(selected: np.ndarray, *, include_terms: bool) -> dict:
        block = {
            "precision": _mean_or_zero(precision[selected]),
            "recall": _mean_or_zero(recall[selected]),
            "f1": _mean_or_zero(f1[selected]),
        }
        if include_terms:
            block["terms"] = int(np.count_nonzero(selected))
        return block

    all_terms = np.ones(targets.shape[1], dtype=bool)
    supported = positive_counts >= 1
    supported_min5 = positive_counts >= 5
    predicted_positives = int(np.count_nonzero(predictions))
    proteins, terms = targets.shape
    return {
        "proteins": int(proteins),
        "terms": int(terms),
        "positive_pairs": int(positive_counts.sum()),
        "predicted_positives": predicted_positives,
        "predictions_per_protein": _ratio(predicted_positives, proteins),
        "micro": _micro_metrics(targets, predictions),
        "macro": macro_block(all_terms, include_terms=False),
        "supported_macro": macro_block(supported, include_terms=True),
        "supported_macro_min5": macro_block(supported_min5, include_terms=True),
        "zero_positive_terms": int(np.count_nonzero(positive_counts == 0)),
    }


def _truncated_mask(truncated: object, proteins: int) -> np.ndarray:
    try:
        mask = np.asarray(truncated)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("truncated must be a one-dimensional boolean mask") from exc
    if mask.ndim != 1 or mask.shape[0] != proteins or mask.dtype != np.dtype(bool):
        raise EvaluationError(
            f"truncated must be a one-dimensional boolean mask of length {proteins}"
        )
    return mask


def evaluate_at_threshold(
    targets: object,
    scores: object,
    threshold: float,
    *,
    truncated: object = None,
) -> dict:
    """Return JSON-safe Track A metrics at one fixed decision threshold."""
    target_array, score_array = _prepare_inputs(targets, scores)
    threshold_value = _coerce_thresholds([threshold])[0]
    predictions = score_array >= threshold_value
    result = {
        "threshold": threshold_value,
        **_classification_summary(target_array, predictions),
    }

    positive_counts = target_array.sum(axis=0, dtype=np.int64)
    per_term_ap = _average_precision_prepared(target_array, score_array, positive_counts)
    result["micro_ap"] = (
        float(average_precision_score(target_array.ravel(), score_array.ravel()))
        if target_array.any()
        else 0.0
    )
    for key, minimum in (("macro_ap", 1), ("macro_ap_min5", 5)):
        supported_ap = per_term_ap[positive_counts >= minimum]
        result[key] = _mean_or_zero(supported_ap)

    if truncated is not None:
        mask = _truncated_mask(truncated, target_array.shape[0])
        diagnostic_keys = (
            "proteins",
            "positive_pairs",
            "predicted_positives",
            "micro",
            "macro",
            "supported_macro",
            "zero_positive_terms",
        )
        diagnostics = {}
        for name, subset_mask in (("truncated", mask), ("untruncated", ~mask)):
            subset = _classification_summary(target_array[subset_mask], predictions[subset_mask])
            diagnostics[name] = {key: subset[key] for key in diagnostic_keys}
        result["diagnostics"] = diagnostics
    return result
