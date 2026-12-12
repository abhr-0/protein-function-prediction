from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

from pfpred.evaluate import (
    EvaluationError,
    as_dense_bool,
    average_precision_per_term,
    evaluate_at_threshold,
    macro_average_precision,
    micro_average_precision,
    select_threshold,
    sweep_thresholds,
)

TARGETS = np.array(
    [
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 0],
    ]
)
SCORES = np.array(
    [
        [0.9, 0.2, 0.7],
        [0.8, 0.4, 0.6],
        [0.1, 0.3, 0.5],
    ]
)
AP_TARGETS = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
    ]
)
AP_SCORES = np.array(
    [
        [0.9, 0.8, 0.2],
        [0.1, 0.6, 0.3],
    ]
)


def test_as_dense_bool_accepts_dense_and_sparse_targets() -> None:
    dense = as_dense_bool(TARGETS)
    from_sparse = as_dense_bool(sparse.csr_matrix(TARGETS))

    assert dense.dtype == np.dtype(bool)
    assert dense.shape == TARGETS.shape
    np.testing.assert_array_equal(dense, TARGETS.astype(bool))
    np.testing.assert_array_equal(from_sparse, dense)


@pytest.mark.parametrize("shape", [(3,), (1, 1, 1)])
def test_as_dense_bool_rejects_non_2d_targets(shape: tuple[int, ...]) -> None:
    with pytest.raises(EvaluationError, match="two-dimensional"):
        as_dense_bool(np.zeros(shape))


def test_average_precision_per_term_has_hand_computed_values_and_nan() -> None:
    result = average_precision_per_term(AP_TARGETS, AP_SCORES)

    assert result.dtype == np.float64
    assert result.shape == (3,)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.5)
    assert np.isnan(result[2])


def test_average_precision_accepts_sparse_targets() -> None:
    targets = sparse.csr_matrix(AP_TARGETS)

    np.testing.assert_allclose(average_precision_per_term(targets, AP_SCORES)[:2], [1.0, 0.5])
    assert macro_average_precision(targets, AP_SCORES) == pytest.approx(0.75)
    assert micro_average_precision(targets, AP_SCORES) == pytest.approx(5.0 / 6.0)


def test_macro_average_precision_honors_minimum_support() -> None:
    assert macro_average_precision(AP_TARGETS, AP_SCORES, min_positives=1) == pytest.approx(0.75)
    assert macro_average_precision(AP_TARGETS, AP_SCORES, min_positives=2) == 0.0


@pytest.mark.parametrize("minimum", [0, -1, True, 1.5])
def test_macro_average_precision_validates_minimum_support(minimum: object) -> None:
    with pytest.raises(EvaluationError, match="min_positives"):
        macro_average_precision(AP_TARGETS, AP_SCORES, min_positives=minimum)


def test_average_precision_with_no_positives_is_zero_or_nan_as_specified() -> None:
    targets = np.zeros((2, 3), dtype=int)

    assert np.isnan(average_precision_per_term(targets, SCORES[:2])).all()
    assert macro_average_precision(targets, SCORES[:2]) == 0.0
    assert micro_average_precision(targets, SCORES[:2]) == 0.0


def test_threshold_sweep_matches_hand_computed_micro_counts() -> None:
    rows = sweep_thresholds(TARGETS, SCORES, [0.0, 0.5, 1.0])

    assert [row["threshold"] for row in rows] == [0.0, 0.5, 1.0]
    assert rows[0] == {
        "threshold": 0.0,
        "precision": pytest.approx(5.0 / 9.0),
        "recall": 1.0,
        "f1": pytest.approx(5.0 / 7.0),
        "tp": 5,
        "fp": 4,
        "fn": 0,
        "predicted_positives": 9,
    }
    assert rows[1] == {
        "threshold": 0.5,
        "precision": 0.6,
        "recall": 0.6,
        "f1": 0.6,
        "tp": 3,
        "fp": 2,
        "fn": 2,
        "predicted_positives": 5,
    }
    assert rows[2] == {
        "threshold": 1.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": 5,
        "predicted_positives": 0,
    }


def test_select_threshold_preserves_sweep_order_and_uses_lower_threshold_on_tie() -> None:
    selection = select_threshold(np.array([[1]]), np.array([[0.5]]), [0.75, 0.5, 0.25])

    assert [row["threshold"] for row in selection.sweep] == [0.75, 0.5, 0.25]
    assert selection.threshold == 0.25
    assert selection.best is selection.sweep[2]


def test_select_threshold_breaks_f1_tie_by_higher_precision() -> None:
    targets = np.array([[1], [0], [0], [1]])
    scores = np.array([[0.9], [0.8], [0.7], [0.6]])

    selection = select_threshold(targets, scores, [0.55, 0.85])

    assert selection.sweep[0]["f1"] == pytest.approx(2.0 / 3.0)
    assert selection.sweep[1]["f1"] == pytest.approx(2.0 / 3.0)
    assert selection.sweep[0]["precision"] == 0.5
    assert selection.sweep[1]["precision"] == 1.0
    assert selection.threshold == 0.85


def test_select_threshold_rejects_empty_thresholds() -> None:
    with pytest.raises(EvaluationError, match="must not be empty"):
        select_threshold(TARGETS, SCORES, [])


@pytest.mark.parametrize("thresholds", [[np.nan], [np.inf], [-0.1], [1.1]])
def test_sweep_thresholds_rejects_invalid_thresholds(thresholds: list[float]) -> None:
    with pytest.raises(EvaluationError, match="threshold"):
        sweep_thresholds(TARGETS, SCORES, thresholds)


def test_evaluate_at_threshold_returns_hand_computed_metrics() -> None:
    result = evaluate_at_threshold(TARGETS, SCORES, 0.5)

    assert result["threshold"] == 0.5
    assert result["proteins"] == 3
    assert result["terms"] == 3
    assert result["positive_pairs"] == 5
    assert result["predicted_positives"] == 5
    assert result["predictions_per_protein"] == pytest.approx(5.0 / 3.0)
    assert result["micro"] == {
        "precision": 0.6,
        "recall": 0.6,
        "f1": 0.6,
        "tp": 3,
        "fp": 2,
        "fn": 2,
    }
    assert result["macro"] == {
        "precision": pytest.approx(4.0 / 9.0),
        "recall": pytest.approx(2.0 / 3.0),
        "f1": 0.5,
    }
    assert result["supported_macro"] == {
        **result["macro"],
        "terms": 3,
    }
    assert result["supported_macro_min5"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "terms": 0,
    }
    assert result["zero_positive_terms"] == 0
    assert result["micro_ap"] == pytest.approx(92.0 / 105.0)
    assert result["macro_ap"] == 1.0
    assert result["macro_ap_min5"] == 0.0
    assert "diagnostics" not in result
    json.dumps(result, allow_nan=False)


def test_evaluate_with_all_zero_predictions_uses_zero_division_semantics() -> None:
    result = evaluate_at_threshold(TARGETS, SCORES, 1.0)

    assert result["predicted_positives"] == 0
    assert result["predictions_per_protein"] == 0.0
    assert result["micro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": 5,
    }
    assert result["macro"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert result["supported_macro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "terms": 3,
    }


def test_evaluate_with_no_true_positives_has_finite_zero_metrics() -> None:
    result = evaluate_at_threshold(np.zeros((2, 3)), SCORES[:2], 0.5)

    assert result["positive_pairs"] == 0
    assert result["predicted_positives"] == 4
    assert result["micro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0,
        "fp": 4,
        "fn": 0,
    }
    assert result["macro"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert result["supported_macro"]["terms"] == 0
    assert result["zero_positive_terms"] == 3
    assert result["micro_ap"] == 0.0
    assert result["macro_ap"] == 0.0
    assert result["macro_ap_min5"] == 0.0
    json.dumps(result, allow_nan=False)


def test_supported_macro_min5_uses_five_positive_cutoff() -> None:
    targets = np.array(
        [
            [1, 0],
            [1, 0],
            [1, 1],
            [1, 0],
            [1, 0],
        ]
    )
    scores = np.where(targets, 0.9, 0.1)

    result = evaluate_at_threshold(targets, scores, 0.5)

    assert result["supported_macro"]["terms"] == 2
    assert result["supported_macro_min5"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "terms": 1,
    }
    assert result["macro_ap_min5"] == 1.0


def test_truncated_diagnostics_have_subset_specific_metrics() -> None:
    result = evaluate_at_threshold(TARGETS, SCORES, 0.5, truncated=np.array([True, False, False]))

    assert set(result["diagnostics"]) == {"truncated", "untruncated"}
    truncated = result["diagnostics"]["truncated"]
    assert truncated["proteins"] == 1
    assert truncated["positive_pairs"] == 2
    assert truncated["predicted_positives"] == 2
    assert truncated["micro"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "tp": 2,
        "fp": 0,
        "fn": 0,
    }
    assert truncated["macro"] == {
        "precision": pytest.approx(2.0 / 3.0),
        "recall": pytest.approx(2.0 / 3.0),
        "f1": pytest.approx(2.0 / 3.0),
    }
    assert truncated["supported_macro"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "terms": 2,
    }
    assert truncated["zero_positive_terms"] == 1

    untruncated = result["diagnostics"]["untruncated"]
    assert untruncated["proteins"] == 2
    assert untruncated["positive_pairs"] == 3
    assert untruncated["predicted_positives"] == 3
    assert untruncated["micro"] == {
        "precision": pytest.approx(1.0 / 3.0),
        "recall": pytest.approx(1.0 / 3.0),
        "f1": pytest.approx(1.0 / 3.0),
        "tp": 1,
        "fp": 2,
        "fn": 2,
    }
    assert untruncated["macro"] == {
        "precision": pytest.approx(1.0 / 3.0),
        "recall": pytest.approx(1.0 / 3.0),
        "f1": pytest.approx(1.0 / 3.0),
    }
    assert untruncated["supported_macro"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "terms": 2,
    }
    assert untruncated["zero_positive_terms"] == 1
    json.dumps(result, allow_nan=False)


def test_truncated_diagnostics_handle_an_empty_subset() -> None:
    result = evaluate_at_threshold(TARGETS, SCORES, 0.5, truncated=np.zeros(3, dtype=bool))

    empty = result["diagnostics"]["truncated"]
    assert empty["proteins"] == 0
    assert empty["positive_pairs"] == 0
    assert empty["predicted_positives"] == 0
    assert empty["micro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }
    assert empty["macro"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert empty["supported_macro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "terms": 0,
    }
    assert empty["zero_positive_terms"] == 3
    assert result["diagnostics"]["untruncated"]["proteins"] == 3
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "mask",
    [np.array([True, False]), np.array([[True, False, True]]), np.array([1, 0, 1])],
)
def test_truncated_mask_is_validated(mask: np.ndarray) -> None:
    with pytest.raises(EvaluationError, match="truncated"):
        evaluate_at_threshold(TARGETS, SCORES, 0.5, truncated=mask)


@pytest.mark.parametrize(
    ("targets", "scores"),
    [
        (np.zeros((2, 2)), np.zeros((2, 3))),
        (np.zeros((2, 2)), np.zeros(4)),
        (np.zeros(4), np.zeros((2, 2))),
    ],
)
def test_metrics_reject_shape_errors(targets: np.ndarray, scores: np.ndarray) -> None:
    with pytest.raises(EvaluationError):
        average_precision_per_term(targets, scores)


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf])
def test_metrics_reject_non_finite_scores(bad_score: float) -> None:
    scores = SCORES.copy()
    scores[0, 0] = bad_score

    with pytest.raises(EvaluationError, match="finite"):
        average_precision_per_term(TARGETS, scores)
