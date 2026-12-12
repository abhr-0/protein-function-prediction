from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

from pfpred.models import (
    BinaryRelevanceLR,
    ModelError,
    SingleHeadMLP,
    fit_lr_grid,
)

RNG = np.random.default_rng(17)
X_TRAIN = RNG.normal(size=(18, 4)).astype(np.float32)
Y_TRAIN = np.column_stack(
    (
        np.arange(18) % 2,
        np.arange(18) % 3 == 0,
        X_TRAIN[:, 0] + 0.25 * X_TRAIN[:, 1] > 0,
    )
).astype(np.float32)
X_VAL = RNG.normal(size=(12, 4)).astype(np.float32)
Y_VAL = np.column_stack(
    (
        np.arange(12) % 2,
        np.arange(12) % 3 == 0,
        X_VAL[:, 0] + 0.25 * X_VAL[:, 1] > 0,
    )
).astype(np.float32)


def _lr(**overrides) -> BinaryRelevanceLR:
    parameters = {
        "C": 0.5,
        "class_weight": "balanced",
        "max_iter": 200,
        "n_jobs": 1,
        "random_state": 7,
    }
    parameters.update(overrides)
    return BinaryRelevanceLR(**parameters)


def _fit_mlp(model: SingleHeadMLP, *, max_epochs: int = 3) -> dict:
    return model.fit(
        X_TRAIN,
        sparse.csr_matrix(Y_TRAIN),
        X_VAL,
        sparse.csr_matrix(Y_VAL),
        batch_size=5,
        learning_rate=0.01,
        weight_decay=0.001,
        max_epochs=max_epochs,
        patience=2,
    )


def test_lr_fit_scores_probabilities_and_weight_round_trip(tmp_path) -> None:
    model = _lr().fit(X_TRAIN, sparse.csr_matrix(Y_TRAIN))

    assert model.coef_.shape == (3, 4)
    assert model.coef_.dtype == np.float32
    assert model.intercept_.shape == (3,)
    assert model.intercept_.dtype == np.float32
    assert model.n_iter_.shape == (3,)
    assert np.issubdtype(model.n_iter_.dtype, np.integer)
    assert model.nonconverged_terms_ == int(np.count_nonzero(model.n_iter_ >= 200))
    assert model.converged_ == (model.nonconverged_terms_ == 0)

    scores = model.decision_function(X_VAL)
    probabilities = model.predict_proba(X_VAL)
    assert scores.shape == (12, 3)
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()
    assert probabilities.shape == scores.shape
    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

    path = tmp_path / "nested" / "lr_weights.npz"
    model.save_weights(path)
    with np.load(path, allow_pickle=False) as archive:
        loaded = BinaryRelevanceLR.from_arrays(
            {key: archive[key] for key in archive.files}, max_iter=200
        )
    np.testing.assert_array_equal(loaded.coef_, model.coef_)
    np.testing.assert_array_equal(loaded.intercept_, model.intercept_)
    np.testing.assert_array_equal(loaded.n_iter_, model.n_iter_)
    np.testing.assert_array_equal(loaded.decision_function(X_VAL), scores)
    np.testing.assert_array_equal(loaded.predict_proba(X_VAL), probabilities)


def test_lr_repeated_fit_is_deterministic() -> None:
    first = _lr().fit(X_TRAIN, Y_TRAIN)
    second = _lr().fit(X_TRAIN, Y_TRAIN)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.intercept_, second.intercept_)
    np.testing.assert_array_equal(first.n_iter_, second.n_iter_)
    np.testing.assert_array_equal(first.decision_function(X_VAL), second.decision_function(X_VAL))


def test_lr_rejects_shape_and_single_class_targets() -> None:
    with pytest.raises(ModelError, match="positive and negative"):
        _lr().fit(X_TRAIN, np.ones((18, 2), dtype=np.float32))
    with pytest.raises(ModelError, match="18 rows"):
        _lr().fit(X_TRAIN, Y_TRAIN[:-1])
    with pytest.raises(ModelError, match="binary"):
        _lr().fit(X_TRAIN, np.full((18, 2), 0.5, dtype=np.float32))


def test_lr_from_arrays_validates_shapes_and_finiteness() -> None:
    arrays = {
        "coef": np.zeros((2, 4), dtype=np.float32),
        "intercept": np.zeros(2, dtype=np.float32),
        "n_iter": np.ones(2, dtype=np.int64),
    }
    bad_shape = {**arrays, "intercept": np.zeros(3, dtype=np.float32)}
    with pytest.raises(ModelError, match="intercept"):
        BinaryRelevanceLR.from_arrays(bad_shape)
    bad_value = {**arrays, "coef": np.full((2, 4), np.nan, dtype=np.float32)}
    with pytest.raises(ModelError, match="finite"):
        BinaryRelevanceLR.from_arrays(bad_value)


def test_lr_grid_records_candidates_and_selects_validation_winner() -> None:
    result = fit_lr_grid(
        X_TRAIN,
        sparse.csr_matrix(Y_TRAIN),
        X_VAL,
        sparse.csr_matrix(Y_VAL),
        C_values=[0.05, 1.0],
        class_weights=[None, "balanced"],
        solver="lbfgs",
        max_iter=300,
        tol=1e-4,
        n_jobs=1,
        seed=7,
    )

    assert len(result.candidates) == 4
    assert [(row["C"], row["class_weight"]) for row in result.candidates] == [
        (0.05, None),
        (0.05, "balanced"),
        (1.0, None),
        (1.0, "balanced"),
    ]
    eligible = [(index, row) for index, row in enumerate(result.candidates) if row["converged"]]
    assert eligible
    best_index, best = max(
        eligible,
        key=lambda item: (
            item[1]["validation_macro_ap"],
            item[1]["validation_macro_ap_min5"],
            item[1]["validation_micro_ap"],
            -item[0],
        ),
    )
    assert result.selected is result.candidates[best_index]
    assert result.selected == best
    assert result.convergence == {
        "all_terms_converged": True,
        "max_iter": 300,
        "nonconverged_terms": 0,
        "terms": 3,
    }
    np.testing.assert_array_equal(result.validation_scores, result.model.predict_proba(X_VAL))
    json.dumps(
        {"candidates": result.candidates, "selected": result.selected, **result.convergence},
        allow_nan=False,
    )


def test_lr_nonconvergence_is_reported_and_excluded_from_grid_selection() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = _lr(C=100.0, max_iter=1, tol=1e-10).fit(X_TRAIN, Y_TRAIN)
        assert model.nonconverged_terms_ > 0
        assert not model.converged_
        with pytest.raises(ModelError, match="no logistic regression candidate fully converged"):
            fit_lr_grid(
                X_TRAIN,
                Y_TRAIN,
                X_VAL,
                Y_VAL,
                C_values=[100.0],
                class_weights=[None],
                solver="lbfgs",
                max_iter=1,
                tol=1e-10,
                n_jobs=1,
                seed=7,
            )


def test_mlp_missing_torch_has_an_actionable_error() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("torch is installed")
    model = SingleHeadMLP(input_dim=4, hidden=5, n_terms=3, dropout=0.1)
    with pytest.raises(ModelError, match="uv sync --extra embed"):
        _fit_mlp(model)


def test_mlp_fit_score_and_weight_round_trip(tmp_path) -> None:
    pytest.importorskip("torch")
    model = SingleHeadMLP(input_dim=4, hidden=5, n_terms=3, dropout=0.1, seed=11)

    report = _fit_mlp(model)
    assert 1 <= report["best_epoch"] <= report["epochs_run"] <= 3
    assert len(report["history"]) == report["epochs_run"]
    assert report["stopped_early"] == (report["epochs_run"] < 3)
    assert report["converged"] == report["stopped_early"]
    assert "mean_" not in report
    assert "std_" not in report
    assert model.mean_ is not None and model.mean_.shape == (4,)
    assert model.std_ is not None and np.all(model.std_ >= 1e-6)
    np.testing.assert_allclose(model.mean_, X_TRAIN.mean(axis=0), rtol=1e-6, atol=1e-6)
    for row in report["history"]:
        assert set(row) == {
            "epoch",
            "train_loss",
            "val_loss",
            "val_macro_ap",
            "val_micro_ap",
            "epoch_seconds",
        }
    json.dumps(report, allow_nan=False)

    scores = model.decision_function(X_VAL)
    probabilities = model.predict_proba(X_VAL)
    assert scores.shape == (12, 3)
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()
    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

    path = tmp_path / "mlp_weights.npz"
    model.save_weights(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    assert {"__mean__", "__std__"} <= set(arrays)
    loaded = SingleHeadMLP.from_arrays(
        arrays, input_dim=4, hidden=5, n_terms=3, dropout=0.1, seed=11
    )
    np.testing.assert_array_equal(loaded.mean_, model.mean_)
    np.testing.assert_array_equal(loaded.std_, model.std_)
    np.testing.assert_array_equal(loaded.decision_function(X_VAL), scores)
    np.testing.assert_array_equal(loaded.predict_proba(X_VAL), probabilities)


def test_mlp_restores_best_epoch_and_stops_on_patience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")

    def fit_with_scores(model: SingleHeadMLP, epochs: int, scores: list[float]) -> dict:
        sequence = iter(scores)
        monkeypatch.setattr(
            "pfpred.models.macro_average_precision",
            lambda *args, **kwargs: next(sequence),
        )
        return model.fit(
            X_TRAIN,
            sparse.csr_matrix(Y_TRAIN),
            X_VAL,
            sparse.csr_matrix(Y_VAL),
            batch_size=5,
            learning_rate=0.01,
            weight_decay=0.001,
            max_epochs=epochs,
            patience=1,
        )

    long_model = SingleHeadMLP(input_dim=4, hidden=4, n_terms=3, dropout=0.2, seed=31)
    long_report = fit_with_scores(long_model, 4, [0.1, 0.5, 0.2])
    short_model = SingleHeadMLP(input_dim=4, hidden=4, n_terms=3, dropout=0.2, seed=31)
    short_report = fit_with_scores(short_model, 2, [0.1, 0.5])

    assert long_report["best_epoch"] == 2
    assert long_report["epochs_run"] == 3
    assert long_report["stopped_early"] is True
    assert short_report["best_epoch"] == 2
    np.testing.assert_array_equal(
        long_model.decision_function(X_VAL), short_model.decision_function(X_VAL)
    )


def test_mlp_repeated_fit_is_deterministic() -> None:
    pytest.importorskip("torch")
    first = SingleHeadMLP(input_dim=4, hidden=4, n_terms=3, dropout=0.2, seed=23)
    second = SingleHeadMLP(input_dim=4, hidden=4, n_terms=3, dropout=0.2, seed=23)

    first_report = _fit_mlp(first, max_epochs=2)
    second_report = _fit_mlp(second, max_epochs=2)

    assert first_report["best_epoch"] == second_report["best_epoch"]
    assert first_report["epochs_run"] == second_report["epochs_run"]
    for first_row, second_row in zip(
        first_report["history"], second_report["history"], strict=True
    ):
        for key in ("epoch", "train_loss", "val_loss", "val_macro_ap", "val_micro_ap"):
            assert first_row[key] == second_row[key]
    np.testing.assert_array_equal(first.decision_function(X_VAL), second.decision_function(X_VAL))
