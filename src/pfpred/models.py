"""Train-only binary-relevance models and validation-based model selection."""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from pfpred.evaluate import macro_average_precision, micro_average_precision
from pfpred.io import write_npz_atomic


class ModelError(ValueError):
    """Raised when model inputs, weights, or runtime requirements are invalid."""


def _integer(value: object, *, name: str, minimum: int = 0) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ModelError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _features(
    values: object,
    *,
    name: str = "X",
    n_features: int | None = None,
    allow_empty: bool = True,
) -> np.ndarray:
    if sparse.issparse(values):
        raise ModelError(f"{name} must be a dense two-dimensional array")
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelError(f"{name} must be a rectangular numeric array") from exc
    if array.ndim != 2:
        raise ModelError(f"{name} must be a two-dimensional array")
    if array.shape[1] == 0 or (not allow_empty and array.shape[0] == 0):
        raise ModelError(f"{name} must have at least one row and one feature")
    if n_features is not None and array.shape[1] != n_features:
        raise ModelError(f"{name} must have {n_features} features; got {array.shape[1]}")
    if not np.isfinite(array).all():
        raise ModelError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float32)


def _targets(
    values: object,
    *,
    name: str = "Y",
    n_samples: int | None = None,
    n_terms: int | None = None,
) -> np.ndarray | sparse.csr_matrix:
    if sparse.issparse(values):
        if values.ndim != 2:
            raise ModelError(f"{name} must be a two-dimensional array")
        targets = values.tocsr(copy=True)
        targets.sum_duplicates()
        data = targets.data
        try:
            valid = np.isfinite(data).all() and np.all((data == 0.0) | (data == 1.0))
        except TypeError as exc:
            raise ModelError(f"{name} must contain numeric binary values") from exc
        if not valid:
            raise ModelError(f"{name} must contain only finite binary values")
        targets.eliminate_zeros()
        result: np.ndarray | sparse.csr_matrix = targets.astype(np.float32)
    else:
        try:
            array = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelError(f"{name} must be a rectangular numeric array") from exc
        if array.ndim != 2:
            raise ModelError(f"{name} must be a two-dimensional array")
        if not np.isfinite(array).all() or not np.all((array == 0.0) | (array == 1.0)):
            raise ModelError(f"{name} must contain only finite binary values")
        result = np.ascontiguousarray(array, dtype=np.float32)

    if result.shape[0] == 0 or result.shape[1] == 0:
        raise ModelError(f"{name} must have at least one row and one term")
    if n_samples is not None and result.shape[0] != n_samples:
        raise ModelError(f"{name} must have {n_samples} rows; got {result.shape[0]}")
    if n_terms is not None and result.shape[1] != n_terms:
        raise ModelError(f"{name} must have {n_terms} terms; got {result.shape[1]}")
    return result


def _positive_counts(targets: np.ndarray | sparse.csr_matrix) -> np.ndarray:
    if sparse.issparse(targets):
        return np.asarray(targets.sum(axis=0), dtype=np.int64).ravel()
    return targets.sum(axis=0, dtype=np.int64)


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ModelError(
            "SingleHeadMLP requires PyTorch; install it with 'uv sync --extra embed'."
        ) from exc
    return torch


def _torch_device(torch, name: str):
    try:
        device = torch.device(name)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ModelError(f"invalid torch device {name!r}") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ModelError("SingleHeadMLP device must be 'cpu', 'cuda', or 'cuda:<index>'")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ModelError(f"CUDA device {name!r} was requested but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ModelError(f"CUDA device {name!r} was requested but does not exist")
    return device


class BinaryRelevanceLR:
    """Independent logistic regressions with shared hyperparameters for every term."""

    def __init__(
        self,
        *,
        C: float,
        class_weight: str | None,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        tol: float = 1e-4,
        n_jobs: int | None = 1,
        random_state: int = 42,
    ) -> None:
        if (
            not isinstance(C, (int, float))
            or isinstance(C, bool)
            or not math.isfinite(C)
            or C <= 0.0
        ):
            raise ModelError("C must be a finite number > 0")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not math.isfinite(tol):
            raise ModelError("tol must be a finite number > 0")
        if tol <= 0.0:
            raise ModelError("tol must be a finite number > 0")
        self.C = float(C)
        self.class_weight = class_weight
        self.solver = solver
        self.max_iter = _integer(max_iter, name="max_iter", minimum=1)
        self.tol = float(tol)
        self.n_jobs = None if n_jobs is None else _integer(n_jobs, name="n_jobs", minimum=-1000)
        if self.n_jobs == 0:
            raise ModelError("n_jobs must be non-zero or None")
        self.random_state = _integer(random_state, name="random_state", minimum=0)

    def fit(self, X: np.ndarray, Y) -> BinaryRelevanceLR:
        """Fit one binary logistic estimator per term using training rows only."""
        features = _features(X, allow_empty=False)
        targets = _targets(Y, n_samples=features.shape[0])
        positives = _positive_counts(targets)
        unsupported = np.flatnonzero((positives == 0) | (positives == features.shape[0]))
        if unsupported.size:
            preview = unsupported[:10].tolist()
            raise ModelError(
                "every term must have both positive and negative training examples; "
                f"invalid term indices include {preview}"
            )

        estimator = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            solver=self.solver,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )
        classifier = OneVsRestClassifier(estimator, n_jobs=self.n_jobs)
        try:
            with warnings.catch_warnings():
                # Convergence is recorded per term from n_iter_; avoid one warning
                # per term per candidate flooding the run log.
                warnings.simplefilter("ignore", ConvergenceWarning)
                classifier.fit(features, targets)
        except (TypeError, ValueError) as exc:
            raise ModelError(f"logistic regression fitting failed: {exc}") from exc

        self.coef_ = np.asarray(
            np.vstack([term.coef_[0] for term in classifier.estimators_]), dtype=np.float32
        )
        self.intercept_ = np.asarray(
            [term.intercept_[0] for term in classifier.estimators_], dtype=np.float32
        )
        self.n_iter_ = np.asarray(
            [term.n_iter_[0] for term in classifier.estimators_], dtype=np.int64
        )
        if not np.isfinite(self.coef_).all() or not np.isfinite(self.intercept_).all():
            raise ModelError("logistic regression produced non-finite weights")
        return self

    def _weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not all(hasattr(self, name) for name in ("coef_", "intercept_", "n_iter_")):
            raise ModelError("BinaryRelevanceLR is not fitted")
        return self.coef_, self.intercept_, self.n_iter_

    @property
    def nonconverged_terms_(self) -> int:
        """Number of terms whose solver reached the iteration limit."""
        _coef, _intercept, iterations = self._weights()
        return int(np.count_nonzero(iterations >= self.max_iter))

    @property
    def converged_(self) -> bool:
        """Whether every term converged before the iteration limit."""
        return self.nonconverged_terms_ == 0

    def decision_function(self, X) -> np.ndarray:
        """Return one float32 logit column per term."""
        coef, intercept, _iterations = self._weights()
        features = _features(X, n_features=coef.shape[1])
        scores = features @ coef.T + intercept
        return np.asarray(scores, dtype=np.float32)

    def predict_proba(self, X) -> np.ndarray:
        """Return independent sigmoid probabilities for every protein-term pair."""
        return np.asarray(expit(self.decision_function(X)), dtype=np.float32)

    def save_weights(self, path: Path) -> None:
        """Atomically save the arrays needed for evaluation without refitting."""
        coef, intercept, iterations = self._weights()
        write_npz_atomic(path, coef=coef, intercept=intercept, n_iter=iterations)

    @classmethod
    def from_arrays(
        cls, arrays: Mapping[str, np.ndarray], *, max_iter: int = 1000
    ) -> BinaryRelevanceLR:
        """Restore evaluation-only logistic weights from a NumPy archive mapping."""
        missing = {"coef", "intercept", "n_iter"} - set(arrays)
        if missing:
            raise ModelError(f"missing logistic weight array(s): {sorted(missing)}")
        try:
            coef = np.asarray(arrays["coef"], dtype=np.float32)
            intercept = np.asarray(arrays["intercept"], dtype=np.float32)
            raw_iterations = np.asarray(arrays["n_iter"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelError("logistic weight arrays must be numeric") from exc
        if coef.ndim != 2 or 0 in coef.shape:
            raise ModelError("coef must be a non-empty two-dimensional array")
        if intercept.shape != (coef.shape[0],):
            raise ModelError(f"intercept must have shape {(coef.shape[0],)}")
        if raw_iterations.shape != (coef.shape[0],):
            raise ModelError(f"n_iter must have shape {(coef.shape[0],)}")
        if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
            raise ModelError("logistic weights must contain only finite values")
        try:
            valid_iterations = (
                np.isfinite(raw_iterations).all()
                and np.all(raw_iterations >= 0)
                and np.all(raw_iterations == np.floor(raw_iterations))
            )
        except TypeError as exc:
            raise ModelError("n_iter must contain non-negative integer values") from exc
        if not valid_iterations:
            raise ModelError("n_iter must contain non-negative integer values")
        model = cls(C=1.0, class_weight=None, max_iter=max_iter)
        model.coef_ = np.ascontiguousarray(coef, dtype=np.float32)
        model.intercept_ = np.ascontiguousarray(intercept, dtype=np.float32)
        model.n_iter_ = np.asarray(raw_iterations, dtype=np.int64)
        return model


@dataclass(slots=True)
class LRSearchResult:
    """The selected logistic model and its complete validation-search record."""

    model: BinaryRelevanceLR
    validation_scores: np.ndarray
    candidates: list[dict]
    selected: dict
    convergence: dict


def fit_lr_grid(
    X_train,
    Y_train,
    X_val,
    Y_val,
    *,
    C_values: Sequence[float],
    class_weights: Sequence[str | None],
    solver: str,
    max_iter: int,
    tol: float,
    n_jobs: int | None,
    seed: int,
) -> LRSearchResult:
    """Fit and validate every logistic candidate, selecting only converged fits."""
    candidates: list[dict] = []
    best_model: BinaryRelevanceLR | None = None
    best_scores: np.ndarray | None = None
    best_index: int | None = None
    best_key: tuple[float, float, float] | None = None

    for C in C_values:
        for class_weight in class_weights:
            model = BinaryRelevanceLR(
                C=C,
                class_weight=class_weight,
                solver=solver,
                max_iter=max_iter,
                tol=tol,
                n_jobs=n_jobs,
                random_state=seed,
            )
            started = time.perf_counter()
            model.fit(X_train, Y_train)
            fit_seconds = time.perf_counter() - started
            scores = model.predict_proba(X_val)
            macro_ap = macro_average_precision(Y_val, scores, min_positives=1)
            macro_ap_min5 = macro_average_precision(Y_val, scores, min_positives=5)
            micro_ap = micro_average_precision(Y_val, scores)
            candidate = {
                "C": float(model.C),
                "class_weight": model.class_weight,
                "fit_seconds": float(fit_seconds),
                "converged": bool(model.converged_),
                "nonconverged_terms": int(model.nonconverged_terms_),
                "validation_macro_ap": float(macro_ap),
                "validation_macro_ap_min5": float(macro_ap_min5),
                "validation_micro_ap": float(micro_ap),
            }
            index = len(candidates)
            candidates.append(candidate)
            key = (macro_ap, macro_ap_min5, micro_ap)
            if model.converged_ and (best_key is None or key > best_key):
                best_model = model
                best_scores = scores
                best_index = index
                best_key = key

    if best_model is None or best_scores is None or best_index is None:
        raise ModelError(
            f"no logistic regression candidate fully converged within max_iter={max_iter}"
        )
    selected = candidates[best_index]
    convergence = {
        "all_terms_converged": bool(best_model.converged_),
        "max_iter": int(best_model.max_iter),
        "nonconverged_terms": int(best_model.nonconverged_terms_),
        "terms": int(best_model.coef_.shape[0]),
    }
    return LRSearchResult(
        model=best_model,
        validation_scores=best_scores,
        candidates=candidates,
        selected=selected,
        convergence=convergence,
    )


class SingleHeadMLP:
    """One multi-label MLP head trained with BCE-with-logits and early stopping."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden: int,
        n_terms: int,
        dropout: float,
        device: str = "cpu",
        seed: int = 42,
        standardize: bool = True,
    ) -> None:
        self.input_dim = _integer(input_dim, name="input_dim", minimum=1)
        self.hidden = _integer(hidden, name="hidden", minimum=1)
        self.n_terms = _integer(n_terms, name="n_terms", minimum=1)
        if (
            not isinstance(dropout, (int, float))
            or isinstance(dropout, bool)
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ModelError("dropout must be a finite number in [0, 1)")
        if not isinstance(device, str) or not device:
            raise ModelError("device must be a non-empty string")
        if not isinstance(standardize, bool):
            raise ModelError("standardize must be a boolean")
        self.dropout = float(dropout)
        self.device = device
        self.seed = _integer(seed, name="seed", minimum=0)
        self.standardize = standardize
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self._module = None

    def _build_module(self):
        torch = _require_torch()
        device = _torch_device(torch, self.device)
        torch.manual_seed(self.seed)
        module = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, self.hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden, self.n_terms),
        )
        module.to(device)
        self._module = module
        return torch, module, device

    def _ready_module(self):
        if self._module is None or self.mean_ is None or self.std_ is None:
            raise ModelError("SingleHeadMLP is not fitted")
        return self._module

    def fit(
        self,
        X_train,
        Y_train,
        X_val,
        Y_val,
        *,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        max_epochs: int,
        patience: int,
    ) -> dict:
        """Fit on train rows only and restore the best validation-macro-AP epoch."""
        batch_size = _integer(batch_size, name="batch_size", minimum=1)
        max_epochs = _integer(max_epochs, name="max_epochs", minimum=1)
        patience = _integer(patience, name="patience", minimum=1)
        for value, name in ((learning_rate, "learning_rate"), (weight_decay, "weight_decay")):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ModelError(f"{name} must be a finite number >= 0")

        train_x = _features(X_train, name="X_train", n_features=self.input_dim, allow_empty=False)
        train_y = _targets(
            Y_train, name="Y_train", n_samples=train_x.shape[0], n_terms=self.n_terms
        )
        val_x = _features(X_val, name="X_val", n_features=self.input_dim, allow_empty=False)
        val_y = _targets(Y_val, name="Y_val", n_samples=val_x.shape[0], n_terms=self.n_terms)
        started = time.perf_counter()

        if self.standardize:
            self.mean_ = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
            self.std_ = np.maximum(train_x.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
        else:
            self.mean_ = np.zeros(self.input_dim, dtype=np.float32)
            self.std_ = np.ones(self.input_dim, dtype=np.float32)
        standardized_train = np.ascontiguousarray(
            (train_x - self.mean_) / self.std_, dtype=np.float32
        )
        standardized_val = np.ascontiguousarray((val_x - self.mean_) / self.std_, dtype=np.float32)
        dense_train_y = train_y.toarray() if sparse.issparse(train_y) else train_y
        dense_val_y = val_y.toarray() if sparse.issparse(val_y) else val_y

        torch, module, device = self._build_module()
        train_features = torch.from_numpy(standardized_train)
        train_targets = torch.from_numpy(np.ascontiguousarray(dense_train_y, dtype=np.float32))
        val_features = torch.from_numpy(standardized_val).to(device)
        val_targets = torch.from_numpy(np.ascontiguousarray(dense_val_y, dtype=np.float32)).to(
            device
        )
        loss_function = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            module.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)

        history: list[dict] = []
        best_macro_ap = -math.inf
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0
        epochs_run = 0
        for epoch in range(1, max_epochs + 1):
            epoch_started = time.perf_counter()
            module.train()
            batch_loss_sum = 0.0
            order = torch.randperm(train_features.shape[0], generator=generator)
            for start in range(0, train_features.shape[0], batch_size):
                indices = order[start : start + batch_size]
                features = train_features[indices].to(device)
                targets = train_targets[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = module(features)
                loss = loss_function(logits, targets)
                if not bool(torch.isfinite(loss).item()):
                    raise ModelError("MLP training produced a non-finite loss")
                loss.backward()
                optimizer.step()
                batch_loss_sum += float(loss.detach().cpu().item()) * int(indices.numel())
            train_loss = batch_loss_sum / train_features.shape[0]

            module.eval()
            with torch.no_grad():
                val_logits = module(val_features)
                val_loss_tensor = loss_function(val_logits, val_targets)
                val_probabilities = torch.sigmoid(val_logits).cpu().numpy().astype(np.float32)
            val_loss = float(val_loss_tensor.detach().cpu().item())
            val_macro_ap = macro_average_precision(val_y, val_probabilities, min_positives=1)
            val_micro_ap = micro_average_precision(val_y, val_probabilities)
            if not all(
                math.isfinite(value) for value in (train_loss, val_loss, val_macro_ap, val_micro_ap)
            ):
                raise ModelError("MLP training produced non-finite validation metrics")
            history.append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "val_macro_ap": float(val_macro_ap),
                    "val_micro_ap": float(val_micro_ap),
                    "epoch_seconds": float(time.perf_counter() - epoch_started),
                }
            )
            epochs_run = epoch
            if val_macro_ap > best_macro_ap + 1e-6:
                best_macro_ap = val_macro_ap
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone() for key, value in module.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

        if best_state is None:
            raise ModelError("MLP training did not produce a restorable model state")
        module.load_state_dict(best_state)
        module.eval()
        stopped_early = epochs_run < max_epochs
        return {
            "history": history,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "stopped_early": bool(stopped_early),
            "converged": bool(stopped_early),
            "train_seconds": float(time.perf_counter() - started),
        }

    def decision_function(self, X) -> np.ndarray:
        """Return standardized-feature logits in evaluation mode."""
        torch = _require_torch()
        module = self._ready_module()
        device = _torch_device(torch, self.device)
        module.to(device)
        features = _features(X, n_features=self.input_dim)
        standardized = np.ascontiguousarray((features - self.mean_) / self.std_, dtype=np.float32)
        module.eval()
        with torch.no_grad():
            logits = module(torch.from_numpy(standardized).to(device))
            result = logits.cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():
            raise ModelError("MLP produced non-finite logits")
        return result

    def predict_proba(self, X) -> np.ndarray:
        """Return independent float32 sigmoid probabilities in evaluation mode."""
        return np.asarray(expit(self.decision_function(X)), dtype=np.float32)

    def save_weights(self, path: Path) -> None:
        """Atomically save module tensors and train-only standardization arrays."""
        _require_torch()
        module = self._ready_module()
        arrays = {
            key: value.detach().cpu().numpy().astype(np.float32)
            for key, value in module.state_dict().items()
        }
        arrays["__mean__"] = self.mean_
        arrays["__std__"] = self.std_
        write_npz_atomic(path, **arrays)

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, np.ndarray],
        *,
        input_dim: int,
        hidden: int,
        n_terms: int,
        dropout: float,
        device: str = "cpu",
        seed: int = 42,
        standardize: bool = True,
    ) -> SingleHeadMLP:
        """Rebuild an MLP and restore its tensors and standardization for evaluation."""
        model = cls(
            input_dim=input_dim,
            hidden=hidden,
            n_terms=n_terms,
            dropout=dropout,
            device=device,
            seed=seed,
            standardize=standardize,
        )
        torch, module, _device = model._build_module()
        expected = module.state_dict()
        required = set(expected) | {"__mean__", "__std__"}
        missing = required - set(arrays)
        if missing:
            raise ModelError(f"missing MLP weight array(s): {sorted(missing)}")
        state = {}
        for key, reference in expected.items():
            try:
                value = np.asarray(arrays[key], dtype=np.float32)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ModelError(f"MLP tensor {key!r} must be numeric") from exc
            if value.shape != tuple(reference.shape):
                raise ModelError(
                    f"MLP tensor {key!r} must have shape {tuple(reference.shape)}; "
                    f"got {value.shape}"
                )
            if not np.isfinite(value).all():
                raise ModelError(f"MLP tensor {key!r} must contain only finite values")
            state[key] = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
        try:
            mean = np.asarray(arrays["__mean__"], dtype=np.float32)
            std = np.asarray(arrays["__std__"], dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelError("MLP standardization arrays must be numeric") from exc
        if mean.shape != (model.input_dim,) or std.shape != (model.input_dim,):
            raise ModelError(f"MLP mean/std arrays must have shape {(model.input_dim,)}")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0.0):
            raise ModelError("MLP mean/std arrays must be finite and std must be positive")
        try:
            module.load_state_dict(state, strict=True)
        except (RuntimeError, ValueError) as exc:
            raise ModelError(f"could not restore MLP weights: {exc}") from exc
        module.eval()
        model.mean_ = np.ascontiguousarray(mean, dtype=np.float32)
        model.std_ = np.ascontiguousarray(std, dtype=np.float32)
        return model
