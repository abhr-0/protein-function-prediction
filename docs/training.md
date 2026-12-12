# Track A training and evaluation (Phase 4)

Phase 4A implements the shared Track A pipeline and uses MF as its end-to-end
checkpoint. The same commands will run BP and CC in Phase 4B without changing
the protocol. All numbers are Track A internal metrics, not CAFA results.

## Commands

Each run handles exactly one `(track, aspect, model)` combination:

```bash
uv run pfpred train --config configs/track_a.yaml --aspect MF --model lr
uv run pfpred evaluate --run artifacts/runs/<run_id>
```

Use `--model mlp` for the independent single-head MLP. MLP training and
evaluation require the optional dependencies (`uv sync --extra embed`). Use
`--run-id` for an explicit directory name; otherwise the run ID is
`A-<aspect>-<model>-<UTC timestamp>`. An existing training directory is never
overwritten.

`train` reads only train and validation labels. It fits on train, selects model
hyperparameters on validation, tunes one global threshold on validation
micro-F1, and freezes the model and threshold. `evaluate` reads only test
labels, applies the frozen threshold unchanged, and writes the final metrics.
Test labels therefore cannot affect fitting, vocabulary selection,
hyperparameters, or the threshold. Evaluation also refuses input/cache
provenance drift and never writes under `data/raw`.

## Configuration

`configs/track_a.yaml` is schema version 1. It records:

- the FASTA, curated annotations, split, frozen vocabulary, embedding cache,
  and run-output paths;
- the ESM-2 cache identity (name, dimension, dtype, and 1,024-residue limit);
- the deterministic seed;
- the LR grid (`C` × `class_weight`), `lbfgs` solver, tolerance, iteration cap,
  and parallelism;
- the MLP width, dropout, batch size, AdamW settings, epoch cap, patience,
  device, and train-only standardization;
- the inclusive threshold grid (0.0 to 1.0 by 0.001 in the production config).

The dataset loader verifies the cache, split, vocabulary, annotations, and FASTA
hashes and their cross-artifact provenance before fitting. The vocabulary term
order is training-support descending, then GO ID. Targets are sparse
protein-term matrices.

LR candidates are ranked by validation macro average precision; candidates with
any non-converged term are recorded but cannot be selected. MLP early stopping
uses the same validation macro-AP metric. The decision threshold is selected by
validation micro-F1, with ties broken by precision, recall, then the lower
threshold. There are no per-term thresholds or score calibration.

## Artifacts

A completed run under `artifacts/runs/<run_id>/` contains:

| File | Content |
|---|---|
| `config.json` | Resolved config, run ID, source config hash |
| `provenance.json` | Git commit/branch/dirty state, `uv.lock` hash, versions, input and cache identities |
| `dataset.json` | Vocabulary identity, per-split counts, coverage, dropped proteins |
| `training.json` | Every LR candidate or the MLP history, selection, seeds, convergence |
| `model.npz`, `model.json` | Frozen weights, term order, architecture, preprocessing, hyperparameters |
| `threshold.json`, `threshold_sweep.json` | Frozen threshold and complete validation sweep |
| `validation_metrics.json` | Validation metrics at the frozen threshold |
| `scores_validation.npz` | Validation scores, accessions, and terms |
| `test_metrics.json` | Test metrics at the unchanged threshold |
| `scores_test.npz` | Test scores, accessions, and terms |
| `metrics.json` | Combined validation/test artifact with `complete: true` |

Metrics include pooled micro P/R/F1, macro P/R/F1 over all retained terms with
zero-division set to zero, supported-term macro-F1, zero-positive term counts,
positive-pair and protein denominators, coverage, and truncated versus
untruncated diagnostics. Phase 3B is still open, so artifacts explicitly do not
claim full fresh-inference reproducibility.

## Tests and smoke checks

The test suite uses tiny synthetic fixtures, including a complete miniature
Track A root with a real checksummed cache, valid split/vocabulary artifacts,
and curated annotations. It covers metrics, threshold ties/endpoints, accession
joins, sparse targets, deterministic reruns, and a test-label mutation proving
that model, hyperparameters, and threshold are unchanged.

```bash
uv run pytest
uv run ruff check .
```

MLP runtime tests skip automatically when torch is not installed. Full LR-MF
and MLP-MF production runs are deliberately separate from these smoke tests.
