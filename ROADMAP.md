# ROADMAP.md — Milestones, Locked Decisions, Measured Facts

> Durable phase-level view. Last updated: 2026-12-18.
> Branch: `main` (orphan, fresh history). `archive` is the previous attempt and
> is reference only.
> `PLAN.md` is an optional local (untracked) commit-level checklist; `AGENTS.md`
> holds operating rules.

---

## Status at a glance

| Phase | Scope | Status |
|---|---|---|
| 0 | Foundation: docs, environment, raw data | **Complete (2026-11-24)** |
| 1 | Data adapters: human Swiss-Prot, CAFA6, evidence policy | **Complete (2026-11-25)** |
| 2 | Splits and vocabulary: clusters, vocab | **Complete (2026-11-28)** |
| 3A | ESM-2 embeddings: protocol, cache, Colab T4 | **Complete for modeling** |
| 3B | Fresh-inference reproducibility hardening | Deferred |
| 4 | Track A baseline: MF/BP/CC, OvR LR + MLP, micro/macro F1 | In progress: 4A implementation and smoke tests; full runs pending |
| 5 | Track B: CAFA6, official PK evaluator, MF/BP/CC NK/LK/PK | In progress: embedding inputs prepared; extraction pending |
| 6 | Extensions: Track B BP/CC, three-head MLP, kNN/homology, ProtT5, fine-tuning | Not started |

---

## Phase 0 — Foundation (complete, 2026-11-24)

- [x] Orphan `main` branch with fresh history.
- [x] `AGENTS.md`, `ROADMAP.md`, `README.md` (plus a local, untracked
      `PLAN.md`).
- [x] `pyproject.toml`, `flake.nix`, `.envrc`, `.gitignore`.
- [x] Place raw data in `data/raw/` (~302 MiB, gitignored and untracked):
      REST-derived UniProt files (7.4 MiB) + full CAFA6 bundle (295 MiB).
- [x] `direnv allow`/`nix develop` + `uv sync` succeeds; `numpy`, `sklearn`,
      `cafaeval` import.
- [x] Dev tooling: pytest 9.2.0, ruff 0.17.6.
- [x] Environment: Python 3.12.16, uv 0.11.21, numpy 2.5.5, scipy 1.18.1,
      scikit-learn 1.9.1, pandas 3.1.1, cafaeval 1.3.0; `uv.lock` tracked.
- [x] Raw counts verified: 20,429 proteins, 243,091 annotations; CAFA6 82,404
      train proteins / 537,027 annotations / 8,023 GT.

Acceptance met: `uv sync` works from a clean checkout, raw files match the
documented counts, and no code from the old branch is present. Phase 1 followed
with `build: make pfpred an installable package`.

---

## Phase 1 — Data adapters (complete, 2026-11-25)

- [x] `pfpred` packaged with hatchling; `pfpred` console script.
- [x] `records.py`: `Protein`, `Annotation`, `DataFormatError`, aspect validation.
- [x] `paths.py`: `Layout` with `PFP_ROOT` override, data paths, `sha256_file`.
- [x] `io.py`: gzip-aware text open, TSV rows, header validation.
- [x] `uniprot.py`: streaming human FASTA, annotation TSV, per-aspect label loading.
- [x] `labels.py`: `curated` evidence policy, grouping, summary statistics.
- [x] `cafa6.py`: CAFA6 train terms, headerless taxonomy, ground truth, sequences.
- [x] `cli.py`: `pfpred verify` checks the 25 raw-data counts and exits 1 on drift.
- [x] Tests: 113 tests on tiny fixtures; no network, no full-data reads.

Acceptance met: `pfpred verify` reports 20,429 proteins and 243,091 annotations;
the `curated` policy keeps 216,272 annotations over 18,630 proteins and 16,442
terms; CAFA6 train 82,404 proteins / 537,027 annotations; ground truth 8,023
(NK 749 / LK 485 / PK 6,951; 162 in both LK and PK). No full flat file is read.

---

## Phase 2 — Splits and vocabulary (complete, 2026-11-28)

### Task A — MMseqs2 clustering and protein splits

- [x] `pfpred cluster` command and `src/pfpred/splits.py` implementation.
- [x] MMseqs2 `easy-cluster`: 30% minimum identity, 80% bidirectional coverage;
      clustering semantics are explicit and recorded.
- [x] Validate that every FASTA accession appears exactly once in cluster output.
- [x] Deterministic, insertion-order-independent largest-cluster-first assignment;
      keep each cluster indivisible.
- [x] Record FASTA SHA-256, MMseqs2 version/parameters, seed, protein counts,
      cluster counts, and per-protein assignments in JSON.
- [x] Synthetic tests for TSV parsing, malformed/duplicate/missing members,
      deterministic assignment, and cluster integrity.
- [x] Re-run clustering with explicit MMseqs2 semantics and iterative
      validation/test-versus-train homology repair: 3 rounds; 509 holdout query
      proteins hit train across those rounds; 155 clusters / 689 proteins moved
      to train.
- [x] Confirm `leak_check.hits == 0` at the recorded settings (min seq id 0.30,
      coverage 0.80, `--cov-mode 0`, sensitivity 5.0, max-seqs 1000) and record
      the measured counts: train 17,032 proteins / 11,093 clusters, validation
      1,718 / 1,284, test 1,679 / 1,292 (83.37% / 8.41% / 8.22%).
- [x] Verify JSON integrity, no cross-split clusters, and no empty splits
      (schema 3, `human_split.json`).
- [x] Runtime validation on Linux x86_64 in the Nix dev shell (MMseqs2 18-8cc5c,
      86 s): `pfpred verify`, `pytest` (113 tests then; 170 at Phase 2 close),
      `ruff check .`.

**Reproducibility.** The artifact is the local contract for this run: it embeds
per-protein cluster assignments, counts, probe results, the platform (`linux`,
x86_64, Python 3.12.16), the MMseqs2 executable and version, and parameters.
Schema 3 requires the provenance fields (platform, Python version, non-empty
`mmseqs.version` and `mmseqs.workflow` = "easy-cluster", executable, 64-character
lowercase-hex input digest), the run identity fields (`track` = "A", non-empty
`dataset` and `input_fasta` strings), the pinned clustering/probe parameters,
and a complete `leak_check` block (`hits` = 0, repair rounds, cross-check and
strict-probe summaries) with matching assignment counts; artifacts missing them
are rejected. It is gitignored, so it cannot be
retrieved from the repository and must be regenerated with `pfpred cluster` on
the recorded build. A rerun on the same machine and build is bit-identical;
other builds differ (a different MMseqs2 build produced 13,677 clusters and
slightly different counts). Quote split numbers with the artifact hash and
platform. This build: executable
`/nix/store/r191gmcpvlj7r4488bambm7f39wfm7ax-mmseqs2-18-8cc5c/bin/mmseqs`,
schema 3, 1,504,137 bytes, SHA-256
`d5ef27980bc100f82e1257de1da9781275c9c32ab047432cdf985fa52a81b6c3`.

### Task B — Train-only vocabulary

- [x] `pfpred vocab` command and train-only vocabulary generation.
- [x] Separate MF/BP/CC vocabularies from curated UniProt annotations; no ancestor propagation.
- [x] Minimum of five distinct training proteins per term; reject empty aspect vocabularies.
- [x] Verify split FASTA digest and preserve split/MMseqs provenance in vocabulary JSON.
- [x] Regression tests prove holdout labels cannot enter vocabulary selection.
- [x] Artifact, CLI error, aspect validation, and output-path collision tests.
- [x] Re-run `pytest` (170 tests) and `ruff check .` (clean) on Linux x86_64.
- [x] Post-review hardening: shared read-only guard (exit 2), malformed-assignment
      errors, duplicate-destination rejection, and coverage schema 4 carrying the
      FASTA identity (`pytest`, 177 tests).

**Measured vocabulary (min_count = 5).** 5,543 terms retained: MF 1,214;
BP 3,519; CC 810. Annotation-pair coverage — MF: train 86.51%, validation
79.53%, test 82.64%; BP: 85.71%, 81.34%, 81.56%; CC: 96.72%, 95.17%,
95.41%. Generated from split SHA-256
`d5ef27980bc100f82e1257de1da9781275c9c32ab047432cdf985fa52a81b6c3`
on Linux x86_64 with MMseqs2 18-8cc5c. The vocabulary artifact is schema 2 and
the coverage artifact schema 4 (it records the FASTA name and digest, so it can
be tied to a FASTA on its own); outputs are gitignored under `data/derived`.

Acceptance met: split JSON + vocabulary JSON + coverage report; no validation
or test protein contributes to vocabulary selection; every retained term meets
the five-training-protein threshold. Phase 2 is complete.

---

## Phase 3 — ESM-2 embeddings

### Phase 3A — Embedding availability (complete for modeling)

- [x] CPU implementation and synthetic CLI-to-cache recovery tests, including
      checksums, accession order, interruption, resume, reuse and shard repair.
- [x] Read-only residue preflight and notebook FASTA checksum gate; human input
      preflight: 20,429 records, no unsupported residues.
- [x] Complete human cache reported from Colab T4 and validated read-only
      (the manifest does not record GPU model or driver):
      20,429 × 1,280 FP16; matrix 52,298,368 bytes; SHA-256
      `0322420ad27dc7622efc69de7636af77f5a0a801e163966c2b0bb32d32b649ce`.
- [x] `Embedder` protocol + ESM-2 650M implementation; mean-pool, truncate 1024.
- [x] Cache key: model id + revision + FASTA SHA-256 + pooling + max length.
- [x] Colab T4 notebook: mount Drive, upload bundle, fp16, sharded/resumable.
- [x] Tests: cache round-trip with a tiny fake embedder; the key changes when
      the configuration changes.

Acceptance (3A): a validated, checksummed cache exists for all 20,429 human
proteins and downstream modeling may start. This does **not** claim bitwise
reproducibility of fresh inference.

The delivered cache is `data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443`;
see `docs/embedding_workflow.md` for its source digest and validation command.

### Phase 3B — Fresh-inference reproducibility (deferred)

- [ ] Independently verify deterministic fresh inference on Colab T4; reuse and
      cache validation do not establish bitwise reproducibility.
- [ ] Record GPU model, driver, CUDA runtime, repository commit and dirty state
      for the fresh run.
- [ ] Define acceptance as bitwise equality on the pinned runtime or a recorded
      numerical tolerance.

Deferral is deliberate: 3B does not block Phase 4, but no final result may be
presented as fully reproducible until it is closed.

Track B extraction (82,404 training + 8,023 ground-truth sequences) runs in
parallel with Phase 4; see `docs/embedding_workflow.md`.

---

## Phase 4 — Track A baseline (MF, BP, CC)

Models: **binary-relevance logistic regression** and **one independent
single-head MLP per aspect**. kNN, homology transfer, ProtT5, hand-crafted
features, and fine-tuning are out of scope here.

- Training and evaluation logic lives in `models.py` and `evaluate.py`, invoked
  through `pfpred train` and `pfpred evaluate` with a versioned per-track YAML
  config; the resolved config for each `(track, aspect, model)` run is written
  into its run directory. Notebooks are drivers and analysis surfaces, not
  training implementations.
- One invocation and one run directory per `(track, aspect, model)`:
  LR-MF, LR-BP, LR-CC, MLP-MF, MLP-BP, MLP-CC.

Aspects: all three, as independent per-aspect runs. Proceed in two sub-phases,
mirroring Phase 5:

- **4A — MF end to end:** LR-MF and MLP-MF, including data joins, sparse
  targets, threshold tuning, metrics, run artifacts, and the leakage test. This
  proves the shared code path.
- **4B — BP and CC through the same frozen pipeline:** configuration and compute
  only; no new design decisions.

MF is a checkpoint, not the scope boundary: Phase 4 is complete only when both
4A and 4B are.

**4A implementation status (2026-12-12).** The versioned Track A config,
cache/split/vocabulary/label joins, sparse targets, LR and MLP implementations,
threshold tuning, metrics, `pfpred train`/`evaluate`, run artifacts, and leakage
tests are implemented. Synthetic end-to-end tests and a real-data two-term LR
smoke pass; MLP runtime tests remain skipped locally because torch is not
installed. No full LR-MF or MLP-MF run has been performed, so 4A acceptance is
still open.

### Common protocol

- Fit on train, tune one global threshold per run/aspect on validation micro-F1,
  apply it unchanged to test.
- No per-term thresholds and no calibration of scores in v1.
- Feature preprocessing, FP32 computation, solver, tolerance, and seeds are
  fixed and recorded; convergence is required for every fitted term.
- Test labels never enter fitting, vocabulary, threshold, or hyperparameter
  selection.

### LR specification

- Independent binary classifiers per retained term, shared hyperparameters
  across terms within an aspect.
- Required search: `C ∈ {0.1, 1, 10}` × `class_weight ∈ {None, "balanced"}`.
  Every candidate's validation result is recorded. `C=1`, unweighted is the
  first candidate to sanity-check the pipeline, not a substitute for the search.
- BP dominates cost: 3,519 terms versus 1,214 MF and 810 CC.

### MLP specification

- One independent single-head MLP per aspect; `BCEWithLogitsLoss`, masked to the
  aspect's protein set.
- The shared-trunk three-head MF/BP/CC model is a Phase 6 multi-task ablation,
  not part of the Phase 4 baseline.

### Evaluation contract

- Primary population: proteins with at least one retained label in the aspect;
  report proteins dropped when vocabulary filtering leaves zero positives.
- Frozen training vocabulary and term order everywhere.
- Micro metrics from pooled protein-term confusion counts.
- Macro-F1 is the unweighted mean of per-GO-term F1 with `zero_division=0`;
  also report supported-term macro-F1, zero-positive term counts, protein and
  positive-pair denominators, and coverage.
- Report performance for truncated (≥1,024 aa prefix) versus untruncated
  proteins as a diagnostic.

### Artifacts and acceptance

Each run directory records the resolved config, complete validation candidate
results, frozen threshold, validation and test metrics, coverage, seeds, Git
commit and dirty state, config and `uv.lock` hashes, and the identities of the
split, vocabulary, annotations, FASTA, embedding cache, and matrix.

**4A acceptance:** LR-MF and MLP-MF complete end to end; metrics JSON records
micro/macro P/R/F1, threshold, coverage, vocabulary size, and convergence; a
synthetic test proves test labels cannot affect fitting, vocabulary, threshold,
or hyperparameters.

**4B acceptance:** LR-BP, LR-CC, MLP-BP, and MLP-CC produce the same artifacts
under the same frozen protocol. Phase 4 is complete at six runs; Track A is
labelled internal and non-CAFA.

Tests: metrics on toy predictions; aspect-specific protein selection;
zero-positive handling; threshold ties and endpoints; accession joins with
reordered, duplicate, and missing IDs; deterministic rerun.

---

## Phase 5 — Track B (CAFA6, MF, BP, CC)

Track B training labels are the **provided CAFA6 training labels (18 June
2025)** from `train/train_terms.tsv`. The official `t0` public-knowledge cutoff
(2026-02-02) is a different snapshot; see `docs/data_sources.md` for the label
vintage table.

Phase 5 covers all three aspects. MF runs first as the end-to-end checkpoint
that validates the evaluator contract and writer; it is not the scope boundary.
Proceed in two sub-phases:

- **5A — MF end to end:** evaluator pin, TOI and `-known` handling, writer,
  clipping, `f_micro_w` extraction.
- **5B — BP and CC through the same frozen pipeline:** configuration and compute
  only, no new design decisions.

**Track B embedding input status (2026-12-18).**
`pfpred prepare-track-b-embeddings` writes source-ordered `train.fasta` (82,404
records), `gt.fasta` (8,023-record NK/LK/PK union), and `provenance.json` under
`data/derived/track_b/`; all 7,219 overlapping IDs have identical full
sequences. The shared Colab notebook runs from the uploaded Drive repository at
`REPO_ROOT = /content/drive/MyDrive/PFP/protein-function-prediction`, selects
`track_a_human`, `track_b_train`, or `track_b_gt`, loads Track B digest/count
gates from provenance, keeps its venv locally at `/content/venv`, and uses
separate cache roots under `REPO_ROOT.parent / "embedding_caches"`. Full
extraction has not been performed; see `docs/embedding_workflow.md`.

### Evaluator contract

The official CAFA6 evaluator is `claradepaolis/CAFA-evaluator-PK`, linked from
the CAFA6 evaluation page. The PyPI `cafaeval 1.3.0` build does not implement
`-known` or `-toi` and cannot run the documented protocol.

- Pin the repository at commit `e386b085e204ccfbd75a4f52c1a8b25987d8b465`.
  Its package metadata still reports `1.2.1`, so the commit identifies it, not
  the version.
- [ ] Replace the PyPI `cafaeval` dependency in `pyproject.toml` with the pinned
      VCS source and regenerate `uv.lock`; this is the recorded reason for the
      dependency change.
- Record the repository URL and commit in every evaluation manifest.
- Toy `-known` and `-toi` tests must pass before any Track B score is accepted.
- Scoring is the evaluator's only role; its use constraints are in
  `AGENTS.md` §3.3.

### Training and selection

- [ ] Build Track B per-aspect vocabularies from raw `train_terms.tsv` only,
      using the provided labels and per-aspect protein sets; record each aspect's
      support policy.
- [ ] Create a sequence-grouped internal development split wholly inside the
      82,404 provided training proteins. Fit inner vocabularies on the
      inner-training portion only.
- [ ] Select model, hyperparameters, and any score handling on that internal
      split. Ground truth must never drive selection.
- [ ] After freezing the configuration, refit on all eligible provided training
      proteins and emit continuous scores.
- [ ] BP dominates cost: 8,639 terms with at least five proteins, versus 2,847
      MF and 1,553 CC. Schedule BP last and reuse the frozen configuration.

### Prediction and reporting

- [ ] Prediction writer: canonical GO IDs, finite scores in `[0, 1]`,
      duplicates resolved by maximum score, deterministic descending-score
      ordering with a stable GO-ID tie-break, top-500 model-output terms per
      protein/aspect before evaluator propagation, clipping counts recorded.
- [ ] No baseline propagation outside the evaluator; `-prop fill` stays the
      evaluator's job.
- [ ] Run the documented command: `-ia IA.tsv -no_orphans -norm cafa -prop fill
      -toi ... -max_terms 500 -th_step 0.001`, with `-known` only for PK. Each
      regime invocation reports all three namespaces, so evaluation cost is per
      regime, not per aspect.
- [ ] Read `f_micro_w` from `evaluation_best_f_micro_w.tsv` and report per-aspect
      NK/LK/PK separately. Publish the nine-component aggregate (their arithmetic
      mean) only when all nine aspect × regime values exist.

### Acceptance

Reproducible official-protocol runs for MF, BP, and CC across NK/LK/PK with the
frozen `go-basic.obo` + `IA.tsv`; outputs under `artifacts/runs/`; protocol
flags, evaluator commit, coverage by aspect and regime, and clipping counts
recorded.

Tests: writer format and ordering; duplicate scores; score bounds; 500-term
clipping; toy evaluator run covering `-toi` and `-known`; PK-only `-known`.

---

## Phase 6 — Extensions (after Phases 4–5)

- Shared-trunk, three-head MF/BP/CC MLP as a multi-task ablation: aspect loss
  masking, per-aspect loss normalization, explicit aspect weights.
- Sequence-similarity kNN with MMseqs2 (homology baseline) and cosine kNN on
  embeddings.
- ProtT5 and hand-crafted feature arms behind the same `Embedder` protocol.
- IA-weighted F-max for Track A (requires a graph/IA decision).
- Ancestor-propagated training-label ablation: separately named run and
  artifacts; pinned graph and propagation policy; propagation, frequency
  counting, and vocabulary fitting on training proteins only.
- Alternative long-sequence pooling (new cache key) if the truncation diagnostic
  justifies it.
- ESM-2 LoRA fine-tuning on Colab.
- PPI / external-knowledge track (explicitly out of scope until then).

---

## Locked decisions

| Decision | Choice |
|---|---|
| Branch | Orphan `main`, fresh history; `archive` holds the previous attempt |
| Environment | Nix flake + direnv; uv for Python dependencies |
| Data layout | `data/raw` read-only, `data/derived`, `artifacts/runs` |
| Track A universe | Human Swiss-Prot 2026_04, taxid 9606 |
| Track A labels | UniProt `DR GO`, evidence policy `curated` (no IEA/ND/NR) |
| Track A split | MMseqs2 `easy-cluster`, 30% identity, 80% coverage (`-c 0.80 --cov-mode 0`) |
| Track A split ratios | 80/10/10 target before repair; realized 83.37/8.41/8.22 in artifact |
| Track A leakage | Holdout-vs-train repair to 0 hits at s=5.0; probes recorded |
| Track A metric | Micro/macro P/R/F1; no IA/OBO in v1 |
| Track B universe | Full CAFA6: 82,404 train, 8,023 GT, 1,381 species |
| Track B labels | Provided CAFA6 training labels (18 June 2025) from `train_terms.tsv` only |
| Track B development | Sequence-grouped internal split inside the provided training set; GT never selects models |
| Track B metric | Official PK evaluator (`f_micro_w`); MF/BP/CC × NK/LK/PK; `-known` only for PK |
| Track B evaluator | `claradepaolis/CAFA-evaluator-PK`, commit pinned in Phase 5; final scoring only |
| CAFA6 aggregate | Mean of the nine aspect × regime `f_micro_w` values, published once all nine exist |
| GO graph/IA | CAFA6 frozen `go-basic.obo` + `IA.tsv` (Track B, evaluation only) |
| Propagation | Both baselines train on raw supplied labels; Track B GT/prediction closure is evaluation-only via `-prop fill` |
| Track A vocabulary | Per-aspect; curated; >=5 distinct training proteins/term; no propagation |
| Aspects | Per-aspect runs; MF, BP, CC in both tracks; Track B checkpoints on MF first |
| Features | ESM-2 650M frozen, mean-pool, truncate 1024 |
| Models | OvR logistic regression + independent single-head MLP per aspect; kNN/homology later |
| Embedding compute | Colab T4, fp16, sharded |
| Notebooks | Embedding, training-driver, and analysis notebooks may invoke packaged code; no notebook-only model logic or results |
| Downloads | None; raw data copied manually |

---

## Measured facts

| Quantity | Value | How measured |
|---|---|---|
| Human Swiss-Prot 2026_04 | 20,429 proteins; 11,417,710 residues; mean 559 aa; max 34,350 | FASTA |
| CAFA6 train | 82,404 proteins; 537,027 annotations; 1,381 species | `train_terms.tsv` |
| CAFA6 train by aspect | MF 128,452 ann / 6,616 terms; BP 250,805 / 16,858; CC 157,770 / 2,651 | `train_terms.tsv` |
| CAFA6 terms with >=5 proteins | MF 2,847; BP 8,639; CC 1,553 | `train_terms.tsv` |
| CAFA6 proteins by aspect | MF 58,001; BP 59,958; CC 60,292 | `train_terms.tsv` |
| CAFA6 ground truth | 8,023 proteins: NK 749, LK 485, PK 6,951; 162 shared | GT TSVs |
| GT proteins in the provided CAFA6 training set (18 June 2025) | 7,219 of 8,023 | ID intersection |
| GT proteins in Swiss-Prot 2026_04 | all 8,023; 2,232 are human | ID intersection |
| Human annotations (all evidence) | 243,091 over 17,317 terms; 19,375 proteins | REST txt stream |
| Human annotations (`curated`) | 216,272 over 18,630 proteins; 16,442 terms | evidence filter |
| Human aspects (`curated`) | F 46,519 / P 96,961 / C 72,792 | evidence filter |
| Human terms absent from frozen graph | 72 terms; 141 annotations (0.06%) | OBO vs annotations |
| Proteins truncated at 1,024 aa | 2,289 of 20,429 (11.2%): train 1,831, val 248, test 210 | FASTA + split |
| MF term support | median 10 training positives; 600/1,214 terms below 10 | vocabulary + labels |
| MF zero-positive holdout terms | 545/1,214 validation, 578/1,214 test | vocabulary vs split labels |
| Raw data on disk (gitignored) | 7.4 MiB UniProt + 295 MiB CAFA6 | `du -sh` |
| Verification | `uv run pfpred verify` checks 25 counts in ~5 s | exit 0 |
| Track A train split | 17,032 proteins; 11,093 clusters; max 401, mean 1.54 | `pfpred cluster` |
| Track A validation split | 1,718 proteins; 1,284 clusters; max 19, mean 1.34 | `pfpred cluster` |
| Track A test split | 1,679 proteins; 1,292 clusters; max 24, mean 1.30 | `pfpred cluster` |
| Track A split totals | 20,429 proteins; 13,669 clusters; 83.37/8.41/8.22% | split artifact |
| Track A leakage gate | 0 hits after 3 repair rounds | 30%/80%, s=5.0 |
| Track A repair hits | 509 holdout query proteins hit train across 3 rounds | leak check |
| Track A repair volume | 155 clusters / 689 proteins moved to train | split artifact |
| Cross-check | val→test ≥8 proteins, max id 0.604; test→val ≥6, max id 0.75 | s=5.0; ≤1000 hits |
| Strict probe | val→train ≥5, max id 0.438; test→train ≥9, max 0.591 | s=7.5, capped at 1000 |
| Split artifact | schema 3; 1,504,137 B; linux x86_64 | `d5ef2798…a81b6c3` |

---

## Why the frozen IA/graph

- IA-weighted evaluation needs `-ia`; without it only unweighted F is produced.
- IA is tied to a specific OBO release. The only official pair available is
  CAFA6's 2025-06 `go-basic.obo` + `IA.tsv`.
- No official IA exists for "GO as of UniProt 2026_04".
- Track A v1 does not use IA or the graph.
- If Track A later gains IA F-max, using the frozen pair costs 72 of 17,317
  human terms and 141 of 243,091 annotations (0.06%); otherwise compute IA from
  the training labels (`IA(t) = -log2 P(t | parents)`, roughly 150 lines with
  `obonet`).

---

## Known limitations

Recorded in `AGENTS.md` §8, which owns the operational caveats (split repair,
holdout residuals, platform dependence, truncation, open-world labels,
reproducibility). Read them there before quoting any result.
