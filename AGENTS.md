# AGENTS.md — Operating Manual for the Rebuild

> **Project:** sequence-only protein function prediction.
> **Branch:** `main` (orphan branch; `archive` is the previous attempt and is
> reference only).
> **Companions:** `ROADMAP.md` is the single owner of phase status, milestones,
> locked decisions, and measured facts. `PLAN.md` is an optional local working
> plan, untracked and possibly stale.

---

## 1. Objective and scope

Given an amino-acid sequence, predict Gene Ontology (GO) terms for Molecular
Function (`F`), Biological Process (`P`), and Cellular Component (`C`). Both
tracks cover all three aspects; Track B checkpoints on MF first.

The rebuild runs two experiments on one codebase:

| | Track A — internal benchmark | Track B — CAFA6 benchmark |
|---|---|---|
| Universe | human Swiss-Prot, taxid 9606, 20,429 | full CAFA6: 82,404 train, 1,381 species |
| Labels | UniProt `DR GO` 2026_04, policy `curated` | provided CAFA6 training labels, 18 June 2025 (`train/train_terms.tsv`) |
| Split | MMseqs2 30% id, 80% coverage, whole clusters | temporal: provided labels → May 2026 GT |
| Leakage check | holdout-vs-train repair to zero hits (s=5.0) | not performed (temporal) |
| Recorded residuals | val↔test and strict-sensitivity probes | not applicable |
| Evaluation | micro/macro P/R/F1, validation-tuned threshold | official PK evaluator, IA F-max, NK/LK/PK |
| CAFA-comparable | no | yes (with documented caveats) |
| Aspect model | per-aspect runs for MF, BP, CC | per-aspect runs for MF, BP, CC |

**Do not merge the tracks.** They answer different questions with different label
vintages and metrics. A Track A F1 is never a CAFA result, and a Track B number
is never a Track A holdout result.

---

## 2. Measured facts (do not re-derive without cause)

| Quantity | Value |
|---|---|
| Human Swiss-Prot 2026_04 | 20,429 proteins; 11,417,710 residues; mean 559 aa; max 34,350 |
| CAFA6 train | 82,404 proteins; 537,027 annotations; 1,381 species |
| CAFA6 terms with >=5 proteins | MF 2,847; BP 8,639; CC 1,553 |
| CAFA6 ground truth | 8,023 proteins: NK 749, LK 485, PK 6,951 (162 in both LK and PK) |
| GT proteins present in provided CAFA6 training set | 7,219 of 8,023 |
| GT proteins present in Swiss-Prot 2026_04 | all 8,023; 2,232 are human |
| Human annotations (all evidence) | 243,091 over 17,317 terms; 19,375 proteins |
| Human annotations under `curated` policy | 216,272 over 18,630 proteins; 16,442 terms |
| Human aspect counts (`curated`) | F 46,519 / P 96,961 / C 72,792 |
| Human terms absent from frozen 2025-06 graph | 72 terms; 141 annotations (0.06%) |
| Track A vocabulary (min_count 5) | 5,543 terms: MF 1,214; BP 3,519; CC 810 |
| Proteins truncated at 1,024 aa | 2,289 of 20,429 (11.2%) |
| Embedding compute | Colab T4, fp16, sharded |

---

## 3. Hard rules

### 3.1 Leakage

- Split proteins **before** vocabulary selection, feature fitting, or threshold
  selection.
- Build the term vocabulary on the **training split only**, then apply it to
  validation and test. Report test coverage and zero-positive drops.
- Track B labels must come from the **provided CAFA6 training labels (18 June
  2025)** in `train_terms.tsv`. **Never** train Track B on UniProt 2026_04
  labels: all 8,023 GT proteins are in the full Swiss-Prot 2026_04 flat file and
  2,232 are human, so the human files can carry later annotations (7,219 GT
  proteins already had provided training labels).
- "t0" means the official public-knowledge cutoff (2026-02-02), not the date of
  the provided training labels. Do not conflate them.
- Track A and Track B each have their own vocabulary; never share one across
  tracks. State each aspect's vocabulary support policy explicitly; do not apply
  an MF-tuned policy to BP/CC silently.
- Track B model, hyperparameter, and threshold selection uses a sequence-grouped
  internal development split inside the 82,404 provided training proteins. GT
  never drives selection, and inner vocabularies are fit on inner training only.
- Per-aspect protein sets: use proteins with at least one label in that aspect.
  Do not intersect MF/BP/CC protein sets.
- Test data never influences `fit`, vocabulary, thresholds, or hyperparameter
  choice.
- `Embedder.fit` (SVD, scalers) runs on training sequences only; frozen
  embedders implement it as a no-op.

### 3.2 Labels

- Evidence policy `curated`: exclude `IEA`, `ND`, `NR`; keep the rest. The name
  avoids colliding with Track B's CAFA6 benchmark.
- Train on raw annotations. Do not propagate to GO ancestors during training.
- Track A v1 reads no ontology: no OBO, no IA, no propagation. Its metric is F1.
- Track B GT and prediction closure happens only in the evaluator via
  `-prop fill`; never pre-propagate scores or labels.

### 3.3 Evaluation

- Track A: micro/macro precision, recall, F1; one global threshold per
  run/aspect tuned on validation, applied unchanged to test. No per-term
  thresholds in v1.
- Track A macro-F1 is the unweighted mean of per-GO-term F1 with
  `zero_division=0`; also report supported-term macro-F1 and zero-positive term
  counts. Report aspects separately; never average them into one Track A score.
- Track B: use the official CAFA6 evaluator
  `claradepaolis/CAFA-evaluator-PK` pinned at the commit recorded in `ROADMAP.md`
  Phase 5, with CAFA6's frozen `go-basic.obo` + `IA.tsv`. The PyPI
  `cafaeval 1.3.0` build lacks `-known` and `-toi` and must not be used for final
  scores.
- Official protocol: PK uses `-known`, plus
  `-no_orphans -norm cafa -prop fill -toi ... -max_terms 500 -th_step 0.001`.
- Report `f_micro_w` from `evaluation_best_f_micro_w.tsv`. Report per-aspect
  NK/LK/PK separately. The nine-component aggregate (mean of the nine
  aspect × regime values) is published only when all nine exist.
- Report label-space coverage for every run.
- Label every number with its track, aspect, split, and metric. Never present one
  track's number as the other's.

### 3.4 Features

- v1 features are frozen ESM-2 650M (`facebook/esm2_t33_650M_UR50D`),
  mean-pooled over residues, truncated at 1024 aa.
- Every representation implements the `Embedder` protocol: `name`, `dim`,
  `fit(sequences)`, `transform(sequences) -> ndarray`, `cache_key()`.
- The cache key includes model id, revision, FASTA SHA-256, pooling, and max
  length. Never reuse a cache with a different key.
- Store pooled vectors only (Track A FP16 matrix ~52 MB; Track B size depends on
  selected input). Per-residue
  storage is out of scope.
- No fine-tuning in v1.
- Truncation is a known limitation: 2,289 of 20,429 proteins (11.2%) lose
  residues beyond position 1,024. Report truncated versus untruncated
  performance as a diagnostic; do not silently change the limit.

### 3.5 Data

- `data/raw/` is read-only. Reusable derived data (splits, vocabulary,
  embeddings) goes to `data/derived/`; run outputs go to
  `artifacts/runs/<run_id>/`.
- There are **no download scripts**. UniProt data is derived once from the REST
  stream and documented in `docs/data_sources.md`; the CAFA6 bundle is copied
  from the competition/evaluation release.
- Track A inputs: `data/raw/uniprot/human_proteins_2026_04.fasta.gz` and
  `data/raw/uniprot/human_go_annotations_2026_04.tsv.gz`
  (`Entry`, `GO`, `Aspect`, `Evidence`).
- Track B inputs: the full CAFA6 train/test/eval bundle under `data/raw/cafa6/`.
- v1 does **not** need the full `uniprot_sprot.dat.gz`, the full Swiss-Prot
  FASTA, `data/go/go-basic.obo`, or a UniProt web TSV.

---

## 4. Environment and commands

Nix flake + direnv provide Python 3.12, uv, and MMseqs2; uv owns Python
dependencies.

```bash
direnv allow                 # or: nix develop
uv sync                      # core + dev dependencies
uv sync --extra embed        # torch + transformers (usually only on Colab)
uv run pytest
uv run ruff check .
uv run pfpred verify         # raw files vs documented counts
uv run pfpred cluster        # MMseqs2 clusters + Track A splits
uv run pfpred vocab          # train-only Track A GO vocabularies
uv run pfpred train          # Phase 4: fit one (track, aspect, model) run
uv run pfpred evaluate       # Phase 4: apply a frozen run to its evaluation split
```

The current CLI is `verify | cluster | vocab | preflight | embed |
validate-embeddings | train | evaluate`.

Do not add dependencies without a reason recorded in `ROADMAP.md` (and, locally,
`PLAN.md`).
Keep the core set small: numpy, scipy, scikit-learn, pandas, pyyaml. The
official CAFA6 evaluator is a pinned VCS dependency used only for final Track B
scoring; do not substitute the PyPI `cafaeval` build.

---

## 5. Planned layout

```
configs/             # one YAML per track, resolved per run
src/pfpred/
  records.py         # Protein, Annotation, formatting errors
  paths.py           # repository layout and data paths
  io.py              # gzip-aware text/TSV helpers; atomic JSON/NPZ writes
  uniprot.py         # human FASTA + annotation adapters
  cafa6.py           # CAFA6 train/GT adapters
  labels.py          # evidence policy, grouping, summary stats
  splits.py          # MMseqs2 clusters -> split
  vocabulary.py      # train-only Track A GO vocabularies and coverage
  config.py          # versioned YAML run configuration
  dataset.py         # cache/split/vocabulary/label joins and sparse targets
  training.py        # Phase 4 run orchestration and artifact generation
  features/
    base.py          # Embedder protocol + registry
    esm2.py          # ESM-2 extraction and cache
  models.py          # per-aspect OvR logistic regression + single-head MLP
  evaluate.py        # Track A F1; official CAFA6 evaluator wrapper
  cli.py             # verify | cluster | vocab | preflight | embed | validate-embeddings | train | evaluate
tests/               # tiny fixtures, no network
notebooks/           # embedding, training-driver, and analysis notebooks
docs/                # data_sources.md, embedding_workflow.md, training.md
data/                # gitignored: raw/ (inputs), derived/ (splits/vocab/embeddings)
artifacts/           # gitignored: runs/<run_id>/, analysis plots
```

---

## 6. Working agreement

- `ROADMAP.md` is authoritative for phase status and locked decisions.
  `PLAN.md`, if present locally, is the current commit-level checklist; it is
  untracked and may be stale. If they disagree, follow `ROADMAP.md` and say so.
- Use **Conventional Commits** for every commit: `type(scope): summary`, with
  `feat`, `fix`, `docs`, `chore`, `test`, `refactor`, `perf`, or `build`
  as the type. Examples: `feat: data adapters`, `fix: key annotations on primary
  accession`. Do not use free-form commit messages.
- Work in small commits that match the current plan (`PLAN.md` if present
  locally). Meet a phase's acceptance criteria before starting the next.
- Every module gets a test against tiny synthetic fixtures. No network, no
  700 MB files, no real ESM-2 in tests.
- Use the standard library for FASTA and `.dat.gz` parsing; stream the flat file;
  never load it whole.
- Keep matrices sparse where the representation is sparse; dense is fine for
  20k × 1280 embeddings. Targets stay sparse.
- **Notebooks:** embedding, training-driver, and analysis notebooks are allowed.
  All model logic, metrics, thresholds, and artifact generation live in tested
  package modules. Notebooks invoke packaged code and visualize run artifacts;
  no notebook-only results. Do not create one notebook per model.
- Write analysis plots and EDA output under `artifacts/`, never into
  `data/derived/` or a cache directory.
- Do not reintroduce the old `src/`, `scripts/download_data.py`, or the old
  CAFA-only pipeline.
- kNN, homology transfer, ProtT5, fine-tuning, and PPI are recorded in Phase 6;
  they need no new decision. A representation or track not in `ROADMAP.md`, and
  any PPI work, requires a `ROADMAP.md` update first.
- Results are not described as fully reproducible until Phase 3B
  (fresh-inference reproducibility) closes.

---

## 7. Phase status

Phase status is tracked in exactly one place: the milestones table and the
per-phase sections of `ROADMAP.md`. Read that for what is complete, what comes
next, and the acceptance criteria for the current phase. Do not restate phase
status in this file or in `README.md`.

---

## 8. Known limitations

- Track A uses contemporary labels and a clustered holdout; it is not a temporal
  or CAFA benchmark.
- MMseqs2 clustering does not guarantee that every qualifying pair lands in the
  same cluster. Task A therefore checks validation and test against train directly;
  whole offending clusters are moved to train until the search returns zero hits.
  This can change the nominal 80/10/10 split proportions.
- The zero-hit gate is relative to the recorded search (30% identity, 80%
  coverage, sensitivity 5.0). At sensitivity 7.5 a small residual remains:
  at least 5 validation queries (max identity 0.438) and at least 9 test queries
  (max 0.591) hit train (search capped at 1000 hits per query).
- Validation and test are not separated from each other: at least 8
  validation→test queries (max identity 0.604) and at least 6 test→validation
  queries (max 0.75) have hits (search capped at 1000 hits per query). This
  matters because the threshold is tuned on validation and applied to test.
- Repair moves whole clusters into train, so realized ratios are 83.37/8.41/8.22
  rather than 80/10/10, and the holdouts are homology-depleted relative to train.
- Clustering, and therefore the exact split, depends on the MMseqs2 build and
  platform; the artifact is local and gitignored, and its hash plus recorded
  platform identify it.
- Linux in the Nix shell is the validated target; the `.bat`/`.cmd` launcher
  path is unit-tested, but Windows is not a validated target.
- Track B follows CAFA6's temporal protocol; PK scores only terms not known at
  the official `t0` (2026-02-02), and NK/LK are smaller.
- Track B training uses the provided 18 June 2025 label snapshot, which is older
  than the official `t0`; this is conservative but not identical to the
  competition setup.
- Track B BP is large and sparse: 8,639 terms with at least five provided
  training proteins, versus 2,847 MF and 1,553 CC.
- The frozen 2025-06 graph drops 0.06% of human annotations; irrelevant to Track
  A v1, relevant if Track A later uses IA F-max.
- ESM-2 is frozen; no task-specific fine-tuning in v1.
- Sequences are truncated at 1,024 residues; 2,289 of 20,429 proteins (11.2%)
  lose C-terminal residues, which can remove domains or localization signals.
- Binary relevance treats unannotated protein–term pairs as negatives. Absence of
  an annotation is not evidence of absence; positive–unlabeled learning is a
  later extension, not part of v1.
- Colab sessions are ephemeral; embeddings must be sharded and cached in Drive.
