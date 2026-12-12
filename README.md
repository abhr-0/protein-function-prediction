# Protein Function Prediction

Sequence-only prediction of Gene Ontology terms, rebuilt from scratch as two
experiments that share one codebase.

The `pfpred` package has adapters for both tracks, a `pfpred verify` command
that checks the 25 raw-data counts, `pfpred cluster` for Track A splits, and
`pfpred vocab` for the per-aspect train-only Track A GO vocabulary and its
coverage report.

`pfpred preflight`, `embed`, and `validate-embeddings` support extraction and
read-only cache verification; see [the embedding workflow](docs/embedding_workflow.md).

`pfpred train` fits one Track A `(aspect, model)` run and freezes its validation
threshold; `pfpred evaluate` applies the frozen run to test. The versioned
config is `configs/track_a.yaml`; see [the training protocol](docs/training.md).

Phase status, milestones, locked decisions, and measured results live in
[ROADMAP.md](ROADMAP.md), which is their single owner. A local, untracked
`PLAN.md` may hold the current commit-level checklist.

## Two tracks

| | Track A — internal | Track B — CAFA6 |
|---|---|---|
| Proteins | human Swiss-Prot 2026_04 (20,429) | full CAFA6 (82,404 train / 8,023 GT) |
| Labels | UniProt `DR GO`, policy `curated` | provided CAFA6 training labels, 18 June 2025 |
| Split | MMseqs2 30% whole clusters; holdout-vs-train repair; ~83/8/8 | temporal: provided labels → May 2026 GT |
| Metric | micro/macro P/R/F1 | official CAFA6 evaluator (`f_micro_w`), NK/LK/PK |
| CAFA-comparable | no | yes |

Track A runs independent models per aspect for MF, BP, and CC. Track B covers
the same three aspects, with MF first as an end-to-end checkpoint. Features are
frozen ESM-2 650M embeddings; the baseline models are one-vs-rest logistic
regression and one independent single-head MLP per aspect. kNN, homology
transfer, and other arms are deferred.

## Data

Track A uses two small files derived once from the UniProtKB REST stream
(`reviewed:true AND organism_id:9606`, release 2026_04):

```
data/raw/uniprot/human_proteins_2026_04.fasta.gz          # 20,429 proteins, 6.4 MB
data/raw/uniprot/human_go_annotations_2026_04.tsv.gz     # 243,091 rows: Entry, GO, Aspect, Evidence
```

Track B uses the full CAFA6 bundle:

```
data/raw/cafa6/train/{train_terms.tsv,train_sequences.fasta,train_taxonomy.tsv}
data/raw/cafa6/test/{testsuperset.fasta,testsuperset-taxon-list.tsv}
data/raw/cafa6/eval/{go-basic.obo,IA.tsv,test_sequences.fasta,
                     May2026_groundtruth_*.tsv,
                     May2026_groundtruth_terms_of_interest.txt,README.md}
data/raw/cafa6/sample_submission.tsv
```

`data/raw/` is read-only. `data/` and `artifacts/` are gitignored. There are no
download scripts; the UniProt query, derivation rules, hashes, and counts are in
[docs/data_sources.md](docs/data_sources.md).

Track B final scoring uses the official CAFA6 evaluator,
`claradepaolis/CAFA-evaluator-PK`, pinned to the commit recorded in
[docs/data_sources.md](docs/data_sources.md). The PyPI `cafaeval` package does
not implement the required `-known` and `-toi` options. The evaluator is not
needed for Track A or for model development.

## Environment

Nix + direnv provide Python, uv, and MMseqs2:

```bash
direnv allow        # or: nix develop
uv sync
uv run pytest
uv run pfpred verify
```

Python dependencies are managed by `uv`; see `pyproject.toml`. ESM-2 inference
is optional (`uv sync --extra embed`) and normally runs on Colab.

## Layout

```
configs/            # one YAML per track, resolved per run
src/pfpred/         # adapters, config, datasets, models, evaluation, and CLI
tests/              # tiny fixtures, no network
notebooks/          # embedding, training-driver, and analysis notebooks
docs/               # data sources, embedding workflow, and training protocol
data/               # gitignored: raw / derived
artifacts/          # gitignored: runs/<run_id>/, analysis plots
```

## Non-goals for v1

kNN, sequence-homology transfer, ProtT5, hand-crafted features, ESM-2
fine-tuning, IA-weighted F-max on Track A, PPI, and download scripts are
deliberately deferred. Models stay in tested package modules; notebooks
orchestrate them and visualize run artifacts.
