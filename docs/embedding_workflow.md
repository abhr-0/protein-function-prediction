# ESM-2 embedding workflow (Track A and Track B)

## Track A extraction

Use `notebooks/colab_embed.ipynb` with a Colab T4 runtime. Upload the repository
(including `.git`, `data/raw/`, and `data/derived/`) to Drive and set `REPO_ROOT`
in the notebook; the default is
`/content/drive/MyDrive/PFP/protein-function-prediction`. Set
`DATASET = "track_a_human"`. The repository requires Python 3.12 or newer and
the locked `embed` extra. The notebook installs dependencies into a local
`/content/venv` (`UV_PROJECT_ENVIRONMENT`) so the repository on Drive is not
modified, and writes caches beside the repository under
`REPO_ROOT.parent / "embedding_caches"`. The delivered cache records a Colab T4
extraction; verify the runtime before further extraction. The notebook pins uv
0.13.7, verified locally on Windows; the roadmap's uv 0.11.21 is the historical
Phase 0 environment, not a claim about this pin.

The notebook checks the FASTA against the SHA-256 in `docs/data_sources.md`
and runs the read-only `pfpred preflight --fasta /path/to/input.fasta.gz` before
smoke and full extraction. It reports unsupported residues by accession and
checks whole sequences, including beyond the 1024-residue truncation. It never
substitutes residues.

Run the eight-record smoke test first. It verifies checksums, accession order,
FP16 shape and finite values, then invokes the command again to check reuse.
Smoke inputs and cache are separate from the full cache. The model cache and
outputs reside on Drive. Only explicitly enable the full-run notebook cell
after the smoke test succeeds. An equivalent full-run command is:

```bash
uv run --no-sync pfpred embed --fasta /path/on/drive/human_proteins_2026_04.fasta.gz --cache-root /path/on/drive/full_cache --device cuda --batch-size 1 --shard-size 512
```

The cache directory contains a manifest, checksummed FP16 NumPy shards,
`embeddings.npy` and `accessions.json`. Each matrix row matches the accession
at the same position in the JSON list. After disconnection, mount Drive and
repeat the command with the same settings: verified shards are reused. Only
one writer may use a cache at a time; no locking or concurrent-writer detection
is implemented. Mounted Drive does not guarantee local
filesystem durability; validate checksums after restart or transfer.

Schema 3 hashes UTF-8 FASTA content after decompression, preserving line endings,
and retains execution settings in the identity. It records the original source
filename, byte size and file-byte SHA-256 separately; these are provenance for
the first input, not updated on reuse. Validation checks their format, not the
availability or contents of the original file. Legacy schema 2 can contain a
file-byte digest or content digest; exact legacy identities are reused in place.
For a schema 2 cache created from gzip file bytes, supply the original gzip to
locate it; the digest alone cannot identify an uncompressed equivalent.

Different execution settings normally create a different cache. The
`embed --reuse-compatible` option opts into reuse of a unique completed cache and
warns with both cached and requested execution provenance; it never changes the
reused manifest. A validated completed compatible cache takes precedence over
an incomplete or damaged exact cache. Incomplete candidates with different
execution settings are skipped; otherwise an exact partial cache is resumed.
Multiple completed matches
are listed as an error; use a separate root or request an exact execution identity.
Hardware and runtime changes can affect floating-point results. Corrupt shards are
recomputed; corrupt final files are reassembled from valid shards. A malformed
manifest is rejected and requires manual investigation.

To resume using the delivered cache from the repository root, pass its **parent**
directory as the cache root:

```bash
uv run --no-sync pfpred embed --fasta data/raw/uniprot/human_proteins_2026_04.fasta.gz --cache-root data/derived/track_a/esm2 --device cuda --batch-size 1 --shard-size 512 --reuse-compatible
```

The option permits reuse of vectors produced under different execution settings;
inspect the warning and cached provenance before relying on them. It skips
incomplete caches from other executions. If no compatible completed cache is
found, the command can create a new cache and start fresh inference. Without the
option, runtime drift can also cause fresh inference. The notebook defaults
`REUSE_COMPATIBLE` to `True`, allowing cross-execution reuse with a warning;
set it to `False` to require matching execution settings.

Interrupted writes can leave `.tmp` files. They are not automatically deleted:
legacy temporary names cannot be distinguished reliably from user data. Inspect
them manually with no writer active. Cache validation itself never removes them.

The delivered Track A cache is
`data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443`.
It contains 20,429 × 1,280 FP16 vectors; `embeddings.npy` is 52,298,368 bytes
with SHA-256 `0322420ad27dc7622efc69de7636af77f5a0a801e163966c2b0bb32d32b649ce`.
The logical FASTA digest is `5374eb7b23173800a218b9459d6b7ccf23d4a61fa8076d4b8fbcbda3ea427e91`;
the compressed source digest is in `docs/data_sources.md`. Including shards,
the cache occupies approximately 102 MiB.

The manifest records CUDA and software versions but does not record a GPU model
or driver. The T4 extraction is based on the reported workflow, not independently
established by the cache manifest.

Verify without writing:

```bash
uv run pfpred validate-embeddings data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443 --fasta data/raw/uniprot/human_proteins_2026_04.fasta.gz
```

## Track B CAFA6 extraction and storage

Input preparation is implemented and has been run locally; full extraction has
not yet been performed. Use the CAFA6 bundle, not the human UniProt FASTA or its
Track A cache.

Run the helper once from the repository root:

```bash
uv run pfpred prepare-track-b-embeddings
```

It writes `data/derived/track_b/train.fasta`, `gt.fasta`, and `provenance.json`
without modifying `data/raw/`:

1. Train records are accessions present in `train/train_terms.tsv`, selected
   from `train/train_sequences.fasta`.
2. GT records are the union of accession IDs from
   `eval/May2026_groundtruth_NK.tsv`, `LK.tsv`, and `PK.tsv`, selected from
   `eval/test_sequences.fasta`. Ground-truth files select evaluation IDs only;
   they never drive training or feature selection.
3. Records keep source-file order with normalized `>ACCESSION` headers. The
   helper rejects duplicate normalized accessions anywhere in either source,
   empty selected sequences, and missing required IDs. Provenance records the
   source and derived SHA-256 digests, counts, residue and truncation stats,
   selection counts, and full-sequence comparison for overlapping IDs.

Prepared local inputs (2026-12-18):

| Dataset | Records | Residues | Max length | Length > 1,024 | File/content SHA-256 |
|---|---:|---:|---:|---:|---|
| `train.fasta` | 82,404 | 43,327,058 | 35,213 | 7,623 | `908619bcacb1c65ef86aeb070763ff97b236bbca45843d7a3bcc7daba603d969` |
| `gt.fasta` | 8,023 | 4,801,990 | 12,345 | 1,016 | `bb5c2da58af35470deb95c8b513e100bd6a0a48775ed5933e25663d552108a63` |

The source training FASTA had exactly 82,404 records. The GT union selected
8,023 of 224,121 test records. All 7,219 overlapping IDs have identical full
normalized sequences (0 differences); each dataset still keeps its own sequence
and cache, and matching IDs are joined by accession, never by row order.

The notebook selects one dataset at a time with `DATASET`:
`track_a_human`, `track_b_train`, or `track_b_gt`. Because the whole repository
is uploaded to Drive, Track B reads its inputs from
`REPO_ROOT/data/derived/track_b/{train.fasta,gt.fasta,provenance.json}` without
a separate upload path. The notebook loads the expected FASTA digest and record
count from provenance, verifies the input, and uses separate cache roots under
`REPO_ROOT.parent / "embedding_caches"` (`track_b_train` and `track_b_gt`). Run
the eight-record smoke test for each dataset before full extraction; never
reuse a cache across datasets. Validate each completed cache locally with
`pfpred validate-embeddings <directory> --fasta <derived-fasta>` and keep the
manifest identities.

Each FP16 vector has 1,280 values, or 2,560 bytes. Assuming exactly the
documented counts, train vectors occupy 210,954,240 bytes (201.18 MiB) and GT
vectors 20,538,880 bytes (19.59 MiB), totaling 231,493,120 bytes (220.77 MiB)
for one copy. Current caches retain both shards and final matrices: approximately
441.54 MiB combined, excluding NumPy headers, manifests, input FASTAs, model
weights, filesystem overhead and headroom. Initial assembly temporarily holds
shards plus a final-sized temporary matrix; rebuilding an existing final matrix
can additionally retain the old final until replacement. Allow at least another
201.18 MiB for a train rebuild (or 19.59 MiB for a GT rebuild), plus a 512-row
temporary shard of about 1.25 MiB and overhead. Provision additional Drive space
for model files, smoke attempts and interrupted temporary files.

For Phase 5, train labels and vocabulary come only from the provided CAFA6
training labels (18 June 2025) in `train/train_terms.tsv`, with per-aspect
protein sets and raw annotations. Use the GT sequence cache for predictions,
retaining the NK/LK/PK membership and known-at-`t0` information for the official
evaluation; overlap with the provided training set is part of the temporal
benchmark, not permission to train on GT labels. Apply the frozen CAFA6 graph and
IA only at evaluation with the official evaluator protocol
(`claradepaolis/CAFA-evaluator-PK`; commit recorded in `docs/data_sources.md`),
including `-known` for PK. Do not use GT labels to fit, select hyperparameters or
thresholds, and do not reuse Track A vocabularies or labels.

Track B extraction may run on Colab in parallel with Track A Phase 4; the
representation is already locked, so extraction does not depend on model
choices. Keep the train and GT caches separate and validate both before use.
