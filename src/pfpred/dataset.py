"""Leakage-aware assembly of Track A modelling matrices.

The embedding cache supplies row order, the split supplies membership, and the
frozen train-only vocabulary supplies the column order.  Every join is by
accession, never by position.  Callers choose which splits to load: training
requests only train/validation, so test labels never enter its label map.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from pfpred.config import TrackConfig, normalize_aspect
from pfpred.features.cache import CacheError, validate_cache
from pfpred.features.esm2 import MAX_RESIDUES, ESM2Embedder
from pfpred.paths import sha256_file
from pfpred.records import ASPECT_NAMES
from pfpred.splits import SPLIT_NAMES, SplitError, load_split
from pfpred.uniprot import load_labels, read_fasta
from pfpred.vocabulary import VOCABULARY_SCHEMA_VERSION


class DatasetError(ValueError):
    """Raised when modelling inputs are inconsistent or would leak holdout labels."""


@dataclass(frozen=True, slots=True)
class SplitData:
    """One aspect-filtered split, with sparse protein-term targets."""

    name: str
    accessions: tuple[str, ...]
    features: np.ndarray
    targets: sparse.csr_matrix
    truncated: np.ndarray
    counts: dict[str, object]


@dataclass(frozen=True, slots=True)
class AspectDataset:
    """Frozen feature/label matrices for one aspect and the requested splits."""

    aspect: str
    aspect_name: str
    terms: tuple[str, ...]
    term_support: np.ndarray
    splits: dict[str, SplitData]
    provenance: dict[str, object]

    @property
    def terms_sha256(self) -> str:
        return hashlib.sha256("\n".join(self.terms).encode("utf-8")).hexdigest()


def aligned_split_labels(accessions: Sequence[str], assignments: Mapping[str, object]) -> list[str]:
    """Align split labels to cache order and reject duplicate/missing/extra IDs."""
    if len(set(accessions)) != len(accessions):
        raise DatasetError("embedding accessions contain duplicates")
    accession_set = set(accessions)
    unknown = sorted(set(assignments) - accession_set)
    missing = sorted(accession_set - set(assignments))
    if unknown or missing:
        details = []
        if missing:
            details.append(f"{len(missing)} cache proteins lack a split (e.g. {missing[:5]})")
        if unknown:
            details.append(f"{len(unknown)} split proteins lack embeddings (e.g. {unknown[:5]})")
        raise DatasetError("split/cache accession mismatch: " + "; ".join(details))
    labels: list[str] = []
    for accession in accessions:
        assignment = assignments[accession]
        if not isinstance(assignment, Mapping):
            raise DatasetError(f"split assignment for {accession!r} must be an object")
        label = assignment.get("split")
        if label not in SPLIT_NAMES:
            raise DatasetError(f"invalid split label for {accession!r}: {label!r}")
        labels.append(str(label))
    return labels


def _read_json(path: Path, context: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"could not read {context} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{context} root must be an object")
    return payload


def _load_cache(config: TrackConfig) -> tuple[list[str], np.ndarray, dict[str, object]]:
    try:
        manifest = validate_cache(config.paths.embeddings_cache)
    except (CacheError, OSError, ValueError) as exc:
        raise DatasetError(f"embedding cache validation failed: {exc}") from exc
    identity = manifest["identity"]
    final = manifest["final"]
    if identity["name"] != config.features.name:
        raise DatasetError(
            f"cache embedder {identity['name']!r} does not match config {config.features.name!r}"
        )
    if identity["dimension"] != config.features.dimension:
        raise DatasetError("embedding cache dimension does not match the config")
    if identity["dtype"] != config.features.dtype:
        raise DatasetError("embedding cache dtype does not match the config")
    if config.features.name == "esm2":
        if config.features.max_residues != MAX_RESIDUES:
            raise DatasetError(f"ESM-2 max_residues must be {MAX_RESIDUES}")
        if identity["embedder_key"] != ESM2Embedder().cache_key():
            raise DatasetError("embedding cache key does not match the frozen ESM-2 configuration")
    accessions_path = config.paths.embeddings_cache / "accessions.json"
    accessions = _read_json(accessions_path, "embedding accessions").get("accessions")
    if not isinstance(accessions, list) or any(not isinstance(a, str) or not a for a in accessions):
        raise DatasetError("embedding accessions must be a list of non-empty strings")
    if len(accessions) != final["rows"] or len(set(accessions)) != len(accessions):
        raise DatasetError("embedding accession count/order is inconsistent")
    matrix = np.load(
        config.paths.embeddings_cache / "embeddings.npy", mmap_mode="r", allow_pickle=False
    )
    if matrix.shape != (len(accessions), config.features.dimension):
        raise DatasetError("embedding matrix shape does not match its accessions")
    return accessions, matrix, manifest


def _load_vocabulary(
    config: TrackConfig,
    *,
    aspect: str,
    split_digest: str,
    annotation_digest: str,
    fasta_digest: str,
) -> tuple[tuple[str, ...], np.ndarray]:
    payload = _read_json(config.paths.vocabulary, "vocabulary")
    if payload.get("schema_version") != VOCABULARY_SCHEMA_VERSION:
        raise DatasetError(f"vocabulary schema_version must be {VOCABULARY_SCHEMA_VERSION}")
    if payload.get("track") != config.track:
        raise DatasetError("vocabulary track does not match the run config")
    policy = payload.get("evidence_policy")
    if not isinstance(policy, dict) or policy.get("name") != config.evidence_policy:
        raise DatasetError("vocabulary evidence policy does not match the run config")
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise DatasetError("vocabulary is missing provenance")
    expected = {
        "split_sha256": split_digest,
        "annotations_sha256": annotation_digest,
        "input_fasta_sha256": fasta_digest,
    }
    for key, digest in expected.items():
        if provenance.get(key) != digest:
            raise DatasetError(f"vocabulary provenance mismatch: {key}")
    aspects = payload.get("aspects")
    if not isinstance(aspects, dict) or not isinstance(aspects.get(aspect), dict):
        raise DatasetError(f"vocabulary has no aspect {aspect!r}")
    aspect_payload = aspects[aspect]
    raw_terms = aspect_payload.get("terms")
    if not isinstance(raw_terms, dict) or not raw_terms:
        raise DatasetError(f"vocabulary is empty for aspect {aspect!r}")
    if aspect_payload.get("term_count") != len(raw_terms):
        raise DatasetError("vocabulary term_count does not match its terms")
    for term, support in raw_terms.items():
        if not isinstance(term, str) or not term:
            raise DatasetError("vocabulary contains an invalid GO term")
        if not isinstance(support, int) or isinstance(support, bool) or support < 1:
            raise DatasetError(f"invalid training support for vocabulary term {term!r}")
    ordered = sorted(raw_terms, key=lambda term: (-raw_terms[term], term))
    support = np.asarray([raw_terms[term] for term in ordered], dtype=np.int64)
    return tuple(ordered), support


def _fasta_lengths(path: Path, expected_accessions: set[str]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for protein in read_fasta(path):
        if protein.accession in lengths:
            raise DatasetError(f"duplicate FASTA accession {protein.accession!r}")
        lengths[protein.accession] = len(protein.sequence)
    if set(lengths) != expected_accessions:
        missing = sorted(expected_accessions - set(lengths))
        extra = sorted(set(lengths) - expected_accessions)
        raise DatasetError(
            "FASTA/cache accession mismatch: "
            f"missing {missing[:5]} ({len(missing)}), extra {extra[:5]} ({len(extra)})"
        )
    return lengths


def _split_data(
    name: str,
    indices: Sequence[int],
    accessions: Sequence[str],
    matrix: np.ndarray,
    labels: Mapping[str, frozenset[str]],
    term_position: Mapping[str, int],
    lengths: Mapping[str, int],
    max_residues: int,
) -> SplitData:
    term_set = set(term_position)
    proteins_with_labels = [i for i in indices if labels.get(accessions[i])]
    selected = [i for i in proteins_with_labels if term_set.intersection(labels[accessions[i]])]
    rows: list[int] = []
    columns: list[int] = []
    for row, index in enumerate(selected):
        for term in term_set.intersection(labels[accessions[index]]):
            rows.append(row)
            columns.append(term_position[term])
    n_terms = len(term_position)
    targets = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(len(selected), n_terms),
        dtype=np.float32,
    )
    selected_accessions = tuple(accessions[i] for i in selected)
    features = np.asarray(matrix[selected], dtype=np.float32)
    truncated = np.asarray(
        [lengths[accession] > max_residues for accession in selected_accessions], dtype=bool
    )
    pairs_all = sum(len(labels[accessions[i]]) for i in proteins_with_labels)
    pairs_covered = sum(
        len(term_set.intersection(labels[accessions[i]])) for i in proteins_with_labels
    )
    counts: dict[str, object] = {
        "proteins_in_split": len(indices),
        "proteins_with_aspect_labels": len(proteins_with_labels),
        "proteins_dropped_zero_retained": len(proteins_with_labels) - len(selected),
        "proteins": len(selected),
        "annotation_pairs_all": int(pairs_all),
        "annotation_pairs_covered": int(pairs_covered),
        "coverage": float(pairs_covered / pairs_all) if pairs_all else 0.0,
        "positive_pairs": int(targets.sum()),
        "truncated_proteins": int(truncated.sum()),
    }
    return SplitData(
        name=name,
        accessions=selected_accessions,
        features=features,
        targets=targets,
        truncated=truncated,
        counts=counts,
    )


def load_aspect_dataset(
    config: TrackConfig, aspect: str, *, splits: Sequence[str]
) -> AspectDataset:
    """Load one Track A aspect for exactly the requested splits.

    ``pfpred train`` passes ``("train", "validation")``; ``pfpred evaluate``
    passes ``("test",)``.  Annotation rows are filtered to those split members
    before labels are grouped, so an unrequested holdout cannot enter fitting or
    threshold selection.
    """
    aspect = normalize_aspect(aspect)
    requested = tuple(dict.fromkeys(splits))
    if not requested or any(name not in SPLIT_NAMES for name in requested):
        raise DatasetError(f"splits must be a non-empty subset of {SPLIT_NAMES}")
    accessions, matrix, manifest = _load_cache(config)
    try:
        split_payload = load_split(config.paths.split, fasta_path=config.paths.fasta)
    except (SplitError, OSError, ValueError) as exc:
        raise DatasetError(f"split validation failed: {exc}") from exc
    assignments = split_payload.get("assignments")
    if not isinstance(assignments, dict):
        raise DatasetError("split assignments must be an object")
    split_labels = aligned_split_labels(accessions, assignments)
    fasta_digest = sha256_file(config.paths.fasta)
    annotation_digest = sha256_file(config.paths.annotations)
    split_digest = sha256_file(config.paths.split)
    terms, support = _load_vocabulary(
        config,
        aspect=aspect,
        split_digest=split_digest,
        annotation_digest=annotation_digest,
        fasta_digest=fasta_digest,
    )
    lengths = _fasta_lengths(config.paths.fasta, set(accessions))
    wanted = {
        accession
        for accession, label in zip(accessions, split_labels, strict=True)
        if label in requested
    }
    labels = load_labels(config.paths.annotations, aspect=aspect, entries=wanted)
    unexpected = set(labels) - wanted
    if unexpected:
        raise DatasetError("label loader returned proteins outside the requested splits")
    term_position = {term: index for index, term in enumerate(terms)}
    split_data: dict[str, SplitData] = {}
    for name in requested:
        indices = [i for i, label in enumerate(split_labels) if label == name]
        split_data[name] = _split_data(
            name,
            indices,
            accessions,
            matrix,
            labels,
            term_position,
            lengths,
            config.features.max_residues,
        )
    provenance: dict[str, object] = {
        "fasta": {"path": str(config.paths.fasta), "sha256": fasta_digest},
        "annotations": {"path": str(config.paths.annotations), "sha256": annotation_digest},
        "split": {"path": str(config.paths.split), "sha256": split_digest},
        "vocabulary": {
            "path": str(config.paths.vocabulary),
            "sha256": sha256_file(config.paths.vocabulary),
        },
        "embedding_cache": {
            "path": str(config.paths.embeddings_cache),
            "identity": manifest["identity"],
            "final": manifest["final"],
        },
    }
    return AspectDataset(
        aspect=aspect,
        aspect_name=ASPECT_NAMES[aspect],
        terms=terms,
        term_support=support,
        splits=split_data,
        provenance=provenance,
    )


def dataset_summary(dataset: AspectDataset) -> dict[str, object]:
    """Return the JSON-safe dataset identity and per-split coverage counts."""
    return {
        "track": "A",
        "aspect": dataset.aspect,
        "aspect_name": dataset.aspect_name,
        "vocabulary_size": len(dataset.terms),
        "terms_sha256": dataset.terms_sha256,
        "term_support": {
            "min": int(dataset.term_support.min()),
            "median": float(np.median(dataset.term_support)),
            "max": int(dataset.term_support.max()),
        },
        "splits": {name: split.counts for name, split in dataset.splits.items()},
    }
