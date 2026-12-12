"""Shared test helpers."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

FIXTURES = Path(__file__).parent / "fixtures"


def _gzip_copy(src: Path, dst: Path) -> None:
    with open(src, "rb") as raw, gzip.open(dst, "wb") as packed:
        shutil.copyfileobj(raw, packed)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def gzipped(tmp_path: Path):
    """Return a callable that gzips a fixture into ``tmp_path``."""

    def _gzip(src: Path) -> Path:
        dst = tmp_path / f"{src.name}.gz"
        _gzip_copy(src, dst)
        return dst

    return _gzip


@pytest.fixture
def mini_layout(tmp_path: Path) -> Path:
    """Build a miniature project tree with the expected file names."""
    human = tmp_path / "data" / "raw" / "uniprot"
    human.mkdir(parents=True)
    _gzip_copy(FIXTURES / "human_proteins_mini.fasta", human / "human_proteins_2026_04.fasta.gz")
    _gzip_copy(
        FIXTURES / "human_annotations_mini.tsv",
        human / "human_go_annotations_2026_04.tsv.gz",
    )

    train = tmp_path / "data" / "raw" / "cafa6" / "train"
    train.mkdir(parents=True)
    shutil.copy(FIXTURES / "cafa6_train_terms_mini.tsv", train / "train_terms.tsv")
    shutil.copy(FIXTURES / "cafa6_train_taxonomy_mini.tsv", train / "train_taxonomy.tsv")

    evaluation = tmp_path / "data" / "raw" / "cafa6" / "eval"
    evaluation.mkdir(parents=True)
    for kind in ("NK", "LK", "PK", "PK_known"):
        shutil.copy(
            FIXTURES / f"cafa6_groundtruth_{kind}_mini.tsv",
            evaluation / f"May2026_groundtruth_{kind}.tsv",
        )
    shutil.copy(FIXTURES / "cafa6_sequences_mini.fasta", evaluation / "test_sequences.fasta")
    return tmp_path


class _SmokeEmbedder:
    name = "fake"
    dim = 4

    def cache_key(self) -> str:
        return "smoke-embedder-v1"

    def transform(self, sequences) -> np.ndarray:
        rows = []
        for sequence in sequences:
            rows.append(
                [
                    np.log1p(len(sequence)),
                    sequence.count("A") / max(len(sequence), 1),
                    sequence.count("C") / max(len(sequence), 1),
                    sequence.count("D") / max(len(sequence), 1),
                ]
            )
        return np.asarray(rows, dtype=np.float16)


def _smoke_split_payload(accessions: dict[str, str], fasta_digest: str) -> dict[str, object]:
    counts = {
        name: sum(label == name for label in accessions.values())
        for name in ("train", "validation", "test")
    }
    gate = {"min_seq_id": 0.30, "coverage": 0.80, "coverage_mode": 0, "max_seqs": 1000}
    zero = {"queries_with_hits": 0, "max_identity": 0.0}
    return {
        "schema_version": 3,
        "track": "A",
        "dataset": "smoke fixture",
        "input_fasta": "human_proteins_2026_04.fasta.gz",
        "input_sha256": fasta_digest,
        "platform": {"system": "linux", "machine": "x86_64", "python": "3.12.0"},
        "mmseqs": {
            "executable": "/usr/bin/mmseqs",
            "version": "18-smoke",
            "workflow": "easy-cluster",
            "parameters": {
                "min_seq_id": 0.30,
                "coverage": 0.80,
                "coverage_mode": 0,
                "cluster_mode": 0,
                "cluster_reassign": True,
                "search_sensitivity": 5.0,
                "search_max_seqs": 1000,
            },
        },
        "split": {
            "protein_counts": counts,
            "cluster_counts": dict(counts),
            "total_proteins": len(accessions),
            "total_clusters": len(accessions),
        },
        "leak_check": {
            "hits": 0,
            **gate,
            "sensitivity": 5.0,
            "rounds": 1,
            "hits_observed_before_repair": 0,
            "moved_clusters_to_train": 0,
            "moved_proteins_to_train": 0,
            "final_protein_counts": counts,
            "holdout_cross_check": {
                **gate,
                "sensitivity": 5.0,
                "repaired": False,
                "validation_vs_test": zero,
                "test_vs_validation": zero,
            },
            "strict_probe": {
                **gate,
                "sensitivity": 7.5,
                "repaired": False,
                "validation_vs_train": zero,
                "test_vs_train": zero,
            },
        },
        "assignments": {
            accession: {"cluster": accession, "split": split}
            for accession, split in accessions.items()
        },
    }


@pytest.fixture
def track_a_smoke_root(tmp_path: Path) -> Path:
    """Create a complete tiny Track A root suitable for train/evaluate smoke tests."""
    from pfpred.features.cache import build_cache
    from pfpred.paths import sha256_file

    raw = tmp_path / "data" / "raw"
    uniprot = raw / "uniprot"
    derived = tmp_path / "data" / "derived"
    uniprot.mkdir(parents=True)
    derived.mkdir(parents=True)

    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    accessions = {
        **{f"T{i}": "train" for i in range(1, 9)},
        **{f"V{i}": "validation" for i in range(1, 4)},
        **{f"E{i}": "test" for i in range(1, 4)},
    }
    fasta = uniprot / "human_proteins_2026_04.fasta.gz"
    with gzip.open(fasta, "wt", encoding="utf-8") as handle:
        for index, accession in enumerate(accessions):
            length = 1025 if accession in {"V2", "E2"} else 40 + index
            sequence = (alphabet[index:] + alphabet * 80)[:length]
            handle.write(f">{accession}\n{sequence}\n")

    rows: list[tuple[str, str, str, str]] = []

    def annotate(proteins, term: str, aspect: str = "F", evidence: str = "IDA") -> None:
        rows.extend((protein, term, aspect, evidence) for protein in proteins)

    annotate([f"T{i}" for i in range(1, 7)] + ["V1", "E1"], "GO:0001")
    annotate([f"T{i}" for i in range(1, 6)] + ["V1", "E2"], "GO:0002")
    annotate([f"T{i}" for i in range(2, 7)] + ["V2", "E2"], "GO:0003")
    annotate([f"T{i}" for i in range(3, 8)] + ["E1"], "GO:0004")
    annotate(["T1", "T8", "V3", "E3"], "GO:9999")
    annotate(["T2"], "GO:8888", evidence="IEA")
    annotate([f"T{i}" for i in range(1, 6)] + ["V1", "E1"], "GO:1000", aspect="P")
    annotate([f"T{i}" for i in range(1, 6)] + ["V2", "E2"], "GO:2000", aspect="C")
    annotations = uniprot / "human_go_annotations_2026_04.tsv.gz"
    with gzip.open(annotations, "wt", encoding="utf-8", newline="") as handle:
        handle.write("Entry\tGO\tAspect\tEvidence\n")
        for row in rows:
            handle.write("\t".join(row) + "\n")

    fasta_digest = sha256_file(fasta)
    split_payload = _smoke_split_payload(accessions, fasta_digest)
    split_path = derived / "human_split.json"
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    split_digest = sha256_file(split_path)
    annotation_digest = sha256_file(annotations)
    terms = {
        "F": {"GO:0001": 6, "GO:0002": 5, "GO:0003": 5, "GO:0004": 5},
        "P": {"GO:1000": 5},
        "C": {"GO:2000": 5},
    }
    vocabulary = {
        "schema_version": 2,
        "track": "A",
        "dataset": "smoke fixture",
        "evidence_policy": {"name": "curated", "excluded": ["IEA", "ND", "NR"]},
        "selection": {
            "min_count": 5,
            "count_unit": "distinct training proteins per GO term",
            "ancestor_propagation": False,
            "fit_split": "train",
        },
        "provenance": {
            "split_file": split_path.name,
            "split_sha256": split_digest,
            "input_fasta": fasta.name,
            "input_fasta_sha256": fasta_digest,
            "platform": split_payload["platform"],
            "mmseqs": split_payload["mmseqs"],
            "annotations_file": annotations.name,
            "annotations_sha256": annotation_digest,
            "fasta_verified": True,
        },
        "aspects": {
            aspect: {"name": name, "term_count": len(aspect_terms), "terms": aspect_terms}
            for (aspect, name), aspect_terms in zip(
                (("F", "MF"), ("P", "BP"), ("C", "CC")), terms.values(), strict=True
            )
        },
    }
    vocabulary_path = derived / "human_vocabulary.json"
    vocabulary_path.write_text(json.dumps(vocabulary, indent=2), encoding="utf-8")

    cache = build_cache(
        fasta,
        derived / "smoke_cache",
        _SmokeEmbedder(),
        execution={
            "device": "cpu",
            "precision": "cpu-fp32",
            "python": "3.12.0",
            "torch": "smoke",
            "transformers": "smoke",
        },
        model={"id": "smoke", "revision": "smoke"},
        shard_size=4,
        raw_root=raw,
    )

    config = {
        "schema_version": 1,
        "track": "A",
        "dataset": "smoke fixture",
        "seed": 42,
        "evidence_policy": "curated",
        "paths": {
            "fasta": str(fasta.relative_to(tmp_path)),
            "annotations": str(annotations.relative_to(tmp_path)),
            "split": str(split_path.relative_to(tmp_path)),
            "vocabulary": str(vocabulary_path.relative_to(tmp_path)),
            "embeddings_cache": str(cache.relative_to(tmp_path)),
            "runs": "artifacts/runs",
        },
        "features": {"name": "fake", "dimension": 4, "dtype": "float16", "max_residues": 1024},
        "metrics": {"threshold_grid": {"start": 0.0, "stop": 1.0, "step": 0.25}},
        "models": {
            "lr": {
                "C": [0.1, 1.0],
                "class_weight": [None, "balanced"],
                "solver": "lbfgs",
                "max_iter": 200,
                "tol": 0.0001,
                "n_jobs": 1,
                "selection_metric": "validation_macro_ap",
            },
            "mlp": {
                "hidden": 8,
                "dropout": 0.1,
                "batch_size": 2,
                "learning_rate": 0.01,
                "weight_decay": 0.01,
                "max_epochs": 4,
                "patience": 2,
                "device": "cpu",
                "standardize": True,
                "selection_metric": "validation_macro_ap",
            },
        },
    }
    config_path = tmp_path / "configs" / "track_a.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return tmp_path
