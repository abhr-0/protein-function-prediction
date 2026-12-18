"""Prepare deterministic CAFA6 FASTAs for Track B embedding extraction."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pfpred import cafa6
from pfpred.features.cache import fasta_content_sha256
from pfpred.io import write_json_atomic
from pfpred.paths import Layout, ensure_not_raw, sha256_file
from pfpred.records import DataFormatError

PROVENANCE_SCHEMA_VERSION = 1
TRUNCATION_LIMIT = 1024
GT_KINDS = ("NK", "LK", "PK")


def _source_entry(layout: Layout, path: Path) -> dict[str, object]:
    try:
        recorded = str(path.resolve().relative_to(layout.root.resolve()))
    except ValueError:
        recorded = str(path)
    return {"path": recorded, "sha256": sha256_file(path)}


def _select_sequences(
    source: Path,
    wanted: frozenset[str],
    destination: Path,
) -> tuple[dict[str, str], dict[str, int]]:
    """Write selected records in source order and reject duplicate source IDs."""
    seen: set[str] = set()
    selected: dict[str, str] = {}
    source_records = 0
    residues = 0
    max_length = 0
    truncated = 0
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for protein in cafa6.read_sequences(source):
                source_records += 1
                if protein.accession in seen:
                    raise DataFormatError(
                        f"{source}: duplicate normalized accession {protein.accession!r}"
                    )
                seen.add(protein.accession)
                if protein.accession not in wanted:
                    continue
                if not protein.sequence:
                    raise DataFormatError(
                        f"{source}: empty sequence for selected accession {protein.accession!r}"
                    )
                handle.write(f">{protein.accession}\n{protein.sequence}\n")
                selected[protein.accession] = protein.sequence
                length = len(protein.sequence)
                residues += length
                max_length = max(max_length, length)
                truncated += length > TRUNCATION_LIMIT
            handle.flush()
            os.fsync(handle.fileno())
        missing = sorted(wanted - selected.keys())
        if missing:
            sample = missing[:5]
            raise DataFormatError(
                f"{source}: missing {len(missing)} required accessions; "
                f"first {len(sample)}: {sample}"
            )
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return selected, {
        "source_records": source_records,
        "selected": len(selected),
        "unselected_source_records": source_records - len(selected),
        "residues": residues,
        "max_length": max_length,
        "truncated_over_1024": truncated,
    }


def prepare_track_b_embeddings(layout: Layout, output_dir: Path | None = None) -> dict[str, object]:
    """Write ``train.fasta``, ``gt.fasta`` and provenance under derived storage."""
    output = ensure_not_raw(output_dir or layout.derived / "track_b", raw_root=layout.raw)
    output.mkdir(parents=True, exist_ok=True)

    train_wanted = frozenset(
        annotation.entry for annotation in cafa6.read_terms(layout.cafa6_train_terms)
    )
    gt_paths = [layout.cafa6_groundtruth(kind) for kind in GT_KINDS]
    gt_wanted = cafa6.groundtruth_union(gt_paths)

    train_fasta = output / "train.fasta"
    gt_fasta = output / "gt.fasta"
    train_sequences, train_stats = _select_sequences(
        layout.cafa6_train_sequences, train_wanted, train_fasta
    )
    gt_sequences, gt_stats = _select_sequences(layout.cafa6_test_sequences, gt_wanted, gt_fasta)

    overlap = sorted(train_sequences.keys() & gt_sequences.keys())
    different = sorted(
        accession for accession in overlap if train_sequences[accession] != gt_sequences[accession]
    )

    provenance: dict[str, object] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "track": "B",
        "purpose": "CAFA6 embedding extraction inputs",
        "truncation_limit": TRUNCATION_LIMIT,
        "sources": {
            "train_terms": _source_entry(layout, layout.cafa6_train_terms),
            "train_sequences": _source_entry(layout, layout.cafa6_train_sequences),
            "test_sequences": _source_entry(layout, layout.cafa6_test_sequences),
            **{
                f"groundtruth_{kind}": _source_entry(layout, path)
                for kind, path in zip(GT_KINDS, gt_paths, strict=True)
            },
        },
        "datasets": {
            "train": {
                "fasta": train_fasta.name,
                "file_sha256": sha256_file(train_fasta),
                "content_sha256": fasta_content_sha256(train_fasta),
                "records": train_stats["selected"],
                "residues": train_stats["residues"],
                "max_length": train_stats["max_length"],
                "truncated_over_1024": train_stats["truncated_over_1024"],
                "selection": {
                    "rule": "accessions in provided train/train_terms.tsv",
                    "required": len(train_wanted),
                    "source_records": train_stats["source_records"],
                    "unselected_source_records": train_stats["unselected_source_records"],
                },
            },
            "gt": {
                "fasta": gt_fasta.name,
                "file_sha256": sha256_file(gt_fasta),
                "content_sha256": fasta_content_sha256(gt_fasta),
                "records": gt_stats["selected"],
                "residues": gt_stats["residues"],
                "max_length": gt_stats["max_length"],
                "truncated_over_1024": gt_stats["truncated_over_1024"],
                "selection": {
                    "rule": "union of May2026_groundtruth_{NK,LK,PK}.tsv",
                    "required": len(gt_wanted),
                    "source_records": gt_stats["source_records"],
                    "unselected_source_records": gt_stats["unselected_source_records"],
                },
            },
        },
        "overlap": {
            "count": len(overlap),
            "identical_sequences": len(overlap) - len(different),
            "different_sequences": len(different),
            "different_accessions": different,
        },
    }
    write_json_atomic(output / "provenance.json", provenance)
    return provenance
