from __future__ import annotations

import json
from pathlib import Path

import pytest

from pfpred.cafa6_embeddings import prepare_track_b_embeddings
from pfpred.cli import main
from pfpred.paths import Layout, ReadOnlyOutputError
from pfpred.records import DataFormatError


def _make_root(
    tmp_path: Path,
    *,
    train_fasta: str,
    test_fasta: str,
    train_terms: str = "EntryID\tterm\taspect\nP1\tGO:0000001\tF\nP2\tGO:0000002\tF\n",
    gt: dict[str, str] | None = None,
) -> Path:
    root = tmp_path / "root"
    train = root / "data" / "raw" / "cafa6" / "train"
    evaluation = root / "data" / "raw" / "cafa6" / "eval"
    train.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    (train / "train_terms.tsv").write_text(train_terms, encoding="utf8")
    (train / "train_sequences.fasta").write_text(train_fasta, encoding="utf8")
    (evaluation / "test_sequences.fasta").write_text(test_fasta, encoding="utf8")
    if gt is None:
        gt = {
            "NK": "EntryID\tterm\taspect\nP1\tGO:0000001\tF\n",
            "LK": "EntryID\tterm\taspect\nP1\tGO:0000003\tF\n",
            "PK": "EntryID\tterm\taspect\nP2\tGO:0000002\tF\n",
        }
    for kind, content in gt.items():
        (evaluation / f"May2026_groundtruth_{kind}.tsv").write_text(content, encoding="utf8")
    return root


def test_prepare_writes_source_order_fastas_and_provenance(tmp_path):
    root = _make_root(
        tmp_path,
        train_fasta=(">sp|P3|EXTRA\nAAA\n>sp|P2|B\nCCCC\n>sp|P1|A\n" + "M" * 1025 + "\n"),
        test_fasta=(">sp|P0|EXTRA\nGGG\n>sp|P2|B\nDDDD\n>sp|P1|A\n" + "M" * 1025 + "\n"),
    )
    layout = Layout(root)
    raw_before = {
        path: path.read_bytes() for path in (root / "data" / "raw").rglob("*") if path.is_file()
    }
    provenance = prepare_track_b_embeddings(layout)
    output = root / "data" / "derived" / "track_b"

    assert (output / "train.fasta").read_text(encoding="utf8") == (
        ">P2\nCCCC\n>P1\n" + "M" * 1025 + "\n"
    )
    assert (output / "gt.fasta").read_text(encoding="utf8") == (
        ">P2\nDDDD\n>P1\n" + "M" * 1025 + "\n"
    )
    assert provenance["schema_version"] == 1
    assert provenance["track"] == "B"
    train = provenance["datasets"]["train"]
    assert train["records"] == 2
    assert train["residues"] == 1029
    assert train["max_length"] == 1025
    assert train["truncated_over_1024"] == 1
    assert train["selection"]["source_records"] == 3
    assert train["selection"]["unselected_source_records"] == 1
    assert train["selection"]["required"] == 2
    gt = provenance["datasets"]["gt"]
    assert gt["records"] == 2
    assert gt["selection"]["source_records"] == 3
    assert provenance["overlap"] == {
        "count": 2,
        "identical_sequences": 1,
        "different_sequences": 1,
        "different_accessions": ["P2"],
    }
    assert set(provenance["sources"]) == {
        "train_terms",
        "train_sequences",
        "test_sequences",
        "groundtruth_NK",
        "groundtruth_LK",
        "groundtruth_PK",
    }
    assert all(len(entry["sha256"]) == 64 for entry in provenance["sources"].values())
    assert provenance == json.loads((output / "provenance.json").read_text(encoding="utf8"))
    assert raw_before == {
        path: path.read_bytes() for path in (root / "data" / "raw").rglob("*") if path.is_file()
    }


def test_prepare_rejects_duplicate_source_accessions(tmp_path):
    root = _make_root(
        tmp_path,
        train_fasta=">P1\nAA\n>sp|P1|DUP\nAA\n>P2\nCC\n",
        test_fasta=">P1\nAA\n>P2\nCC\n",
    )
    with pytest.raises(DataFormatError, match="duplicate normalized accession"):
        prepare_track_b_embeddings(Layout(root))


def test_prepare_rejects_missing_required_accession(tmp_path):
    root = _make_root(
        tmp_path,
        train_fasta=">P1\nAA\n",
        test_fasta=">P1\nAA\n>P2\nCC\n",
    )
    with pytest.raises(DataFormatError, match="missing 1 required accessions"):
        prepare_track_b_embeddings(Layout(root))


def test_prepare_rejects_empty_selected_sequence(tmp_path):
    root = _make_root(
        tmp_path,
        train_fasta=">P1\n\n>P2\nCC\n",
        test_fasta=">P1\nAA\n>P2\nCC\n",
    )
    with pytest.raises(DataFormatError, match="empty sequence"):
        prepare_track_b_embeddings(Layout(root))


def test_prepare_refuses_raw_output(tmp_path):
    root = _make_root(
        tmp_path,
        train_fasta=">P1\nAA\n>P2\nCC\n",
        test_fasta=">P1\nAA\n>P2\nCC\n",
    )
    layout = Layout(root)
    with pytest.raises(ReadOnlyOutputError):
        prepare_track_b_embeddings(layout, layout.raw / "derived")


def test_cli_prepare_reports_summary(tmp_path, capsys):
    root = _make_root(
        tmp_path,
        train_fasta=">P1\nAA\n>P2\nCC\n",
        test_fasta=">P1\nAA\n>P2\nCC\n",
    )
    assert main(["prepare-track-b-embeddings", "--root", str(root)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["train_records"] == 2
    assert summary["gt_records"] == 2
    assert summary["overlap_count"] == 2
    assert summary["overlap_identical"] == 2
    assert summary["overlap_different"] == 0
    assert (root / "data" / "derived" / "track_b" / "provenance.json").is_file()
