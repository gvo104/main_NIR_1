import csv
import gzip

import pytest

from nir_stage2.tree import atomic_write_json, read_json, sha256_file
from nir_stage4 import held_out
from nir_stage4.summary import aggregate, per_tree, score_group


def test_frozen_selection_reuses_programs_only_within_region():
    queue = held_out.selection()
    roots = [p for p in queue if p["persistence"]]
    assert len(queue) == 200
    assert {p["region"] for p in roots} == set(held_out.REGIONS)
    assert len({p["program_sha256"] for p in roots}) == 1
    assert len({(p["region"], p["program_sha256"]) for p in queue}) == 200


def test_rejects_modified_choice_even_with_updated_archive_hash(tmp_path, monkeypatch):
    manifest = read_json(held_out.SERIES / "choices_manifest.json")
    path = tmp_path / "choices.csv.gz"
    with gzip.open(held_out.CHOICES, "rt") as source, gzip.open(path, "wt") as dest:
        rows = csv.DictReader(source)
        writer = csv.DictWriter(dest, fieldnames=rows.fieldnames)
        writer.writeheader()
        row = next(rows)
        row["program_sha256"] = "0" * 64
        writer.writerow(row)
        writer.writerows(rows)
    manifest["sha256"] = sha256_file(path)
    atomic_write_json(tmp_path / "choices_manifest.json", manifest)
    (tmp_path / "sources.json").symlink_to(held_out.SERIES / "sources.json")
    monkeypatch.setattr(held_out, "CHOICES", path)
    monkeypatch.setattr(held_out, "SERIES", tmp_path)
    with pytest.raises(ValueError, match="Choice mismatch"):
        held_out.selection()


def test_failed_choices_are_retained_without_imputing_program_mae():
    result = score_group(
        [(7, 8), (7, 8), (6, None)],
        dict(persistence=10, ridge=9),
        dict(baseline=10, improvement_pct=100 / 3),
    )
    assert result["test_mae"] == 8 and result["validation_paired_mae"] == 7
    assert result["success_rate"] == pytest.approx(2 / 3)
    assert result["fallback_mae"] == pytest.approx(26 / 3)
    missing = score_group(
        [(6, None)],
        dict(persistence=10, ridge=9),
        dict(baseline=10, improvement_pct=40),
    )
    assert missing["test_mae"] is None and missing["beats_ridge"] is None
    assert missing["fallback_mae"] == 10


def test_same_season_reproduces_published_validation_weights():
    # Use the known validation errors as a synthetic second season. This tests
    # the complete selection join, including repeated choices and tree weights.
    models = {
        (r["region"], r["program_sha256"]): {"test_mae": float(r["validation_mae"])}
        for r in held_out.choices()
    }
    for region in held_out.REGIONS:
        models.setdefault((region, sha256_file(held_out.BASELINE)), {"test_mae": None})
    with (held_out.SERIES / "tree_summary.csv").open() as stream:
        refs = {
            r["region"]: dict(persistence=float(r["baseline"]), ridge=float(r["ridge"]))
            for r in csv.DictReader(stream)
        }
    trees = per_tree(models, refs)
    overall = aggregate(aggregate(trees, regional=True), regional=False)
    with (held_out.SERIES / "overall.csv").open() as stream:
        expected = {(r["policy"], int(r["budget"])): r for r in csv.DictReader(stream)}
    assert len(overall) == 21
    for row in overall:
        ref = expected[row["policy"], row["budget"]]
        assert row["test_improvement_pct"] == pytest.approx(
            float(ref["improvement_pct"])
        )
        assert row["beats_ridge"] == pytest.approx(float(ref["beats_ridge"]))
        assert row["success_rate"] == 1
