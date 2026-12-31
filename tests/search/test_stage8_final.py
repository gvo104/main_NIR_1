"""Full-tree loss and resumable archive checks."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/search/final"))
import archive
from losses import decompose


def test_regret_and_tied_oracle():
    gains = {"root": 0, "a": -7, "b": 4, "c": 15, "d": 15}
    result = decompose(gains, ["root", "a", "b"], "a", 15)
    assert (result["search"], result["selection"], result["total"]) == (11, 11, 22)
    assert result["missed_baseline"]
    assert decompose(gains, list(gains), "b", 15)["selection_minus_search"] == 11
    late = decompose(gains, list(gains), "d", 15)
    assert late["found"] and late["chose"] and late["total"] == 0
    assert late["search"] < result["search"]
    with pytest.raises(ValueError, match="Loss identity"):
        decompose(gains, ["root", "a", "c"], "a", 4)


def test_checkpoint_resume_and_interruption(tmp_path, monkeypatch):
    node = tmp_path / "tree" / "nodes" / "n001"
    node.mkdir(parents=True)
    file = node / "candidate.py"
    file.write_text("pass")
    digest = archive.sha256_file(file)
    row = SimpleNamespace(
        tree_id="tree", region="us", program_sha256=digest, node="n001"
    )
    monkeypatch.setattr(archive, "TREES", tmp_path)
    directory = tmp_path / "programs" / "us" / digest
    weeks = directory / "weeks"
    weeks.mkdir(parents=True)
    logs = directory / "folds" / "0"
    logs.mkdir(parents=True)
    (logs / "stdout_stderr.txt").write_text("Container exited with status 130.")
    archive.atomic_write_json(
        weeks / "0.json", dict(error_type="ContainerExecutionError")
    )
    calls = []

    def executor(*args, checkpoint, artifact_root, **kwargs):
        assert checkpoint and artifact_root == directory
        for i in range(35):
            target = weeks / f"{i}.json"
            if not target.exists():
                calls.append(i)
                archive.atomic_write_json(target, dict(status="PASS"))
        return (
            dict(
                total_weeks=35, program_sha256=digest, folds=[dict(status="PASS")] * 35
            ),
            None,
        )

    monkeypatch.setattr(archive, "evaluate_program", executor)
    for _ in range(2):
        assert len(archive.run_program(row, tmp_path, {"us": None})) == 35
    assert calls == list(range(35)) and (weeks / "0.interrupted").exists()
    file.write_text("changed")
    with pytest.raises(ValueError, match="candidate.py"):
        archive.run_program(row, tmp_path, {"us": None})


def test_queue_tampering(tmp_path):
    files = {}
    for name in ("queue.csv", "nodes.csv"):
        (tmp_path / name).write_text("test")
        files[name] = archive.sha256_file(tmp_path / name)
    archive.atomic_write_json(
        tmp_path / "selection.json", dict(inputs={}, image=archive.IMAGE, files=files)
    )
    archive.check_selection(tmp_path, {})
    with pytest.raises(ValueError, match="Inputs"):
        archive.check_selection(tmp_path, {"new": "digest"})
    (tmp_path / "queue.csv").write_text("other")
    with pytest.raises(ValueError, match="queue"):
        archive.check_selection(tmp_path, {})
