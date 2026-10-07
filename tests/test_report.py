"""Release guards prevent unverified evidence from becoming a freeze claim."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from frame.report import update_readme_result, validate_evidence


def test_readme_cannot_publish_before_bundle_exists(tmp_path: Path):
    """A failed release must leave the earlier publication byte-for-byte intact."""
    body = "<!-- MODEL1_RESULT_START -->\nold\n<!-- MODEL1_RESULT_END -->"
    (tmp_path / "README.md").write_text(body)
    with pytest.raises(FileNotFoundError):
        update_readme_result(tmp_path, tmp_path / "missing", {})
    assert (tmp_path / "README.md").read_text() == body


def test_evidence_corruption_is_rejected(tmp_path: Path):
    """Results are verified before any source or archive is trusted."""
    (tmp_path / "results.json").write_text('{"code_sha256":"x"}')
    (tmp_path / "evidence_manifest.json").write_text(json.dumps({"final_results_sha256": "bad"}))
    with ZipFile(tmp_path / "model1-evidence.zip", "w"):
        pass
    with pytest.raises(ValueError, match="results changed"):
        validate_evidence(tmp_path, tmp_path)


def test_model2_files_do_not_change_model1_hash(tmp_path: Path, monkeypatch):
    """An independent security engine cannot invalidate a strategic freeze."""
    import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    for name in ("run.py", "pyproject.toml", "requirements.lock", "AGENTS.md"):
        (tmp_path / name).write_text("fixture")
    for directory, names in (("src/frame", run.MODEL1_MODULES), ("tests", run.MODEL1_TESTS)):
        (tmp_path / directory).mkdir(parents=True)
        for name in names:
            (tmp_path / directory / name).write_text("fixture")
    before = run.code_hash()
    (tmp_path / "src/frame/security.py").write_text("independent work")
    assert run.code_hash() == before
