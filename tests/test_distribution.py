"""Public reporting and source-bundle contracts."""

from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from experiments.report import report
from experiments.shared import BASE
from tools.release import PROJECT, pack, verify_links


def test_markdown_is_derived_from_the_audited_rows():
    assert report(BASE / "benchmarks") == (BASE / "docs" / "Benchmarks.md").read_text(
        encoding="utf-8"
    )


def test_report_rejects_edited_measurements(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps({"raw_sha256": {"generation": "0" * 64}}), encoding="utf-8"
    )
    (tmp_path / "generation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw data changed"):
        report(tmp_path)


def test_bundle_has_one_root_and_is_stable(tmp_path):
    files = {
        "README.md": b"[How](docs/a.md)\n",
        "docs/a.md": b"[back](../README.md)\n",
        ".github/workflows/check.yml": b"name: demo\n",
    }
    assert verify_links(files) == 2
    with pytest.raises(ValueError, match="Broken link"):
        verify_links({"README.md": b"[How](missing.md)"})
    target = tmp_path / "test.zip"
    digest = pack(target, files)
    assert sha256(target.read_bytes()).hexdigest() == digest
    assert digest == pack(tmp_path / "again.zip", dict(reversed(list(files.items()))))
    with ZipFile(target) as zf:
        assert zf.namelist() == [f"{PROJECT}/{k}" for k in sorted(files)]
    with pytest.raises(FileExistsError):
        pack(target, files)
