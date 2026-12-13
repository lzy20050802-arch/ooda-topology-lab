"""Shared deterministic artifact utilities for property-discovery stages."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file using bounded memory."""

    resolved = Path(path)
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(payload: object) -> bytes:
    """Serialize a JSON-compatible object deterministically."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_payload(payload: object) -> str:
    """Return a stable SHA-256 digest for a JSON-compatible payload."""

    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def atomic_write_text(text: str, destination: str | Path) -> Path:
    """Write UTF-8 text atomically and flush it to disk."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(payload: Mapping[str, object], destination: str | Path) -> Path:
    """Write a sorted, human-readable JSON object atomically."""

    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return atomic_write_text(text, destination)


def atomic_write_csv(
    frame: pd.DataFrame,
    destination: str | Path,
    *,
    columns: Sequence[str] | None = None,
) -> Path:
    """Write a deterministic UTF-8-BOM CSV atomically."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_columns = list(frame.columns if columns is None else columns)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=resolved_columns)
            writer.writeheader()
            for row in frame.reindex(columns=resolved_columns).to_dict("records"):
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return path


def atomic_write_parquet(frame: pd.DataFrame, destination: str | Path) -> Path:
    """Write a Parquet table atomically through pandas/PyArrow."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".parquet.tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def load_json_object(path: str | Path) -> dict[str, object]:
    """Load and validate a JSON object."""

    resolved = Path(path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {resolved}")
    return payload


def _artifact_records(payload: Mapping[str, object]) -> list[tuple[Path, str]]:
    raw = payload.get("artifacts")
    records: list[tuple[Path, str]] = []
    if isinstance(raw, dict):
        for path, digest in raw.items():
            records.append((Path(str(path)), str(digest)))
        return records
    if isinstance(raw, list):
        for record in raw:
            if not isinstance(record, dict):
                continue
            path = (
                record.get("path")
                or record.get("relative_path")
                or record.get("file")
                or record.get("filepath")
                or record.get("artifact_path")
            )
            digest = record.get("sha256") or record.get("hash") or record.get("checksum")
            if path and digest:
                records.append((Path(str(path)), str(digest)))
    return records


def validate_artifact_manifest(
    manifest_path: str | Path,
    *,
    project_root: str | Path | None = None,
    required_artifact_count: int | None = None,
) -> dict[str, object]:
    """Verify every artifact registered in a JSON manifest."""

    path = Path(manifest_path)
    payload = load_json_object(path)
    root = None if project_root is None else Path(project_root).resolve()
    records = _artifact_records(payload)
    declared = payload.get("artifact_count")
    if required_artifact_count is not None and int(declared) != required_artifact_count:
        raise RuntimeError(
            f"Manifest artifact_count changed: {declared} != {required_artifact_count}."
        )
    if declared is not None and int(declared) != len(records):
        raise RuntimeError(
            f"Manifest record count {len(records)} does not match artifact_count {declared}."
        )
    if not records:
        raise RuntimeError(f"Manifest has no verifiable artifact records: {path}")

    failures: list[str] = []
    normalized: list[dict[str, str]] = []
    for artifact_path, expected in records:
        resolved = artifact_path
        if not resolved.is_absolute():
            if root is None:
                resolved = path.parent / resolved
            else:
                resolved = root / resolved
        resolved = resolved.resolve()
        if not resolved.is_file():
            failures.append(f"missing:{resolved}")
            continue
        actual = sha256_file(resolved)
        if actual.lower() != expected.lower():
            failures.append(f"hash:{resolved}")
            continue
        normalized.append({"path": str(resolved), "sha256": actual})
    if failures:
        raise RuntimeError("Manifest validation failed: " + ", ".join(failures[:5]))
    return {
        "manifest_path": str(path.resolve()),
        "manifest_sha256": sha256_file(path),
        "artifact_count": len(normalized),
        "artifacts": normalized,
        "payload": payload,
    }


def normalize_topology_id(value: object) -> str:
    """Normalize textual or raw 32-byte topology identities to hex."""

    if isinstance(value, (bytes, bytearray, memoryview)):
        resolved = bytes(value).hex()
    else:
        resolved = str(value)
    if len(resolved) != 64:
        raise ValueError("topology_id must normalize to a complete SHA-256 digest.")
    int(resolved, 16)
    return resolved.lower()


def stable_frame_records(
    frame: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return JSON-compatible deterministic records with missing values normalized."""

    selected = frame if columns is None else frame.loc[:, list(columns)]
    records: list[dict[str, Any]] = []
    for raw in selected.to_dict("records"):
        row: dict[str, Any] = {}
        for key, value in raw.items():
            if pd.isna(value):
                row[str(key)] = None
            elif hasattr(value, "item"):
                row[str(key)] = value.item()
            else:
                row[str(key)] = value
        records.append(row)
    return records


__all__ = [
    "atomic_write_csv",
    "atomic_write_json",
    "atomic_write_parquet",
    "atomic_write_text",
    "canonical_json_bytes",
    "load_json_object",
    "normalize_topology_id",
    "sha256_file",
    "sha256_payload",
    "stable_frame_records",
    "validate_artifact_manifest",
]
