"""Build and verify the public source bundle. Uses only the standard library."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
PROJECT = "ooda-topology-lab"
FOLDERS = {
    ".github",
    "benchmarks",
    "data",
    "docs",
    "examples",
    "experiments",
    "ns3",
    "ooda_topology",
    "results",
    "studio",
    "tests",
    "tools",
    "topolab",
}
ROOT_FILES = {
    ".gitattributes",
    ".gitignore",
    "Explorer.html",
    "Workbench.html",
    "README.md",
    "README.en.md",
    "ResearchSnapshot.md",
    "lab.py",
    "repair.py",
    "router.py",
    "showcase.py",
    "verify.py",
    "requirements.txt",
    "requirements-dev.txt",
    "pytest.ini",
}
SUFFIXES = {
    ".py",
    ".yml",
    ".yaml",
    ".json",
    ".parquet",
    ".csv",
    ".md",
    ".svg",
    ".cc",
    ".png",
    ".html",
    ".template",
    ".cjs",
    ".js",
    ".css",
    ".txt",
}
IGNORE = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules"}


def payload(root=ROOT):
    entries = {name: root / name for name in ROOT_FILES}
    for folder in sorted(FOLDERS):
        parent = root / folder
        if not parent.is_dir() or parent.is_symlink():
            raise ValueError(f"Missing or linked folder: {folder}")
        for p in parent.rglob("*"):
            rel = p.relative_to(root)
            if IGNORE.intersection(rel.parts):
                continue
            if p.is_symlink():
                raise ValueError(f"Linked file in release: {rel}")
            if p.is_dir():
                continue
            if p.suffix not in SUFFIXES or any(
                x.startswith(".") for x in rel.parts[1:]
            ):
                raise ValueError(f"Review unrecognized release file: {rel}")
            entries[rel.as_posix()] = p
    for k, p in entries.items():
        if (
            not p.is_file()
            or p.is_symlink()
            or not p.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Missing or linked source: {k}")
    return {k: entries[k].read_bytes() for k in sorted(entries)}


def checksums(files):
    return "".join(
        f"{sha256(body).hexdigest()}  {name}\n" for name, body in files.items()
    ).encode()


def verify_links(files):
    count = 0
    paths = set(files) | {MANIFEST}
    for k, body in files.items():
        if not k.endswith(".md"):
            continue
        value = re.sub(r"(?ms)^\x60{3}.*?^\x60{3}.*?$", "", body.decode("utf-8"))
        for target in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", value):
            link = urlsplit(target)
            if link.scheme or link.netloc or not link.path:
                continue
            path = ((ROOT / k).parent / unquote(link.path)).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f"Link outside release: {k} -> {target}")
            name = path.relative_to(ROOT).as_posix()
            if (
                name != "."
                and name not in paths
                and not any(p.startswith(name + "/") for p in paths)
            ):
                raise ValueError(f"Broken link: {k} -> {target}")
            count += 1
    return count


def pack(destination, files):
    destination.parent.mkdir(parents=True, exist_ok=True)
    sidecar = destination.with_suffix(destination.suffix + ".sha256")
    if destination.exists() or sidecar.exists():
        raise FileExistsError("Choose a new archive name")
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, body in sorted(files.items()):
            item = ZipInfo(f"{PROJECT}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(destination) as archive:
        if len(archive.infolist()) != len(files):
            raise ValueError("Archive contains unexpected entries")
        for name, body in files.items():
            if archive.read(f"{PROJECT}/{name}") != body:
                raise ValueError(f"Round trip failed: {name}")
    digest = sha256(destination.read_bytes()).hexdigest()
    with sidecar.open("x", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest}  {destination.name}\n")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--refresh", action="store_true", help="regenerate SHA256SUMS after edits"
    )
    actions.add_argument(
        "--zip", type=Path, help="verify and write a new .zip bundle and sidecar"
    )
    args = parser.parse_args()
    files = payload()
    links = verify_links(files)
    manifest = checksums(files)
    if args.refresh:
        (ROOT / MANIFEST).write_bytes(manifest)
    if (ROOT / MANIFEST).read_bytes() != manifest:
        raise ValueError("Release differs from SHA256SUMS")
    files[MANIFEST] = manifest
    print(
        f"Verified {len(files)} files including the manifest, {links} local Markdown links"
    )
    if args.zip:
        if args.zip.suffix.lower() != ".zip":
            raise ValueError("Specify a .zip output file")
        print(pack(args.zip, files), args.zip)


if __name__ == "__main__":
    main()
