"""Explicit upstream initialization; never downloads or runs on import."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from adaptive_jigsaw.common import file_hash, read_json, write_json
from adaptive_jigsaw.config import ROOT

URL = "https://github.com/Kawaboongawa/Zolver.git"
RECORD = ROOT / "third_party/UPSTREAM.json"

def _git(directory: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True, encoding="utf-8").strip()

def source_hashes(directory: Path) -> dict:
    files = sorted(directory.rglob("*.py"))
    license_path = directory / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError("Zolver LICENSE is missing")
    files.append(license_path)
    return {p.relative_to(directory).as_posix(): file_hash(p) for p in files}

def initialize(directory: Path, ref: str) -> dict:
    """Only the explicit setup command invokes Git/network operations."""
    if not directory.exists() or not any(directory.iterdir()):
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", URL, str(directory)], check=True)
    elif not (directory / ".git").exists():
        raise ValueError("Refusing to replace a nonempty non-Git source directory")
    else:
        if _git(directory, "remote", "get-url", "origin").rstrip("/") != URL:
            raise ValueError("Existing upstream origin does not match configured official repository")
        if _git(directory, "status", "--porcelain"):
            raise ValueError("Upstream has local changes; initialization will not overwrite them")
        subprocess.run(["git", "-C", str(directory), "fetch", "origin", ref], check=True)
    subprocess.run(["git", "-C", str(directory), "checkout", "--detach", ref], check=True)
    if not (directory / "Puzzle/Puzzle.py").is_file():
        raise FileNotFoundError("The selected revision does not contain the expected Zolver interface")
    record = {"schema_version": 1, "repository": URL, "requested_ref": ref,
              "commit": _git(directory, "rev-parse", "HEAD"), "source_hashes": source_hashes(directory),
              "initialized_at_utc": datetime.now(timezone.utc).isoformat(), "source_patches": []}
    write_json(RECORD, record)
    return record

def verify(directory: Path, expected_commit: str | None = None) -> dict:
    record = read_json(RECORD)
    if not record.get("commit") or not record.get("source_hashes"):
        raise RuntimeError("Zolver is not initialized. Explicitly run scripts/setup_zolver.py first.")
    if expected_commit and expected_commit != record["commit"]:
        raise ValueError("Configured Zolver commit differs from the installed version record")
    if not (directory / "Puzzle/Puzzle.py").is_file():
        raise FileNotFoundError(f"Zolver source is absent: {directory}")
    if _git(directory, "rev-parse", "HEAD") != record["commit"]:
        raise ValueError("Zolver HEAD differs from the locked revision")
    if source_hashes(directory) != record["source_hashes"]:
        raise ValueError("Zolver source differs from its locked checksums")
    return record
