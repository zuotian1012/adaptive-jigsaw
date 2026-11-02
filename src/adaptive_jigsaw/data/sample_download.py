"""Download only files explicitly listed in a pinned Hugging Face manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]


def verify_file(data: bytes, entry: dict) -> None:
    if len(data) != entry["size"]:
        raise ValueError(f"Size mismatch: {entry['path']}")
    if "sha256" in entry:
        digest = hashlib.sha256(data).hexdigest()
        expected = entry["sha256"]
    else:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        expected = entry["git_blob_sha1"]
    if digest != expected:
        raise ValueError(f"Checksum mismatch: {entry['path']}")


def local_path(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe manifest path: {relative}")
    target = (root / Path(*path.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes download directory: {relative}")
    return target


def download(manifest: dict, destination: Path) -> dict:
    revision = manifest["revision"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Manifest requires an immutable 40-character revision")
    entries = manifest["files"]
    targets = [local_path(destination, entry["path"]) for entry in entries]
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate destination paths")
    # Validate all existing data before downloading; never replace a mismatched file.
    for entry, target in zip(entries, targets):
        if target.exists():
            verify_file(target.read_bytes(), entry)
    records = []
    for entry, target in zip(entries, targets):
        reused = target.exists()
        if reused:
            data = target.read_bytes()
        else:
            url = f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/{revision}/{entry['path']}"
            for attempt in range(3):
                try:
                    with urlopen(Request(url, headers={"User-Agent": "adaptive-jigsaw/0.1"}), timeout=60) as response:
                        data = response.read(entry["size"] + 1)
                    verify_file(data, entry)
                    break
                except (OSError, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents overwriting files created concurrently.
            with target.open("xb") as output:
                output.write(data)
        records.append({"path": entry["path"], "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(), "reused": reused})
        print(f"{'verified' if reused else 'downloaded'} {entry['path']}", flush=True)
    return {"repo_id": manifest["repo_id"], "revision": revision, "files": records}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/jigshape_sample.json")
    parser.add_argument("--destination", type=Path, default=ROOT / "data/raw/JigShape")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    receipt = download(manifest, args.destination)
    receipt_path = args.destination / "download_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(receipt_path)
    return 0
