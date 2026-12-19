"""Bounded-batch Hub downloads with immutable revisions and owned caches."""
from __future__ import annotations
import json
from collections import deque
from pathlib import Path
import random
import re
import shutil
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
from adaptive_jigsaw.common import file_hash, fingerprint, read_json, resolve_under, safe_id, sample_key, write_json
from adaptive_jigsaw.data.jigshape import validate_download

OWNER = "adaptive-jigsaw-download-v1"

class HubClient:
    def __init__(self, repo_id: str, retries: int = 3, timeout: int = 90):
        self.repo_id, self.retries, self.timeout = repo_id, retries, timeout

    def _request(self, url: str, headers: dict | None = None):
        request = Request(url, headers={"User-Agent": "adaptive-jigsaw/0.1", **(headers or {})})
        return urlopen(request, timeout=self.timeout)

    def json(self, url: str) -> dict:
        for attempt in range(self.retries):
            try:
                with self._request(url) as response:
                    return json.load(response)
            except (OSError, ValueError):
                if attempt + 1 == self.retries:
                    raise
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("Unreachable retry state")

    def url(self, revision: str, filename: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/resolve/{quote(revision, safe='')}/{quote(filename, safe='/')}"

    def download(self, revision: str, filename: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".partial")
        for attempt in range(self.retries):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with self._request(self.url(revision, filename), headers) as response:
                    append = bool(offset and response.status == 206)
                    if response.status == 206:
                        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected HTTP range response")
                    with partial.open("ab" if append else "wb") as stream:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            stream.write(block)
                    expected = response.headers.get("Content-Length")
                    if expected is not None and partial.stat().st_size != int(expected) + (offset if append else 0):
                        raise ValueError(f"Incomplete download: {filename}")
                    remote_hash = response.headers.get("X-Linked-Etag", "").strip('"')
                    if re.fullmatch(r"[0-9a-fA-F]{64}", remote_hash):
                        if file_hash(partial) != remote_hash.lower():
                            raise ValueError(f"SHA256 mismatch: {filename}")
                if destination.name == "layout.png":
                    from PIL import Image
                    with Image.open(partial) as image:
                        if image.format != "PNG":
                            raise ValueError("Downloaded file is not PNG")
                        image.verify()
                elif not isinstance(read_json(partial), dict):
                    raise ValueError("Downloaded target is not a JSON object")
                partial.replace(destination)
                return
            except (OSError, ValueError):
                if partial.exists():
                    partial.unlink()
                if attempt + 1 == self.retries:
                    raise
                time.sleep(min(2 ** attempt, 8))

def build_manifest(config: dict) -> dict:
    data = config["data"]
    client = HubClient(data["repo_id"], data["download_retries"], data["download_timeout_seconds"])
    requested = str(data.get("revision", "main"))
    revision = requested if re.fullmatch(r"[0-9a-fA-F]{40}", requested) else client.json(
        f"https://huggingface.co/api/datasets/{data['repo_id']}/revision/{quote(requested, safe='')}")["sha"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Hub returned an invalid immutable revision")
    index = client.json(client.url(revision, "split_index.json"))
    splits = index.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("Unsupported split_index.json: expected splits mapping")
    if all(isinstance(splits.get(s), list) for s in ("train", "validation")):
        if set(splits["train"]) & set(splits["validation"]):
            raise ValueError("Source image IDs overlap between official splits")
    selected_ids = set(data.get("sample_ids") or [])
    for ident in selected_ids:
        safe_id(ident)
    groups = {}
    seed = config.get("experiment", {}).get("seed", 42)
    for split in data["splits"]:
        ids = splits.get(split)
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid or duplicate IDs in split: {split}")
        ids = sorted(safe_id(ident) for ident in ids)
        if selected_ids:
            ids = [ident for ident in ids if ident in selected_ids]
        if data.get("sampling", "first") == "random":
            # One random permutation per split; smaller grid quotas are nested subsets.
            random.Random(f"{seed}:{split}").shuffle(ids)
        for grid in data["grids"]:
            quotas = data.get("counts_per_grid")
            quota = quotas.get(str(grid), quotas.get(grid))[split] if quotas is not None else len(ids)
            if data.get("limit_per_group") is not None:
                quota = min(quota, data["limit_per_group"])
            if quota > len(ids):
                raise ValueError(f"Requested {quota} samples for {split}/{grid}, only {len(ids)} available")
            groups[(grid, split)] = [{"puzzle_id": ident, "split": split, "grid_size": grid} for ident in ids[:quota]]
    if data.get("schedule", "grouped") == "round_robin":
        size_queues = {}
        for grid in data["grids"]:
            split_queues = [deque(groups[(grid, split)]) for split in data["splits"]]
            merged = deque()
            while any(split_queues):
                for queue in split_queues:
                    if queue:
                        merged.append(queue.popleft())
            size_queues[grid] = merged
        samples = []
        while any(size_queues.values()):
            for grid in data["grids"]:
                if size_queues[grid]:
                    samples.append(size_queues[grid].popleft())
    else:
        samples = [sample for split in data["splits"] for grid in data["grids"]
                   for sample in groups[(grid, split)]]
    if not samples:
        raise ValueError("Selection contains no samples")
    if selected_ids - {s["puzzle_id"] for s in samples}:
        raise ValueError("Requested IDs not found in selected splits/limits")
    return {"schema_version": 1, "repo_id": data["repo_id"], "revision": revision,
            "split_index_sha256": fingerprint(index), "samples": samples,
            "sampling": {"mode": data.get("sampling", "first"), "seed": seed,
                         "counts_per_grid": data.get("counts_per_grid"), "schedule": data.get("schedule", "grouped")}}

def download_sample(manifest: dict, sample: dict, raw_root: Path, config: dict) -> dict:
    directory = resolve_under(raw_root, sample_key(sample))
    owner_path = directory / ".download_owner.json"
    owner = {"owner": OWNER, "repo_id": manifest["repo_id"], "revision": manifest["revision"],
             "sample_key": sample_key(sample)}
    if directory.exists() and any(directory.iterdir()):
        if not owner_path.exists() or read_json(owner_path) != owner:
            raise ValueError(f"Unowned or different-revision input: {directory}")
    write_json(owner_path, owner)
    ledger_path = directory / "checksums.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {}
    client = HubClient(manifest["repo_id"], config["download_retries"], config["download_timeout_seconds"])
    for name in ("layout.png", "ground_truth.json"):
        path = directory / name
        if path.exists() and ledger.get(name) == file_hash(path):
            validate_download(path)
            continue
        client.download(manifest["revision"], f"{sample_key(sample)}/{name}", path)
        ledger[name] = file_hash(path)
        write_json(ledger_path, ledger)
    return ledger

def cleanup_sample(raw_root: Path, sample: dict, manifest: dict) -> None:
    target = resolve_under(raw_root, sample_key(sample))
    marker = target / ".download_owner.json"
    expected = {"owner": OWNER, "repo_id": manifest["repo_id"], "revision": manifest["revision"],
                "sample_key": sample_key(sample)}
    if not marker.exists() or read_json(marker) != expected:
        raise ValueError(f"Cache ownership check failed: {target}")
    if target.is_symlink() or not target.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError("Cache target escapes designated raw directory")
    allowed = {".download_owner.json", "checksums.json", "layout.png", "ground_truth.json",
               "layout.png.partial", "ground_truth.json.partial"}
    if any(p.is_dir() or p.name not in allowed for p in target.iterdir()):
        raise ValueError("Cache contains unexpected files; refusing cleanup")
    shutil.rmtree(target)
