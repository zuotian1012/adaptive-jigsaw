"""Streaming, fixed-orientation JigShape observations. No raw image/answer disk cache."""
from __future__ import annotations

from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import quote

import numpy as np
from PIL import Image, UnidentifiedImageError
import requests

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from adaptive_jigsaw.features.reliable_seam import extract
from adaptive_jigsaw.common import safe_id
from work.cnn_fusion_v2.features import patches

REPO = "ShawnLi02/JigShape-Train"
REVISION = "636aee0513ce75488f455555d1ad8f595c5c5044"
GRIDS = (4, 8, 12, 16)
_sessions = threading.local()
_within_process = threading.BoundedSemaphore(4)
_target_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jigshape-labels")
_slot_directory = ROOT / "runs" / "raw-slots"


@contextmanager
def raw_slot():
    """Four process-wide Windows byte locks. An interrupted owner releases on exit."""
    if os.name != "nt":
        # The mini trainer and evaluator request one sample at a time.
        with _within_process:
            yield None
        return
    import errno
    import msvcrt
    _slot_directory.mkdir(parents=True, exist_ok=True)
    # Avoid opening 4 file handles per waiting thread repeatedly. A separate handle
    # per lease matters: sharing one would make unlock/seek race within a process.
    with _within_process:
        start = (os.getpid() + threading.get_native_id()) % 4
        while True:
            for offset in range(4):
                slot = (start + offset) % 4
                fp = (_slot_directory / f"{slot}.lock").open("a+b", buffering=0)
                fp.seek(0)
                try:
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    fp.close()
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    continue
                try:
                    yield slot
                finally:
                    # Closing the handle also unlocks on abrupt process termination.
                    fp.close()
                return
            time.sleep(0.12)


class FetchError(RuntimeError):
    """Transfer/HTTP failure. Caller should leave sample pending for retry."""


class InvalidInputError(ValueError):
    """Content or identity of the downloaded object is inconsistent."""


class ExtractionError(ValueError):
    """The frontend could not form a valid set of puzzle pieces and edges."""


def iter_specs(role, manifest=None):
    """Generate deterministic manifest entries; a source's four grids stay together."""
    if manifest is None:
        manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    if role not in manifest["splits"]:
        raise KeyError(role)
    split = "train" if role == "train" else "validation"
    for source in manifest["splits"][role]:
        for grid in manifest["grids"]:
            yield {"split": split, "grid": grid, "source": source}


def _session():
    if not hasattr(_sessions, "http"):
        _sessions.http = requests.Session()
        _sessions.http.headers.update({"User-Agent": "AutoJigsaw/1.0"})
    return _sessions.http


def _fetch(filename: str, *, limit: int) -> bytes:
    # No huggingface_hub snapshot/xet cache. Only individual bytes for this sample.
    endpoints = os.environ.get("AUTOJIGSAW_ENDPOINTS", "https://huggingface.co,https://hf-mirror.com").split(",")
    endpoints = [host.strip().rstrip("/") for host in endpoints if host.strip()]
    if not endpoints:
        raise ValueError("At least one data endpoint is required")
    errors = []
    for attempt in range(3):
        host = endpoints[attempt % len(endpoints)]
        # Git JSON blobs support /raw (no resolve-cache redirect). Large PNGs
        # are LFS objects and need /resolve. Retry JSON via /resolve if needed.
        action = "raw" if filename.endswith(".json") and attempt != 1 else "resolve"
        url = f"{host}/datasets/{REPO}/{action}/{REVISION}/{quote(filename, safe='/')}"
        query = {"retry": str(time.time_ns())} if attempt else None
        try:
            timeout = (6, 12 if filename.endswith(".json") else 25)
            with _session().get(url, stream=True, timeout=timeout, params=query) as response:
                response.raise_for_status()
                size = response.headers.get("Content-Length")
                if size and int(size) > limit:
                    raise InvalidInputError(f"{filename}: exceeds {limit} bytes")
                payload = bytearray()
                for block in response.iter_content(262144):
                    payload.extend(block)
                    if len(payload) > limit:
                        raise InvalidInputError(f"{filename}: exceeds {limit} bytes")
                if size and not response.headers.get("Content-Encoding") and int(size) != len(payload):
                    raise requests.ConnectionError(f"truncated payload ({len(payload)} of {size})")
                if not payload:
                    raise requests.ConnectionError("empty body")
                return bytes(payload)
        except requests.RequestException as exc:
            errors.append(f"{host}: {type(exc).__name__} {str(exc).split('?')[0][:200]}")
    raise FetchError(f"{filename}: " + " | ".join(errors))


def _candidate_data(geometry):
    """Original candidate order and first-depth RGB MAE, computed in bounded chunks."""
    kinds = geometry["kinds"]
    strips = geometry["strips"]
    n = len(kinds)
    diagonal = np.eye(n, dtype=bool)
    identities, colors = [], []
    for side in (1, 2):
        opposite = (side + 2) % 4
        left, right = np.where((kinds[:, side, None] + kinds[None, :, opposite] == 1) & ~diagonal)
        identities.append(np.column_stack((left, np.full_like(left, side), right, np.full_like(right, opposite))))
        col = np.empty((len(left), 3), dtype=np.float32)
        for start in range(0, len(left), 1024):
            batch = slice(start, start + 1024)
            x = strips[left[batch], side, 0, 3:-3, :]
            y = strips[right[batch], opposite, 0, -4:2:-1, :]
            col[batch] = np.abs(x - y).mean(axis=1)
        colors.append(col)
    return np.concatenate(colors), np.concatenate(identities)


def extract_layout(layout, grid: int):
    """Infer observation from PNG/path/seekable stream only. No training labels are read."""
    if grid not in GRIDS:
        raise ValueError(f"Unsupported grid: {grid}")
    try:
        geom = extract(layout, grid)
        geom["x"], geom["identities"] = _candidate_data(geom)
        observation = patches(layout, geom)
        if not np.isfinite(observation["shape"]).all() or not np.isfinite(observation["color"]).all():
            raise ValueError("non-finite candidate score")
    except (ValueError, IndexError, FloatingPointError) as exc:
        raise ExtractionError(str(exc)) from exc
    return observation, geom


def _positions(target, spec):
    grid = spec["grid"]
    try:
        obj = json.loads(target)
        n = grid * grid
        if obj["instance_id"] != spec["source"] or obj["grid_size"] != grid or obj["n_pieces"] != n:
            raise ValueError("source/grid/size mismatch")
        mapping = obj["id_to_position"]
        if set(mapping) != {str(i) for i in range(n)}:
            raise ValueError("piece identity mismatch")
        coords = [mapping[str(i)] for i in range(n)]
        if not all(isinstance(rc, list) and len(rc) == 2 and
                   all(type(v) is int and 0 <= v < grid for v in rc) for rc in coords):
            raise ValueError("row/column type or bounds")
        if len({tuple(rc) for rc in coords}) != n:
            raise ValueError("non-bijective target layout")
        return np.asarray(coords, dtype=np.int64)
    except (ValueError, TypeError, KeyError) as exc:
        raise InvalidInputError(f"{spec}: invalid ground_truth ({exc})") from exc


def build_sample(spec: dict, *, return_geometry: bool = False):
    """Return observation plus training labels. Raw bytes live only for this call."""
    grid, split, source = spec["grid"], spec["split"], safe_id(spec["source"])
    if grid not in GRIDS or split not in ("train", "validation"):
        raise ValueError(f"unsupported spec {spec}")
    prefix = f"{split}/grid_{grid}x{grid}/{source}"
    with raw_slot():
        start = time.monotonic()
        label_future = _target_pool.submit(_fetch, prefix + "/ground_truth.json", limit=2 * 1024 * 1024)
        try:
            image = _fetch(prefix + "/layout.png", limit=64 * 1024 * 1024)
        finally:
            # A failed image transfer must not leave an orphaned label request.
            target = label_future.result()
        positions = _positions(target, spec)
        elapsed = time.monotonic() - start
        input_hash = sha256(image).hexdigest()
        try:
            with closing(BytesIO(image)) as buffer:
                with Image.open(buffer) as png:
                    if png.format != "PNG":
                        raise InvalidInputError(f"{spec}: input is not PNG")
                    png.verify()
                buffer.seek(0)
                sample, geometry = extract_layout(buffer, grid)
        except ExtractionError as exc:
            exc.layout_sha256 = input_hash
            exc.target_sha256 = sha256(target).hexdigest()
            raise
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidInputError(f"{spec}: bad PNG ({exc})") from exc
        del image, buffer

    a, b = sample["a"], sample["b"]
    offsets = np.asarray([[-1, 0], [0, 1], [1, 0], [0, -1]])
    true_edges = ((positions[b // 4] - positions[a // 4]) == offsets[a % 4]).all(axis=1)
    sample.update(positions=positions, input_sha256=np.array(input_hash),
                  target_sha256=np.array(sha256(target).hexdigest()),
                  candidate_recall=np.array(true_edges.sum() / (2 * grid * (grid - 1))),
                  download_seconds=np.array(elapsed))
    return (sample, geometry) if return_geometry else sample
