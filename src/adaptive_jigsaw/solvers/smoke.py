"""Isolated upstream smoke run; extraction indices are NOT dataset piece IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import distributions
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "third_party" / "Zolver"
COMMIT = "c1bfa2f3a2cf75a38a1fbc7480d41d518884e658"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def worker(image_path: Path, run_dir: Path, prepared_path: Path | None = None,
           extract_only: bool = False, no_rotation: bool = False,
           alignment: str = "endpoints", extract_workers: int | None = None,
           compact_pixels: bool = False, edge_extraction: str = "upstream") -> int:
    """Run upstream with an explicit orientation policy and observe outputs."""
    os.environ["ZOLVER_TEMP_DIR"] = str(run_dir / "temp")
    os.environ["MPLBACKEND"] = "Agg"
    # Keep JIT artifacts outside the third-party checkout.
    os.environ["NUMBA_CACHE_DIR"] = str(run_dir / "numba_cache")
    (run_dir / "temp").mkdir()
    sys.path.insert(0, str(UPSTREAM))
    started = time.perf_counter()
    stage = "import"
    timings = {}
    try:
        if alignment not in ("endpoints", "mask-grid", "mask-grid-v2") or (alignment in ("mask-grid", "mask-grid-v2") and not no_rotation):
            raise ValueError("mask-grid alignment requires --no-rotation")
        import cv2
        import numpy as np
        from Puzzle.Puzzle import Puzzle
        from Puzzle import Distance
        if edge_extraction != "upstream":
            if edge_extraction != "mask-frame-v1" or not no_rotation or alignment != "mask-grid-v2":
                raise ValueError("mask-frame-v1 requires fixed orientation and mask-grid-v2")
            from Img import filters
            from adaptive_jigsaw.solvers.frame_edges import frame_corner_signature
            filters.my_find_corner_signature = frame_corner_signature
        if compact_pixels:
            from Img import filters
            from adaptive_jigsaw.solvers.storage import compact_piece_factory
            filters.PuzzlePiece = compact_piece_factory(filters.PuzzlePiece)
        if extract_workers is not None:
            if extract_workers < 1:
                raise ValueError("extract_workers must be positive")
            from Img import filters
            # Resource limit only; starmap preserves contour order and scoring.
            filters.cpu_count = lambda: extract_workers
        from adaptive_jigsaw.solvers.zolver import snapshot_edges

        timings["import"] = time.perf_counter() - started
        scoring_identity = {name: all(method.__globals__[name] is getattr(Distance, name)
                                     for method in (Puzzle.compute_diffs, Puzzle.add_to_diffs))
                            for name in ("generated_edge_compute", "real_edge_compute")}
        if not all(scoring_identity.values()):
            raise ValueError("Upstream scoring references have been replaced")
        metadata, input_labels = None, None
        if prepared_path is not None:
            stage = "validate_input"
            from adaptive_jigsaw.data.prepare import load_prepared
            metadata, input_labels = load_prepared(prepared_path)
        stage = "extract"
        tick = time.perf_counter()
        puzzle = Puzzle(str(image_path), green_screen=False,
                        **({"allow_rotation": False} if no_rotation else {}))
        timings["extract"] = time.perf_counter() - tick
        indices = {piece: i for i, piece in enumerate(puzzle.pieces_)}
        initial_directions = {piece: [e.direction.name for e in piece.edges_]
                              for piece in puzzle.pieces_}
        initial_edges = {piece: snapshot_edges(piece) for piece in puzzle.pieces_}
        if no_rotation:
            from adaptive_jigsaw.solvers.translation import snapshot_piece, verify_translation
            initial_geometry = {p: snapshot_piece(p) for p in puzzle.pieces_}
        undefined_edges = sum(e.type.name == "UNDEFINED" for p in puzzle.pieces_ for e in p.edges_)
        object_ids = {}
        if metadata is not None:
            stage = "identity_mapping"
            tick = time.perf_counter()
            from adaptive_jigsaw.solvers.identity import match_pixels
            from adaptive_jigsaw.data.prepare import draw_overlay
            from PIL import Image
            pixel_sets = [np.asarray(list(p.pixels), dtype=np.int64) for p in puzzle.pieces_]
            matches = match_pixels(pixel_sets, input_labels, metadata["pieces"])
            for match, piece in zip(matches, puzzle.pieces_):
                match["observed_edge_types"] = [e.type.name for e in piece.edges_]
            object_ids = {p: match["piece_id"] for p, match in zip(puzzle.pieces_, matches)}
            extracted_labels = np.zeros_like(input_labels)
            mask_values = {p["piece_id"]: p["mask_value"] for p in metadata["pieces"]}
            for coords, match in zip(pixel_sets, matches):
                if np.any(extracted_labels[coords[:, 0], coords[:, 1]]):
                    raise ValueError("Extracted piece masks overlap")
                extracted_labels[coords[:, 0], coords[:, 1]] = mask_values[match["piece_id"]]
            with Image.open(image_path) as im:
                draw_overlay(np.array(im), extracted_labels, metadata["pieces"]).save(run_dir / "extracted_ids.png")
            write_json(run_dir / "identity_mapping.json", {
                "schema_version": 1, "puzzle_id": metadata["puzzle_id"],
                "prepared_sha256": hashlib.sha256(prepared_path.read_bytes()).hexdigest(),
                "method": "pixel-mask IoU before any solver rotation/translation",
                "minimum_iou": 0.95, "ambiguity_margin": 0.10, "matches": matches,
                "all_ids_matched_once": len(object_ids) == len(metadata["pieces"]),
                "undefined_edge_count": undefined_edges,
            })
            timings["identity_mapping"] = time.perf_counter() - tick
        if alignment in ("mask-grid", "mask-grid-v2"):
            stage = "geometry_inference"
            tick = time.perf_counter()
            from adaptive_jigsaw.solvers.geometry import (
                frame_for_alignment, version_for_alignment, common_cell, draw_input_geometry,
                place_on_mask_grid, draw_reconstruction,
            )
            frames = {p: frame_for_alignment(initial_geometry[p]["pixels"], alignment) for p in puzzle.pieces_}
            cell = common_cell(frames)
            geometry = draw_input_geometry(image_path, puzzle.pieces_, frames, object_ids,
                                           run_dir / "input_geometry.png")
            write_json(run_dir / "input_geometry.json", {
                "version": version_for_alignment(alignment), "ground_truth_used": False,
                "cell_size_wh": list(cell), "pieces": geometry,
                "legend": "green: mask body; red: upstream chords; yellow: upstream endpoints",
            })
            if edge_extraction == "mask-frame-v1":
                from adaptive_jigsaw.solvers.frame_edges import CORNER_TOLERANCE, VERSION
                maximum = max(p["max_endpoint_distance_pixels"] for p in geometry)
                if maximum > CORNER_TOLERANCE + 1e-9 or undefined_edges:
                    raise ValueError("Frame edge extraction failed its endpoint/type audit")
                write_json(run_dir / "frame_edge_audit.json", {
                    "version": VERSION, "ground_truth_used": False, "piece_count": len(geometry),
                    "max_endpoint_distance_pixels": maximum, "corner_tolerance_pixels": CORNER_TOLERANCE,
                    "undefined_edges": undefined_edges, "all_frame_edges_verified": True,
                    "edge_types": [{"piece_id": object_ids[p], "edges": [
                        {"direction": e.direction.name, "type": e.type.name} for e in p.edges_]}
                        for p in puzzle.pieces_],
                })
            timings["geometry_inference"] = time.perf_counter() - tick
        if extract_only:
            timings["worker_total"] = time.perf_counter() - started
            write_json(run_dir / "worker_result.json", {
                "status": "ok", "operation": "extract_only", "timing_seconds": timings,
                "extracted_pieces": len(puzzle.pieces_), "matched_ids": len(object_ids),
                "undefined_edge_count": undefined_edges,
                "solve_executed": False, "accuracy": None,
            })
            return 0
        stage = "solve"
        tick = time.perf_counter()
        puzzle.solve_puzzle()
        timings["solve"] = time.perf_counter() - tick
        if alignment in ("mask-grid", "mask-grid-v2"):
            stage = "geometry_placement"
            tick = time.perf_counter()
            draw_reconstruction(puzzle.pieces_, run_dir / "reconstruction_before.png")
            report = place_on_mask_grid(puzzle, initial_geometry, frames, object_ids, run_dir, version_for_alignment(alignment))
            write_json(run_dir / "geometry_alignment.json", report)
            timings["geometry_placement"] = time.perf_counter() - tick
        stage = "export"
        tick = time.perf_counter()
        if no_rotation:
            audit = [{"piece_id": object_ids.get(p), "extraction_index": indices[p],
                      **verify_translation(initial_geometry[p], p)} for p in puzzle.pieces_]
            write_json(run_dir / "translation_audit.json", {
                "all_translation_only": True, "pieces": audit,
                "pixel_count": sum(a["pixel_count"] for a in audit),
            })
        # Pixel keys are (array row, array column) in the upstream representation.
        pixels = [(row, col, color) for p in puzzle.pieces_
                  for (row, col), color in p.pixels.items()]
        min_row, min_col = min(p[0] for p in pixels), min(p[1] for p in pixels)
        height = max(p[0] for p in pixels) - min_row + 1
        width = max(p[1] for p in pixels) - min_col + 1
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        for row, col, color in pixels:
            canvas[row - min_row, col - min_col] = color
        if not cv2.imwrite(str(run_dir / "reconstruction.png"), canvas):
            raise OSError("Could not save reconstruction")
        placements = [{"extraction_index": indices[p],
                       **({"piece_id": object_ids[p]} if object_ids else {}),
                       "upstream_xy": list(xy),
                       "initial_edges": initial_edges[p],
                       "final_edges": snapshot_edges(p),
                       "initial_edge_directions": initial_directions[p],
                       "final_edge_directions": [e.direction.name for e in p.edges_]}
                      for xy, p in puzzle.connected_directions]
        coordinates = [tuple(item["upstream_xy"]) for item in placements]
        placed = [item["extraction_index"] for item in placements]
        valid = (len(placed) == len(puzzle.pieces_) == len(set(placed))
                 and len(coordinates) == len(set(coordinates)))
        write_json(run_dir / "upstream_layout.json", {
            "schema": "upstream-smoke-v1", "note": "Original coordinates; IDs only when verified via prepared masks. No accuracy claims.",
            "extracted_pieces": len(puzzle.pieces_), "placements": placements,
            "complete_unique_placement": valid,
        })
        timings["export"] = time.perf_counter() - tick
        timings["worker_total"] = time.perf_counter() - started
        write_json(run_dir / "worker_result.json", {
            "status": "ok", "timing_seconds": timings,
            "scoring_references_are_original": scoring_identity,
            "undefined_edge_count": undefined_edges,
            "extracted_pieces": len(puzzle.pieces_), "placed_pieces": len(placements),
            "complete_unique_placement": valid, "accuracy": None,
        })
        return 0
    except Exception:
        traceback.print_exc()
        write_json(run_dir / "worker_result.json", {
            "status": "failed", "stage": stage, "error": traceback.format_exc(),
            "timing_seconds": timings, "worker_total_seconds": time.perf_counter() - started,
        })
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--prepared", type=Path, help="Verified prepared sample.json; map IDs before solving")
    parser.add_argument("--extract-only", action="store_true", help="Validate extraction and optional identity mapping without solving")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--no-rotation", action="store_true", help="Keep input orientation; translate pieces only")
    parser.add_argument("--alignment", choices=("endpoints", "mask-grid", "mask-grid-v2"), default="endpoints")
    parser.add_argument("--extract-workers", type=int)
    parser.add_argument("--compact-pixels", action="store_true")
    parser.add_argument("--edge-extraction", choices=("upstream", "mask-frame-v1"), default="upstream")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.prepared is not None:
        from adaptive_jigsaw.data.prepare import load_prepared
        metadata, _ = load_prepared(args.prepared)
        image_path = (args.prepared.parent / metadata["solver_image"]).resolve()
    else:
        image_path = (args.image or UPSTREAM / "resources/jigsaw-samples/parpaing6.png").resolve()
    if args.worker:
        return worker(image_path, args.run_dir.resolve(), args.prepared, args.extract_only, args.no_rotation, args.alignment, args.extract_workers, args.compact_pixels, args.edge_extraction)
    run_dir, result = run_isolated(image_path, args.prepared, args.extract_only, args.timeout,
                                   no_rotation=args.no_rotation, alignment=args.alignment, extract_workers=args.extract_workers, compact_pixels=args.compact_pixels, edge_extraction=args.edge_extraction)
    print(json.dumps({"run_dir": str(run_dir), **result}, ensure_ascii=False, indent=2))
    return result["process_returncode"]


def run_isolated(image_path: Path, prepared_path: Path | None = None,
                 extract_only: bool = False, timeout: float = 180,
                 prefix: str = "smoke", no_rotation: bool = False,
                 alignment: str = "endpoints", extract_workers: int | None = None,
                 compact_pixels: bool = False, edge_extraction: str = "upstream") -> tuple[Path, dict]:
    """Shared process runner. It receives input artifacts only, never truth."""
    if timeout <= 0 or not timeout < float("inf"):
        raise ValueError("--timeout must be a positive finite number")
    if extract_workers is not None and (type(extract_workers) is not int or extract_workers < 1):
        raise ValueError("extract_workers must be a positive integer")
    if alignment not in ("endpoints", "mask-grid", "mask-grid-v2") or (alignment in ("mask-grid", "mask-grid-v2") and not no_rotation):
        raise ValueError("mask-grid alignment requires --no-rotation")
    if edge_extraction not in ("upstream", "mask-frame-v1") or (edge_extraction == "mask-frame-v1" and
            (not no_rotation or alignment != "mask-grid-v2" or prepared_path is None)):
        raise ValueError("mask-frame-v1 requires prepared input, fixed orientation and mask-grid-v2")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True)
    patch = subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD", "--binary"])
    untracked = subprocess.check_output(["git", "-C", str(UPSTREAM), "ls-files", "--others", "--exclude-standard"])
    registered_patch = ROOT / "third_party/patches/fixed-orientation.patch"
    if (commit != COMMIT or untracked or
            (dirty and (not registered_patch.is_file() or patch != registered_patch.read_bytes()))):
        raise ValueError("Expected pinned upstream with only the recorded fixed-orientation patch")
    if no_rotation and not patch:
        raise ValueError("Apply third_party/patches/fixed-orientation.patch before using --no-rotation")
    run_dir = ROOT / "runs" / (prefix + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run_dir.mkdir(parents=True)
    (run_dir / "upstream.patch").write_bytes(patch)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    command = [sys.executable, "-m", "adaptive_jigsaw.solvers.smoke", "--worker", "--run-dir", str(run_dir)]
    command += ["--prepared", str(prepared_path.resolve())] if prepared_path else ["--image", str(image_path)]
    if extract_only:
        command.append("--extract-only")
    if no_rotation:
        command.append("--no-rotation")
    if compact_pixels:
        command.append("--compact-pixels")
    command += ["--alignment", alignment]
    command += ["--edge-extraction", edge_extraction]
    if extract_workers is not None:
        command += ["--extract-workers", str(extract_workers)]
    write_json(run_dir / "environment.json", {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
        "upstream_commit": commit, "upstream_dirty": bool(dirty),
        "upstream_patch_sha256": hashlib.sha256(patch).hexdigest(),
        "orientation_policy": "translation_only" if no_rotation else "original_rotation_search",
        "alignment_policy": alignment,
        "extraction_pool_workers": extract_workers or os.cpu_count(),
        "compact_pixel_storage": compact_pixels,
        "edge_extraction": edge_extraction,
        "project_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "project_diff": subprocess.check_output(["git", "-C", str(ROOT), "diff", "--stat"], text=True),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input": str(image_path), "input_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "prepared_sha256": hashlib.sha256(prepared_path.read_bytes()).hexdigest() if prepared_path else None,
        "timeout_seconds": timeout, "command": command,
        "timing_note": "Cold per-run Numba cache; extraction includes JIT. Parent total includes startup and I/O.",
    })
    started = time.perf_counter()
    with (run_dir / "solver.log").open("w", encoding="utf-8") as log:
        kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        try:
            code = process.wait(timeout=timeout)
            result_path = run_dir / "worker_result.json"
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"status": "failed", "error": "Worker exited without result"}
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=log, stderr=log, check=False)
            else:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
            code, result = 124, {"status": "timeout"}
    result["process_returncode"] = code
    result["parent_total_seconds"] = time.perf_counter() - started
    write_json(run_dir / "result.json", result)
    return run_dir, result


if __name__ == "__main__":
    raise SystemExit(main())
