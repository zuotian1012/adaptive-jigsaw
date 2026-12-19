"""Native Zolver wrapper; no scoring, traversal, or orientation-search replacement.

Runtime-only adapters: Windows/Unicode I/O, configurable native contour workers,
no image exports, and no raster pixel moves when output images are disabled.
Geometric moves and the original scoring/search functions are still called.
"""
from __future__ import annotations
from contextlib import contextmanager
import importlib
import math
import os
import pickle
from pathlib import Path
import sys
import time
import traceback
from adaptive_jigsaw.common import read_json

class SerialPool:
    def __init__(self, *args, **kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def starmap(self, function, arguments):
        return [function(*item) for item in arguments]

@contextmanager
def image_io_without_exports():
    import cv2
    import numpy as np
    previous_read, previous_write = cv2.imread, cv2.imwrite
    def unicode_read(filename, flags=cv2.IMREAD_COLOR):
        try:
            data = np.fromfile(str(filename), dtype=np.uint8)
        except OSError:
            return None
        return cv2.imdecode(data, flags)
    cv2.imread = unicode_read
    cv2.imwrite = lambda *args, **kwargs: True
    try:
        yield
    finally:
        cv2.imread, cv2.imwrite = previous_read, previous_write

def _rotation(piece, initial_vectors, tolerance: float) -> tuple[int | None, float | None]:
    import numpy as np
    final = np.asarray([e.shape[-1] - e.shape[0] for e in piece.edges_], dtype=float)
    initial = initial_vectors[id(piece)]
    keep = (np.linalg.norm(initial, axis=1) > 1) & (np.linalg.norm(final, axis=1) > 1)
    if not np.any(keep):
        return None, None
    a, b = initial[keep], final[keep]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = np.sum(a * b, axis=1)
    angles = np.degrees(np.arctan2(cross, dot))
    angle = math.degrees(math.atan2(float(cross.sum()), float(dot.sum())))
    if not math.isfinite(angle):
        return None, None
    q = round(angle / 90) % 4
    residual = np.abs((angles - q * 90 + 180) % 360 - 180)
    return (q if float(residual.max()) <= tolerance else None), angle

def solve_native(prepared: Path, mapping_path: Path, labels_path: Path,
                 source: Path, runtime: Path, options: dict, shared_cache: Path | None = None) -> dict:
    import numpy as np
    from PIL import Image
    runtime.mkdir(parents=True, exist_ok=True)
    for variable, directory in {"NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib",
                                "TEMP": "tmp", "TMP": "tmp"}.items():
        base = shared_cache if shared_cache is not None and variable in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR") else runtime
        cache = base / directory
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["ZOLVER_TEMP_DIR"] = str(runtime)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    module = importlib.import_module("Puzzle.Puzzle")
    filters = importlib.import_module("Img.filters")
    original_pool, original_cpu_count, original_stick = filters.Pool, filters.cpu_count, module.stick_pieces
    original_extractor = module.Extractor
    piece_cache = Path(options['piece_cache']) if options.get('piece_cache') else None
    if piece_cache is not None and piece_cache.exists():
        with piece_cache.open('rb') as stream:
            cached_pieces = pickle.load(stream)
        class CachedExtractor:
            def __init__(self, *args, **kwargs): pass
            def extract(self): return cached_pieces
        module.Extractor = CachedExtractor
    elif options.get('frontend') == 'jigshape_roi':
        from adaptive_jigsaw.features.jigshape_roi import extract_roi
        import cv2
        class ROIExtractor:
            def __init__(self,*args,**kwargs): pass
            def extract(self):
                image=cv2.imdecode(np.fromfile(prepared,dtype=np.uint8),cv2.IMREAD_COLOR)
                labels=np.asarray(Image.open(labels_path),dtype=np.int32)
                return extract_roi(image,labels,read_json(mapping_path))
        module.Extractor=ROIExtractor
    workers = options.get("extraction_workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("extraction_workers must be a positive integer")
    filters.Pool = SerialPool if workers == 1 else original_pool
    filters.cpu_count = lambda: min(workers, original_cpu_count())
    def geometric_stick(block, piece, edge, final_stick=False):
        return original_stick(block, piece, edge, final_stick=False)
    module.stick_pieces = geometric_stick
    class NoImagesPuzzle(module.Puzzle):
        def export_pieces(self, *args, **kwargs):
            return None
        def translate_puzzle(self):
            return None
    puzzle = None
    initial_vectors = {}
    result = {"schema_version": 1, "status": "running", "stage": "extraction", "pieces": [],
              "timing_seconds": {}, "algorithm": "native_zolver", "output_images": False}
    result['frontend']=options.get('frontend','native')
    result['extraction_cache_hit']=bool(piece_cache is not None and piece_cache.exists())
    started = time.perf_counter()
    try:
        with image_io_without_exports():
            puzzle = NoImagesPuzzle(str(prepared), viewer=None, green_screen=False)
            mapping = read_json(mapping_path)
            expected = {p["piece_id"] for p in mapping["pieces"]}
            if len(puzzle.pieces_) != len(expected):
                raise ValueError(f"Native extractor returned {len(puzzle.pieces_)} pieces; expected {len(expected)}")
            labels = np.asarray(Image.open(labels_path), dtype=np.int32)
            assigned = set()
            for piece in puzzle.pieces_:
                if not piece.pixels and piece_cache is not None:
                    ident = piece.source_id
                    if ident not in expected or ident in assigned:
                        raise ValueError('Cached piece identities differ from this input')
                    assigned.add(ident)
                    initial_vectors[id(piece)] = np.asarray([e.shape[-1]-e.shape[0] for e in piece.edges_],dtype=float)
                    continue
                coordinates = np.asarray(list(piece.pixels), dtype=int)
                if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                    raise ValueError("Native extractor returned no input pixels")
                rr, cc = coordinates[:, 0], coordinates[:, 1]
                if np.any(rr < 0) or np.any(rr >= labels.shape[0]) or np.any(cc < 0) or np.any(cc >= labels.shape[1]):
                    raise ValueError("Native input pixels outside prepared image")
                counts = np.bincount(labels[rr, cc], minlength=len(expected) + 1)
                counts[0] = 0
                label = int(counts.argmax())
                if label == 0 or counts[label] / len(coordinates) < options["identity_min_overlap"]:
                    raise ValueError("Ambiguous native-piece identity overlap")
                ident = str(label - 1)
                if ident not in expected or ident in assigned:
                    raise ValueError("Duplicate or unknown native-piece identity")
                assigned.add(ident)
                piece.source_id = ident
                initial_vectors[id(piece)] = np.asarray([e.shape[-1] - e.shape[0] for e in piece.edges_], dtype=float)
            if assigned != expected:
                raise ValueError("Native-piece IDs do not match input IDs")
            if piece_cache is not None and not piece_cache.exists():
                pixels = [p.pixels for p in puzzle.pieces_]
                for p in puzzle.pieces_: p.pixels = {}
                with piece_cache.open('wb') as stream:
                    pickle.dump(puzzle.pieces_, stream, protocol=5)
                for p, values in zip(puzzle.pieces_, pixels): p.pixels = values
            result["timing_seconds"]["extract"] = time.perf_counter() - started
            result["stage"] = "solve"
            solving = time.perf_counter()
            from adaptive_jigsaw.matching.adaptive import scoring_backend
            with scoring_backend(puzzle, module, options, runtime) as stats:
                if options.get("profile"):
                    import cProfile, io, pstats
                    profiler = cProfile.Profile()
                    profiler.enable()
                if not options.get('extract_only'):
                    puzzle.solve_puzzle()
                if options.get("profile"):
                    profiler.disable()
                    stream = io.StringIO()
                    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(18)
                    result["profile"] = stream.getvalue()
            result["backend"] = stats
            result["timing_seconds"]["solve"] = time.perf_counter() - solving
            result.update(status="ok", stage="completed")
    except Exception:
        result.update(status="extraction_failed" if result["stage"] == "extraction" else "solve_failed",
                      error=traceback.format_exc())
        print(result["error"], flush=True)
    finally:
        filters.Pool, filters.cpu_count, module.stick_pieces = original_pool, original_cpu_count, original_stick
        module.Extractor = original_extractor
    if puzzle is not None and initial_vectors:
        for coordinate, piece in puzzle.connected_directions:
            if id(piece) not in initial_vectors:
                continue
            q, angle = _rotation(piece, initial_vectors, options["rotation_tolerance_degrees"])
            result["pieces"].append({"piece_id": piece.source_id, "row": int(-coordinate[1]),
                                      "col": int(coordinate[0]), "rotation_quarters": q,
                                      "observed_geometric_rotation_degrees": angle})
    result["timing_seconds"]["worker_total"] = time.perf_counter() - started
    return result
