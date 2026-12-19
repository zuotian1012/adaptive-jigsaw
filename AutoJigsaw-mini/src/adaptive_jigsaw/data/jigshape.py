"""JigShape input/target validation; target positions never enter the solver."""
from __future__ import annotations
from pathlib import Path
from adaptive_jigsaw.common import read_json, sample_key

def raw_sample_dir(root: Path, sample: dict) -> Path:
    return root / sample_key(sample)

def load_ground_truth(path: Path, grid: int) -> dict[str, list[int]]:
    payload = read_json(path)
    if payload.get("grid_size") != grid or payload.get("n_pieces") != grid * grid:
        raise ValueError(f"Grid metadata mismatch: {path}")
    positions = payload.get("id_to_position")
    expected = {str(i) for i in range(grid * grid)}
    if not isinstance(positions, dict) or set(positions) != expected:
        raise ValueError(f"Missing or unexpected piece IDs: {path}")
    result = {}
    for ident, coordinate in positions.items():
        if (not isinstance(coordinate, list) or len(coordinate) != 2
                or any(type(v) is not int or not 0 <= v < grid for v in coordinate)):
            raise ValueError(f"Invalid position for {ident}: {path}")
        result[ident] = coordinate
    if len({tuple(v) for v in result.values()}) != len(result):
        raise ValueError(f"Conflicting target positions: {path}")
    return result

def validate_download(path: Path) -> None:
    if path.name == "layout.png":
        from PIL import Image
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG: {path}")
            image.verify()
    elif path.name == "ground_truth.json":
        if not isinstance(read_json(path), dict):
            raise ValueError(f"Expected JSON object: {path}")
    else:
        raise ValueError(f"Unexpected input file: {path.name}")
