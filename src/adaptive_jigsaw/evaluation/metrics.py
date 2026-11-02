"""Independent layout evaluation, protocol single-sample-v1. No solver imports."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

PROTOCOL = "single-sample-v1"
DIRECTIONS = {(-1, 0): "N", (0, 1): "E", (1, 0): "S", (0, -1): "W"}
STATUSES = {"ok", "preprocess_failed", "extraction_failed", "solve_failed",
            "export_failed", "execution_failed", "geometry_failed", "timeout"}


def integer(value) -> bool:
    return type(value) is int


def coordinate(record) -> bool:
    return isinstance(record, dict) and integer(record.get("row")) and integer(record.get("col"))


def validate_layout(pieces: list, truth: dict) -> tuple[dict, list[dict]]:
    """Keep unambiguous well-formed records; unknown IDs remain for false edges."""
    expected = {p["piece_id"] for p in truth["pieces"]}
    rows, cols = truth["grid_shape"]
    id_counts = Counter(p.get("piece_id") for p in pieces if isinstance(p, dict) and isinstance(p.get("piece_id"), str))
    coord_counts = Counter((p["row"], p["col"]) for p in pieces if coordinate(p))
    errors = []
    missing = sorted(expected - set(id_counts))
    unknown = sorted(set(id_counts) - expected)
    duplicated = sorted(k for k, count in id_counts.items() if count > 1)
    collisions = sorted([list(k) for k, count in coord_counts.items() if count > 1])
    for key, value in (("missing_ids", missing), ("unknown_ids", unknown),
                       ("duplicate_ids", duplicated), ("coordinate_conflicts", collisions)):
        if value:
            errors.append({"kind": key, "values": value})
    usable = []
    for i, p in enumerate(pieces):
        if not isinstance(p, dict) or not isinstance(p.get("piece_id"), str) or not p["piece_id"] or not coordinate(p):
            errors.append({"kind": "malformed_piece", "index": i})
            continue
        rotation = p.get("rotation_quarters")
        if rotation is not None and (not integer(rotation) or not 0 <= rotation < 4):
            errors.append({"kind": "invalid_rotation", "index": i})
            continue
        if not (0 <= p["row"] < rows and 0 <= p["col"] < cols):
            errors.append({"kind": "out_of_bounds", "index": i})
        if id_counts[p["piece_id"]] == 1 and coord_counts[p["row"], p["col"]] == 1:
            usable.append(p)
    return {"valid_layout": not errors, "errors": errors}, usable


def adjacency(pieces: list[dict]) -> set[tuple[str, str, str]]:
    by_cell = {(p["row"], p["col"]): p["piece_id"] for p in pieces}
    return {(p["piece_id"], by_cell[(p["row"]+dr, p["col"]+dc)], direction)
            for p in pieces for (dr, dc), direction in DIRECTIONS.items()
            if (p["row"]+dr, p["col"]+dc) in by_cell}


def score(pieces: list, truth: dict, status: str) -> dict:
    validation, usable = validate_layout(pieces, truth)
    target = {p["piece_id"]: p for p in truth["pieces"]}
    correct = sum(p["piece_id"] in target and (p["row"], p["col"]) ==
                  (target[p["piece_id"]]["row"], target[p["piece_id"]]["col"]) for p in usable)
    gt_edges, pred_edges = adjacency(truth["pieces"]), adjacency(usable)
    tp = len(gt_edges & pred_edges)
    rotation_targets = {k: p["rotation_quarters"] for k, p in target.items() if p.get("rotation_quarters") is not None}
    rotation_correct = sum(p["piece_id"] in rotation_targets and p.get("rotation_quarters") == rotation_targets[p["piece_id"]] for p in usable)
    if status != "ok":
        correct, tp, rotation_correct = 0, 0, 0
    if gt_edges:
        precision = tp / len(pred_edges) if pred_edges else 0.0
        recall = tp / len(gt_edges)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    else:
        precision = recall = f1 = None
    exact = (status == "ok" and validation["valid_layout"] and correct == len(target)
             and rotation_correct == len(rotation_targets))
    return {**validation, "position_accuracy": correct / len(target),
            "correct_positions": correct, "expected_pieces": len(target),
            "predicted_records": len(pieces), "adjacency_precision": precision,
            "adjacency_recall": recall, "adjacency_f1": f1,
            "true_positive_directed_adjacencies": tp,
            "predicted_directed_adjacencies": len(pred_edges), "expected_directed_adjacencies": len(gt_edges),
            "rotation_accuracy": rotation_correct / len(rotation_targets) if rotation_targets else None,
            "rotation_label_count": len(rotation_targets), "exact_match": exact,
            "exact_match_scope": "positions_and_available_rotations" if rotation_targets else "positions_only"}


def transform(pieces: list, quarter: int) -> tuple[list, dict]:
    transformed = []
    for piece in pieces:
        p = dict(piece) if isinstance(piece, dict) else piece
        if coordinate(p):
            for _ in range(quarter):
                p["row"], p["col"] = p["col"], -p["row"]
            rotation = p.get("rotation_quarters")
            if integer(rotation) and 0 <= rotation < 4:
                p["rotation_quarters"] = (rotation + quarter) % 4
        transformed.append(p)
    positioned = [p for p in transformed if coordinate(p)]
    dr = -min(p["row"] for p in positioned) if positioned else 0
    dc = -min(p["col"] for p in positioned) if positioned else 0
    for p in positioned:
        p["row"] += dr
        p["col"] += dc
    return transformed, {"clockwise_quarters": quarter, "translation_row_col": [dr, dc]}


def evaluate(prediction: dict, truth: dict) -> dict:
    if prediction.get("schema_version") != 1 or truth.get("schema_version") != 1:
        raise ValueError("Unsupported prediction or truth schema")
    if prediction.get("puzzle_id") != truth.get("puzzle_id"):
        raise ValueError("Prediction and truth puzzle IDs differ")
    if prediction.get("status") not in STATUSES or not isinstance(prediction.get("pieces"), list):
        raise ValueError("Invalid prediction envelope")
    shape = truth.get("grid_shape")
    if not isinstance(shape, list) or len(shape) != 2 or any(not integer(v) or v <= 0 for v in shape):
        raise ValueError("Invalid truth grid shape")
    gt_pieces = truth.get("pieces")
    if not isinstance(gt_pieces, list) or len(gt_pieces) != shape[0] * shape[1]:
        raise ValueError("Truth must cover the whole grid")
    if any(not isinstance(p, dict) or not isinstance(p.get("piece_id"), str) for p in gt_pieces):
        raise ValueError("Malformed ground truth")
    validation, _ = validate_layout(gt_pieces, truth)
    if not validation["valid_layout"]:
        raise ValueError("Invalid ground truth: " + str(validation["errors"]))
    status = prediction["status"]
    strict = score(prediction["pieces"], truth, status)
    best = None
    for quarter in range(4):
        candidate, chosen = transform(prediction["pieces"], quarter)
        scored = score(candidate, truth, status)
        if best is None or scored["correct_positions"] > best["correct_positions"]:
            best = {**scored, "transform": chosen}
    return {"protocol_version": PROTOCOL, "puzzle_id": truth["puzzle_id"],
            "execution_status": status, "primary_metric_frame": "strict_input_image_axes",
            "strict": strict, "rotation_aligned_supplement": best}


def load_jigshape_truth(path: Path, puzzle_id: str) -> dict:
    from adaptive_jigsaw.data.inspect_sample import reject_duplicate_keys, validate_ground_truth
    gt = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    validate_ground_truth(gt)
    grid = gt["grid_size"]
    if puzzle_id.split("/")[-1] != gt["instance_id"] or f"grid_{grid}x{grid}" not in puzzle_id.split("/"):
        raise ValueError("Ground truth instance/grid differs from prediction")
    # This published sample has no explicit per-piece rotation labels.
    return {"schema_version": 1, "puzzle_id": puzzle_id, "grid_shape": [grid, grid],
            "pieces": [{"piece_id": key, "row": rc[0], "col": rc[1], "rotation_quarters": None}
                       for key, rc in gt["id_to_position"].items()]}


def main(argv: list[str] | None = None) -> int:
    from adaptive_jigsaw.data.inspect_sample import reject_duplicate_keys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    prediction = json.loads(args.predictions.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    truth = load_jigshape_truth(args.ground_truth, prediction["puzzle_id"])
    result = evaluate(prediction, truth)
    result["provenance"] = {
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "ground_truth_sha256": hashlib.sha256(args.ground_truth.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output = args.output or args.predictions.parent / "metrics.json"
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if output.exists():
        if output.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Refusing to overwrite different evaluation: {output}")
    else:
        with output.open("x", encoding="utf-8") as file:
            file.write(text)
    print(text)
    return 0
