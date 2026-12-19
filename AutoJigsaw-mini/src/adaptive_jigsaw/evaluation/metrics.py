"""Independent evaluator, protocol native-baseline-v1.

Position and orientation are scored separately; exact match requires both.
Conflicting/missing IDs never count as correct. One global alignment is used
for all metrics. Execution failures remain in the denominator with zero scores.
"""
from __future__ import annotations
from collections import Counter
import math

def _turn(row: int, col: int, q: int) -> tuple[int, int]:
    for _ in range(q % 4):
        row, col = col, -row
    return row, col

def evaluate(predictions: list[dict], truth: dict[str, list[int]],
             rotations: dict[str, int] | None = None, *, execution_ok: bool = True,
             align: bool = True) -> dict:
    expected = set(truth)
    count = len(expected)
    grid = math.isqrt(count)
    if not count or grid * grid != count:
        raise ValueError("Expected a nonempty square target layout")
    if len({tuple(v) for v in truth.values()}) != count:
        raise ValueError("Target layout contains conflicting coordinates")
    rotations = rotations if rotations is not None else {ident: 0 for ident in expected}
    if set(rotations) != expected or any(type(q) is not int or q not in range(4) for q in rotations.values()):
        raise ValueError("Invalid/missing target orientation labels")
    ids = [str(p.get("piece_id", "")) for p in predictions]
    frequencies = Counter(ids)
    missing, unknown = expected - set(ids), set(ids) - expected
    duplicates = {ident for ident, n in frequencies.items() if n > 1}
    parsed, invalid = [], set()
    for p, ident in zip(predictions, ids):
        if type(p.get("row")) is not int or type(p.get("col")) is not int:
            invalid.add(ident)
            continue
        q = p.get("rotation_quarters")
        if type(q) is not int or q not in range(4):
            q = None
        parsed.append((ident, p["row"], p["col"], q))
    coordinate_counts = Counter((r, c) for ident, r, c, q in parsed)
    collisions = {ident for ident, r, c, q in parsed if coordinate_counts[(r, c)] > 1}
    eligible = expected - missing - duplicates - invalid - collisions
    inverse_truth = {tuple(v): ident for ident, v in truth.items()}
    truth_edges = []
    for ident, (row, col) in truth.items():
        for dr, dc in ((0, 1), (1, 0)):
            neighbor = inverse_truth.get((row + dr, col + dc))
            if neighbor is not None:
                truth_edges.append((ident, neighbor, dr, dc))

    def candidate(global_q: int) -> dict:
        turned = [(ident, *_turn(r, c, global_q), None if q is None else (q + global_q) % 4)
                  for ident, r, c, q in parsed]
        minr = min((p[1] for p in turned), default=0)
        minc = min((p[2] for p in turned), default=0)
        points = {ident: (r - minr, c - minc, q) for ident, r, c, q in turned if ident in eligible}
        inbounds = {ident for ident, (r, c, q) in points.items() if 0 <= r < grid and 0 <= c < grid}
        correct_position = {ident for ident in inbounds if points[ident][:2] == tuple(truth[ident])}
        correct_rotation = {ident for ident in inbounds if points[ident][2] is not None and points[ident][2] == rotations[ident]}
        hits = sum(a in inbounds and b in inbounds and
                   points[b][0] - points[a][0] == dr and points[b][1] - points[a][1] == dc
                   for a, b, dr, dc in truth_edges)
        all_within = all(0 <= r - minr < grid and 0 <= c - minc < grid for ident, r, c, q in turned)
        valid = (len(predictions) == count and not (missing or unknown or duplicates or invalid or collisions)
                 and len(parsed) == count and all_within)
        orientation_unknown = {ident for ident in expected if ident not in points or points[ident][2] is None}
        wrong = expected - (correct_position & correct_rotation)
        result = {"pa": len(correct_position) / count,
                  "rotation_accuracy": len(correct_rotation) / count,
                  "aa": hits / len(truth_edges) if truth_edges else None,
                  "em": float(valid and len(correct_position & correct_rotation) == count),
                  "position_em": float(valid and len(correct_position) == count),
                  "valid_layout": valid, "alignment_quarters": global_q,
                  "alignment_translation": [-minr, -minc],
                  "wrong_piece_ids": sorted(wrong), "wrong_position_ids": sorted(expected - correct_position),
                  "wrong_rotation_ids": sorted(expected - correct_rotation),
                  "unavailable_rotation_ids": sorted(orientation_unknown)}
        return result

    strict = candidate(0)
    candidates = [strict] + [candidate(q) for q in range(1, 4)] if align else [strict]
    best = max(candidates, key=lambda r: (r["pa"], r["rotation_accuracy"], -r["alignment_quarters"]))
    best.update(protocol="native-baseline-v1", strict_pa=strict["pa"], strict_em=strict["em"],
                strict_position_em=strict["position_em"],
                missing_ids=sorted(missing), unknown_ids=sorted(unknown), duplicate_ids=sorted(duplicates),
                conflicting_piece_ids=sorted(collisions), invalid_coordinate_ids=sorted(invalid),
                observed_piece_count=len(predictions), expected_piece_count=count)
    if not execution_ok:
        best.update(pa=0.0, rotation_accuracy=0.0, aa=0.0 if truth_edges else None, em=0.0,
                    strict_pa=0.0, strict_em=0.0, position_em=0.0, strict_position_em=0.0, wrong_piece_ids=sorted(expected))
    return best
