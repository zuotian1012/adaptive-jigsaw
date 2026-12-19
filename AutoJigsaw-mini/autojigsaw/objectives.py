"""Supervision for local matching and conditional placement; inference imports no labels."""
import numpy as np
import torch
import torch.nn.functional as F

OFFSETS = np.asarray([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)


def _truth_neighbors(positions):
    p = np.asarray(positions, dtype=np.int64)
    side = int(np.sqrt(len(p)))
    if p.shape != (side ** 2, 2) or (p < 0).any() or (p >= side).any():
        raise ValueError("Invalid training positions")
    linear = p[:, 0] * side + p[:, 1]
    if len(np.unique(linear)) != len(p):
        raise ValueError("Training positions contain duplicates")
    inverse = np.empty(len(p), dtype=np.int64)
    inverse[linear] = np.arange(len(p))
    around = p[:, None] + OFFSETS[None]
    valid = ((around >= 0) & (around < side)).all(-1)
    out = np.full((len(p), 4), -1, dtype=np.int64)
    out[valid] = inverse[around[..., 0][valid] * side + around[..., 1][valid]]
    return out


def _edge_objectives(state, truth, rng, n_queries, metrics):
    in_board = np.flatnonzero(truth.reshape(-1) >= 0)
    if len(in_board) > n_queries:
        in_board = rng.choice(in_board, n_queries, replace=False)
    device = state.a.device
    q = torch.as_tensor(in_board, device=device)
    target = torch.as_tensor(truth.reshape(-1)[in_board], device=device)
    index = state.pair_indices[q]
    covered = index.gather(1, target[:, None]).squeeze(1) >= 0
    valid_index = index[covered]
    valid_target = target[covered]
    losses = []
    metrics["edge_n"] = len(q)
    metrics["edge_covered"] = len(valid_target)
    if not len(valid_target):
        return losses
    for kind, values in state.scores.items():
        logits = values[valid_index.clamp_min(0)].masked_fill(valid_index < 0, -torch.inf)
        loss = F.cross_entropy(logits, valid_target)
        losses.append(loss)
        metrics[f"edge_{kind}_loss"] = float(loss.detach())
        metrics[f"edge_{kind}_correct"] = int((logits.argmax(1) == valid_target).sum())
    return losses


def _context_examples(truth, rng, n_queries, trace_examples):
    count = min(n_queries, len(truth))
    centers = rng.choice(len(truth), count, replace=False)
    neighbors = truth[centers].copy()
    for row in neighbors:
        sides = np.flatnonzero(row >= 0)
        # Vary observations, including a single visible seam. Most slots get
        # two neighbors so the legal shortlist still contains competitors.
        length = min(len(sides), int(rng.choice([1, 2, 3], p=[.2, .65, .15])))
        keep = rng.choice(sides, length, replace=False)
        row[~np.isin(np.arange(4), keep)] = -1
    # Optional solver-produced partial-board states. Targets are training-only;
    # do not train contradictory insertions into geometrically impossible slots.
    if trace_examples:
        ids = rng.choice(len(trace_examples), min(len(trace_examples), count), replace=False)
        for i, pick in enumerate(ids):
            centers[i] = trace_examples[pick]["target"]
            neighbors[i] = trace_examples[pick]["neighbors"]
    return centers, neighbors


def _context_objectives(net, state, truth, sample, rng, n_queries, max_candidates, metrics):
    target, nearby = _context_examples(truth, rng, n_queries, sample.get("training_contexts"))
    device = state.a.device
    centers = torch.as_tensor(target, device=device)
    neighbors = torch.as_tensor(nearby, device=device)
    piece_count = len(truth)
    ids = torch.arange(piece_count, device=device)
    side = torch.arange(4, device=device)
    observed = neighbors >= 0
    index = state.pair_indices[ids[None, :, None] * 4 + side, neighbors[:, None].clamp_min(0)]
    eligible = ((index >= 0) | ~observed[:, None]).all(-1) & observed.any(-1)[:, None]
    valid_truth = eligible.gather(1, centers[:, None]).squeeze(1)
    # All legal negatives compete. Only expensive learned heads need shortlisting.
    rows = valid_truth & (eligible.sum(1) >= 2)
    metrics["context_proposed"] = len(target)
    metrics["context_feasible"] = int(valid_truth.sum())
    centers, neighbors = centers[rows], neighbors[rows]
    metrics["context_n"] = len(centers)
    if not len(centers):
        return []
    index, eligible = index[rows], eligible[rows]
    base = state.scores["fixed"].detach()[index.clamp_min(0)]
    base = (base * (neighbors >= 0)[:, None]).sum(-1).masked_fill(~eligible, -torch.inf)
    base.scatter_(1, centers[:, None], -torch.inf)
    k = min(max_candidates - 1, piece_count - 1)
    negative_scores, negatives = base.topk(k, dim=1)
    candidates = torch.cat([centers[:, None], negatives], dim=1)
    usable = torch.cat([torch.ones_like(centers[:, None], dtype=torch.bool),
                        torch.isfinite(negative_scores)], dim=1)
    expanded_neighbors = neighbors[:, None].expand(-1, k + 1, -1).reshape(-1, 4)
    labels = torch.zeros(len(centers), dtype=torch.long, device=device)
    losses = []
    for kind in ("sum", "mlp", "transformer"):
        scores = net.score_context(
            state, candidates.flatten(), expanded_neighbors, static="fixed", mode=kind
        ).reshape_as(candidates).masked_fill(~usable, -torch.inf)
        # Count ties conservatively (argmax would otherwise favor the first/true slot).
        unique_correct = (scores[:, :1] > scores[:, 1:]).all(dim=1)
        metrics[f"context_{kind}_correct"] = int(unique_correct.sum())
        loss = F.cross_entropy(scores, labels)
        metrics[f"context_{kind}_loss"] = float(loss.detach())
        if kind != "sum":
            losses.append(loss)
    return losses


def puzzle_loss(net, sample, rng, train=True, *, edge_queries=64,
                context_queries=16, context_candidates=16):
    """Return a differentiable joint objective and counts (not per-puzzle percentages).

    Stage-1 labels come only from positions. Heads use separated gradients.
    'train=False' computes diagnostics without graphs; pass the same seeded RNG
    across evaluation variants to obtain identical tasks. During supervised
    training, optional trace contexts must originate only from training images.
    """
    if context_candidates < 2 or edge_queries < 1 or context_queries < 0:
        raise ValueError("Sampling budgets must be positive with at least 2 candidates")
    with torch.set_grad_enabled(train):
        state = net.score_static(sample)
        truth = _truth_neighbors(sample["positions"])
        if len(truth) * 4 != len(state.edge_embeddings):
            raise ValueError("Mismatch between edge patches and piece labels")
        metrics = {}
        losses = _edge_objectives(state, truth, rng, edge_queries, metrics)
        if context_queries and len(state.a):
            losses += _context_objectives(net, state, truth, sample, rng,
                                          context_queries, context_candidates, metrics)
        return sum(losses, net.logits.sum() * 0), metrics
