"""Fixed-orientation JigShape scorer. Inference never uses the solution layout."""
from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class StaticState:
    edge_embeddings: Tensor
    costs: Tensor
    a: Tensor
    b: Tensor
    pair_indices: Tensor
    scores: dict[str, Tensor]


class ContextHead(nn.Module):
    """Predict a residual over the sum of visible seam scores at a candidate slot."""

    def __init__(self, kind: str, width: int = 48):
        super().__init__()
        self.kind = kind
        self.evidence = nn.Linear(128 + 3, width)
        self.direction = nn.Embedding(4, width)
        self.candidate = nn.Linear(64, width)
        if kind == "transformer":
            self.mix = nn.TransformerEncoderLayer(
                width, 4, dim_feedforward=2 * width, dropout=0.0,
                batch_first=True, norm_first=True, activation="gelu"
            )
        elif kind == "mlp":
            self.mix = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        else:
            raise ValueError(f"Unknown context head {kind}")
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                     nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, evidence, candidate_feature, visible):
        direction_ids = torch.arange(4, device=evidence.device)
        tokens = self.evidence(evidence) + self.direction(direction_ids)
        query = self.candidate(candidate_feature)
        if self.kind == "transformer":
            joined = torch.cat([query[:, None], tokens], dim=1)
            padding = F.pad(~visible, (1, 0), value=False)
            hidden = self.mix(joined, src_key_padding_mask=padding)[:, 0]
        else:
            tokens = self.mix(tokens) * visible[:, :, None]
            hidden = query + tokens.sum(dim=1) / visible.sum(1, keepdim=True).clamp_min(1)
        return self.readout(hidden).squeeze(-1)


class DirectionalResidual(nn.Module):
    """Mix along edge tangent, then normal depth. Both axes carry different units."""
    def __init__(self, channels, tangent_dilation=1):
        super().__init__()
        self.tangent = nn.Conv2d(channels, channels, (1, 5), padding=(0, 2*tangent_dilation),
                                 dilation=(1, tangent_dilation), groups=channels, bias=False)
        self.depth = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0),
                               groups=channels, bias=False)
        self.combine = nn.Sequential(nn.GroupNorm(4, channels), nn.GELU(),
                                     nn.Conv2d(channels, channels, 1, bias=False))

    def forward(self, x):
        return F.gelu(x + self.combine(self.depth(self.tangent(x))))


class SeamEncoder(nn.Module):
    """24 rows follow the inward normal; 64 columns traverse the contact edge."""
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Conv2d(4, 16, (3, 7), stride=2, padding=(1, 3), bias=False),
            nn.GroupNorm(4, 16), nn.GELU(), DirectionalResidual(16),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24), nn.GELU(), DirectionalResidual(24),
            nn.Conv2d(24, 32, (3, 3), stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32), nn.GELU(), DirectionalResidual(32, tangent_dilation=2)
        )
        self.readout = nn.Sequential(nn.Linear(32 * 2 * 4 * 2, 64), nn.LayerNorm(64))

    def forward(self, x):
        feature = self.blocks(x)
        # Keep four ordered along-seam segments and two normal-depth bands.
        average = F.adaptive_avg_pool2d(feature, (2, 4))
        peak = F.adaptive_max_pool2d(feature, (2, 4))
        return self.readout(torch.cat([average, peak], 1).flatten(1))


class JigsawNetwork(nn.Module):
    """Shared edge CNN, fixed/edge-gated fusion, and optional layout residual heads."""

    def __init__(self, pair_chunk=4096):
        super().__init__()
        self.pair_chunk = pair_chunk
        self.model_id = "seam-residual-context-v1"
        self.encoder = SeamEncoder()
        self.pair = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.logits = nn.Parameter(torch.zeros(3))
        self.logtemp = nn.Parameter(torch.tensor(2.5))
        self.gate = nn.Sequential(nn.Linear(70, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.layout_mlp = ContextHead("mlp")
        self.layout_transformer = ContextHead("transformer")

    @property
    def device(self):
        return self.logits.device

    def _tensor(self, value, dtype=None):
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def score_static(self, sample: Mapping) -> StaticState:
        patches = self._tensor(sample["patches"], torch.uint8)
        a = self._tensor(sample["a"], torch.long)
        b = self._tensor(sample["b"], torch.long)
        if patches.shape[0] % 4 or patches.shape[1:] != (4, 24, 64):
            raise ValueError(f"Unexpected patch shape {tuple(patches.shape)}")
        h = torch.cat([self.encoder(chunk.float() / 255)
                       for chunk in patches.split(128)], dim=0)
        deep_chunks = []
        for left, right in zip(a.split(self.pair_chunk), b.split(self.pair_chunk)):
            hi, hj = h[left], h[right]
            pair_feature = torch.cat([(hi - hj).abs(), hi * hj], dim=-1)
            deep_chunks.append(F.softplus(self.pair(pair_feature).squeeze(-1)))
        color = self._tensor(sample["color"], torch.float32)
        shape = self._tensor(sample["shape"], torch.float32)
        costs = torch.stack((torch.log1p(color / .001) / 5,
                             torch.log1p(shape / .001) / 3, torch.cat(deep_chunks)), dim=1)
        static_scale = self.logtemp.clamp(-1, 5).exp()
        base_weights = self.logits.softmax(-1)
        fixed = -(costs * base_weights).sum(-1) * static_scale

        # Preserve a genuinely shared scorer. Gate/layout objectives update their
        # own heads without backpropagating into the fixed baseline.
        shared_costs = costs.detach()
        sums = shared_costs.new_zeros((len(h), 3))
        squares = shared_costs.new_zeros((len(h), 3))
        counts = shared_costs.new_zeros((len(h), 1))
        ones = shared_costs.new_ones((len(a), 1))
        for indices in (a, b):
            sums.index_add_(0, indices, shared_costs)
            squares.index_add_(0, indices, shared_costs.square())
            counts.index_add_(0, indices, ones)
        mean = sums / counts.clamp_min(1)
        sd = (squares / counts.clamp_min(1) - mean.square()).clamp_min(0).sqrt()
        gate_input = torch.cat((h.detach(), mean, sd), dim=-1)
        w = (self.logits.detach() + self.gate(gate_input)).softmax(-1)
        gate = -(shared_costs * (w[a] + w[b]) * .5).sum(-1) * static_scale.detach()

        index = torch.full((len(h), len(h) // 4), -1, device=self.device, dtype=torch.long)
        pair_id = torch.arange(len(a), device=self.device)
        index[a, b // 4] = pair_id
        index[b, a // 4] = pair_id
        return StaticState(h, costs, a, b, index, {"fixed": fixed, "gate": gate})

    def score_context(self, state: StaticState, candidates, neighbors, *,
                      static="fixed", mode="sum"):
        """Score slots in batch. Neighbors point outwards from the hole in N,E,S,W order."""
        candidate = self._tensor(candidates, torch.long)
        nearby = self._tensor(neighbors, torch.long)
        if candidate.ndim != 1 or nearby.shape != (len(candidate), 4):
            raise ValueError("Expected candidates[Q] and neighbors[Q,4]")
        side = torch.arange(4, device=self.device)
        visible = nearby >= 0
        safe_near = nearby.clamp_min(0)
        idx = state.pair_indices[candidate[:, None] * 4 + side, safe_near]
        eligible = visible.any(1) & ((idx >= 0) | ~visible).all(1)
        if not state.a.numel():
            return torch.full(candidate.shape, -torch.inf, device=self.device)
        safe_idx = idx.clamp_min(0)
        seam_scores = state.scores[static][safe_idx].detach()
        base = (seam_scores * visible).sum(1)
        if mode != "sum":
            head = {"mlp": self.layout_mlp, "transformer": self.layout_transformer}[mode]
            h = state.edge_embeddings.detach()
            h1 = h[candidate[:, None] * 4 + side]
            h2 = h[safe_near * 4 + (side + 2) % 4]
            cues = state.costs.detach()[safe_idx]
            evidence = torch.cat([(h1 - h2).abs(), h1 * h2, cues], dim=-1)
            base = base + head(evidence, h1.mean(1), visible)
        return base.masked_fill(~eligible, -torch.inf)
