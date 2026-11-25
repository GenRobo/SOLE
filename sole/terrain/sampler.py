"""Success-guided sampling of terrain tiles (Zhang et al., "A Balanced Data Diet", arXiv 2610.12465): the training
curriculum over terrain kinds and difficulty levels.

A cell is a (terrain kind, level) pair. Every reset draws a cell with probability ``softmax(log w / max(T, 1))``,

    w = (p + eps)^(k t) (1 - p + eps)^(k (1 - t)),  floored at eps,

then one of that cell's tiles uniformly, so each kind weighs the same however many columns it has. ``p`` is the cell's
success rate over decayed counts, ``(wins + t * prior) / (trials + prior)``: every finished episode decays all counts by
``1 - 1 / (window * cells)`` (a memory of ~``window`` episodes per cell), and a cell left undrawn drifts back to the
frontier and is measured again. The paper's locomotion kernel (t 0.66, k 5, T 2, eps 1e-8), window 100, prior 2.

Warm-up: the policy cannot walk at first and every cell would look alike, so only level-0 cells are drawn until their
success, averaged over their last ~``warmup_outcomes`` episodes, reaches ``warmup_success``; one call counts as at most
``warmup_batch_share`` of that (synchronized timeouts end in bursts).
"""

from __future__ import annotations

import math

import torch


def episode_success(
    crossed: torch.Tensor, fell: torch.Tensor, progress: torch.Tensor, req: torch.Tensor, nonfinite: torch.Tensor
) -> torch.Tensor:
    """Finished episodes' success for TerrainSGS.record: left the tile before any fall (``crossed``), or no fall and at
    least ``req`` [m] of ``progress``. An episode whose state went ``nonfinite`` failed, whatever it did before."""
    return (crossed | (~fell & (progress >= req))) & ~nonfinite


class TerrainSGS:
    def __init__(
        self,
        tile_cell: torch.Tensor,
        num_cells: int,
        warm_cells: torch.Tensor,
        target: float = 0.66,
        concentration: float = 5.0,
        temperature: float = 2.0,
        eps: float = 1e-8,
        window: float = 100.0,
        prior: float = 2.0,
        warmup_success: float = 0.66,
        warmup_outcomes: float = 2000.0,
        warmup_batch_share: float = 0.1,
    ):
        """``tile_cell`` (tiles,): each tile's cell in [0, num_cells); ``warm_cells`` (num_cells,): the warm-up's."""
        dev = tile_cell.device
        self.t, self.k, self.T, self.eps, self.prior = target, concentration, max(temperature, 1.0), eps, prior
        self.num_cells = num_cells
        self.tiles = torch.argsort(tile_cell)
        self.count = torch.bincount(tile_cell, minlength=num_cells)
        self.start = torch.cumsum(self.count, 0) - self.count
        self.present = self.count > 0
        self.decay = 1.0 - 1.0 / (window * int(self.present.sum()))
        self.trials = torch.zeros(num_cells, device=dev)
        self.wins = torch.zeros(num_cells, device=dev)
        self.warm = warm_cells & self.present
        self.warm_success, self.warm_outcomes, self.warm_cap = (
            warmup_success,
            warmup_outcomes,
            warmup_batch_share * warmup_outcomes,
        )
        self.warming = torch.full((), True, dtype=torch.bool, device=dev)
        self.warm_trials = torch.zeros((), device=dev)
        self.warm_wins = torch.zeros((), device=dev)

    def success_rate(self) -> torch.Tensor:
        return (self.wins + self.t * self.prior) / (self.trials + self.prior)

    def probabilities(self) -> torch.Tensor:
        p = self.success_rate()
        w = ((p + self.eps) ** (self.k * self.t) * (1 - p + self.eps) ** (self.k * (1 - self.t))).clamp(min=self.eps)
        logits = torch.where(self.present, torch.log(w + self.eps) / self.T, -math.inf)
        probs = torch.softmax(logits, 0)
        inside = probs * self.warm
        return torch.where(self.warming, inside / inside.sum().clamp(min=1e-12), probs)

    def draw(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` cells by success-guided weight and a tile uniformly within each: ((n,), (n,))."""
        cells = torch.multinomial(self.probabilities(), n, replacement=True)
        off = torch.minimum((torch.rand(n, device=cells.device) * self.count[cells]).long(), self.count[cells] - 1)
        return cells, self.tiles[self.start[cells] + off]

    def record(self, cells: torch.Tensor, success: torch.Tensor):
        """Finished episodes: the cells they started in and their outcomes (0 / 1)."""
        s = success.float()
        s = torch.where(torch.isfinite(s), s, 0.0)  # a non-finite outcome is a failure
        wt = torch.ones_like(s)
        n = wt.sum()
        new = torch.bincount(cells, weights=wt, minlength=self.num_cells)
        d = self.decay**n
        self.trials = self.trials * d + new
        self.wins = self.wins * d + torch.bincount(cells, weights=s * wt, minlength=self.num_cells)
        ours = self.warm[cells].float() * wt
        cnt = ours.sum()
        ours = ours * torch.clamp(self.warm_cap / cnt.clamp(min=1.0), max=1.0)
        cnt = ours.sum()
        d = (1.0 - 1.0 / self.warm_outcomes) ** cnt
        self.warm_trials = self.warm_trials * d + cnt
        self.warm_wins = self.warm_wins * d + (ours * s).sum()
        done = (self.warm_trials >= 0.9 * self.warm_outcomes) & (self.warm_wins >= self.warm_success * self.warm_trials)
        self.warming = self.warming & ~done

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("trials", "wins", "warming", "warm_trials", "warm_wins")}

    def load_state_dict(self, sd: dict):
        for k, v in sd.items():
            setattr(self, k, v.to(getattr(self, k).device).clone())
