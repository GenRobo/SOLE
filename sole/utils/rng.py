"""The random-number streams a training checkpoint keeps, so a resumed run continues them."""

from __future__ import annotations

import torch


def rng_state() -> dict:
    """The torch CPU and CUDA generators' states."""
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(rng: dict) -> None:
    """Restore rng_state()'s streams. torch.set_rng_state and torch.cuda.set_rng_state_all take CPU byte tensors only,
    and a checkpoint loaded with torch.load(map_location=<a GPU>) has them on the GPU."""
    torch.set_rng_state(rng["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
