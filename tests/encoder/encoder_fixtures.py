"""Helpers of the encoder unit tests: the released encoders when data/ has them."""

import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def released_encoder(name: str) -> str:
    p = os.path.join(REPO, "data", "models", f"encoder_{name}.pt")
    if not os.path.exists(p):
        pytest.skip(f"{p} not found")
    return p
