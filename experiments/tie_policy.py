"""Routing rule for the reward-tie experiment (no ML dependencies)."""

from math import isfinite
from statistics import pstdev


def loss_weights(mode, rewards, *, threshold=1e-6, sft_weight=0.1):
    """Return (preference weight, supervised weight); never invent a preference."""
    if threshold < 0 or sft_weight <= 0:
        raise ValueError("threshold must be nonnegative and sft_weight positive")
    if mode not in {"sft", "grpo", "mixed", "fallback"}:
        raise ValueError(f"Unknown mode: {mode}")
    if not all(isfinite(r) for r in rewards):
        raise ValueError("Rewards must be finite")
    usable = len(rewards) >= 2 and pstdev(rewards) > threshold
    if mode == "sft":
        return 0.0, 1.0
    if mode == "grpo":
        return float(usable), 0.0
    if mode == "mixed":
        return float(usable), sft_weight
    return (1.0, 0.0) if usable else (0.0, sft_weight)
