"""Shared neural network architectures and loss helpers for the unified monorepo."""

from architectures.model00_v9 import (
    RMSNorm,
    FastMHA,
    MultiScaleTemporalFrontEnd,
    AdaptiveGatedReadoutHead,
    InvertedCustomTransformer,
    EncoderDecoderTransformer,
    make_adam_optimizer,
    compute_peak_aware_composite_loss,
    compute_composite_forecast_loss,
    get_orthogonal_reg_multiplier,
    compute_orthogonal_penalty,
)

__all__ = [
    "RMSNorm",
    "FastMHA",
    "MultiScaleTemporalFrontEnd",
    "AdaptiveGatedReadoutHead",
    "InvertedCustomTransformer",
    "EncoderDecoderTransformer",
    "make_adam_optimizer",
    "compute_peak_aware_composite_loss",
    "compute_composite_forecast_loss",
    "get_orthogonal_reg_multiplier",
    "compute_orthogonal_penalty",
]
