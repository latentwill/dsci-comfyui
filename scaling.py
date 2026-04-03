# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Three strategies for smooth concept strength control:
  - SLERP: Spherical interpolation (norm-preserving rotation)
  - Ortho: Orthogonal projection decomposition (concept isolation)
  - V-Only: Value-only scaling via model attention patch
"""

import copy

import torch


def slerp(t: float, v0: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation between v0 and v1.

    Interpolates along the great circle on the hypersphere, preserving
    vector magnitude. Falls back to linear interpolation when vectors
    are nearly parallel (angle < 1e-6) to avoid division by zero.

    Args:
        t: Interpolation factor, 0.0 = v0, 1.0 = v1
        v0: Start vector(s), shape [..., D]
        v1: End vector(s), shape [..., D]

    Returns:
        Interpolated vector(s), same shape as inputs
    """
    v0_norm = torch.nn.functional.normalize(v0, dim=-1)
    v1_norm = torch.nn.functional.normalize(v1, dim=-1)

    dot = (v0_norm * v1_norm).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)

    # Fallback to lerp for near-parallel vectors
    sin_omega = torch.sin(omega)
    near_parallel = sin_omega.abs() < 1e-6

    # SLERP coefficients
    coeff_v0 = torch.sin((1.0 - t) * omega) / sin_omega
    coeff_v1 = torch.sin(t * omega) / sin_omega

    # Lerp coefficients for fallback
    coeff_v0 = torch.where(near_parallel, torch.ones_like(coeff_v0) * (1.0 - t), coeff_v0)
    coeff_v1 = torch.where(near_parallel, torch.ones_like(coeff_v1) * t, coeff_v1)

    # Interpolate direction, then scale magnitude
    mag = v0.norm(dim=-1, keepdim=True) * (1.0 - t) + v1.norm(dim=-1, keepdim=True) * t
    direction = coeff_v0 * v0_norm + coeff_v1 * v1_norm

    return direction * mag
