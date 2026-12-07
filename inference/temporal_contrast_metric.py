"""CPU prototype for an input metric; not a deployed guidance scorer.

Given rows of D_x phi(x), remove directions that add identical perturbations
at every time index. The encoder and pooled output feature are unchanged.
This does not isolate moving objects, identify physical events, or prove physics.
"""
import math
import numpy as np


def temporal_contrast_grams(jacobian, input_shape, spatial_block=4096):
    """Return J J.T and J P_time J.T without subtracting nearly equal Grams.

    input_shape is (C,T,H,W), matching a flattened single-video BCTHW tensor.
    P_time removes each channel/pixel's constant-in-time perturbation mode.
    T/(T-1) restores the expected norm of an isotropic input perturbation after
    projection. This is a fixed scaling for fixed T, not data/PC calibration.
    """
    jac = np.asarray(jacobian)
    if (jac.ndim != 2 or jac.shape[0] < 1 or jac.dtype not in (np.float32, np.float64)
            or len(input_shape) != 4 or any(not isinstance(n, int) or n <= 0 for n in input_shape)):
        raise ValueError('Expected finite floating Jacobian rows and positive C,T,H,W')
    channels, frames, height, width = input_shape
    if frames < 2 or math.prod(input_shape) != jac.shape[1]:
        raise ValueError('Temporal contrast requires at least two frames and matching flattened shape')
    if not isinstance(spatial_block, int) or spatial_block <= 0 or not np.isfinite(jac).all():
        raise ValueError('Invalid block size or nonfinite Jacobian')
    rank = jac.shape[0]
    shaped = jac.reshape(rank, channels, frames, height * width)
    total = np.zeros((rank, rank), dtype=np.float64)
    static = np.zeros_like(total)
    contrast = np.zeros_like(total)
    for channel in range(channels):
        for start in range(0, height * width, spatial_block):
            block = shaped[:, channel, :, start:start+spatial_block].astype(np.float64)
            mean = block.mean(axis=1, keepdims=True)
            flat = block.reshape(rank, -1)
            total += flat @ flat.T
            constant = mean[:, 0] * math.sqrt(frames)
            static += constant @ constant.T
            centered = (block - mean).reshape(rank, -1)
            contrast += centered @ centered.T
    return dict(total=total, static=static, contrast=contrast,
        normalized_contrast=contrast * (frames / (frames - 1)),
        temporal_frames=frames, input_dimension=jac.shape[1],
        removed_input_dimensions=channels * height * width,
        retained_input_dimensions=channels * (frames - 1) * height * width,
        isotropic_norm_scaling=frames / (frames - 1))
