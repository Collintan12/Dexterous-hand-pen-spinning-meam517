"""Independent iCEM-inspired sampling utilities for the PhysX planner.

Reference: Pinneri et al., CoRL 2020, Sample-efficient Cross-Entropy Method
for Real-time Planning. https://github.com/martius-lab/iCEM
This is an adaptation, not vendored upstream code or a full reproduction.
Population is fixed because PhysX steps all preallocated environments.
"""

import math
import torch


def colored_noise(population, knots, joints, beta, *, device, dtype=torch.float32):
    """Gaussian noise with 1/f**beta power along the keyframe time dimension.

    DC uses the first nonzero frequency's weight. Normalize by the expected
    variance, not each trajectory's variance, preserving Gaussian samples.
    beta=0 yields white noise; all joint dimensions are independent.
    """
    white = torch.randn(population, knots, joints, device=device, dtype=dtype)
    if beta == 0:
        return white
    frequency = torch.fft.rfftfreq(knots, device=device, dtype=dtype).clamp(min=1 / knots)
    weights = frequency.pow(-beta / 2)
    power = weights.square()
    total_power = power[0] + 2 * power[1:].sum()
    if knots % 2 == 0:
        total_power -= power[-1]
    scale = torch.sqrt(total_power / knots)
    spectrum = torch.fft.rfft(white, dim=1) * weights[None, :, None]
    return torch.fft.irfft(spectrum, n=knots, dim=1) / scale


def sample_icem(mean, std, lo, hi, population, beta, retained=None, reuse_fraction=0.3):
    """Reserve slots 0 and 1 for baseline/mean and incumbent candidates."""
    noise = colored_noise(population, *mean.shape, beta, device=mean.device, dtype=mean.dtype)
    points = (mean + std * noise).clamp(lo, hi)
    if retained is not None and len(retained):
        count = min(math.ceil(len(retained) * reuse_fraction), population - 2)
        if count:
            points[2:2 + count] = retained[:count].clamp(lo, hi)
    return points
