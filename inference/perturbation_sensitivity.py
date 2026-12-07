"""Forward-only directional sensitivity of frozen pooled encoder features.

This is a Frobenius-type objective, not the JEPA log-volume density score.
Input directions have unit RMS; the denominator uses the actual post-addition
perturbation norm, including FP32 rounding. No input clamping is performed.
"""
import math
import torch


def fixed_probes(shape, seed, count, device, dtype=torch.float32):
    if count < 1:
        raise ValueError('At least one probe required')
    generator = torch.Generator(device=device).manual_seed(seed)
    probes = []
    for _ in range(count):
        r = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        probes.append(r / r.square().mean().sqrt())
    return probes


def directional_energy(base, perturbed, displacement):
    denominator = displacement.double().square().sum()
    if denominator <= 0 or not torch.isfinite(denominator):
        raise ValueError('Invalid or numerically vanished perturbation')
    result = (perturbed.double() - base.double()).square().sum() / denominator
    if not torch.isfinite(result):
        raise FloatingPointError('Nonfinite perturbation sensitivity')
    return float(result)


@torch.no_grad()
def evaluate_probe(feature, x, base, probe, epsilon):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Positive finite epsilon required')
    perturbed = x + epsilon * probe
    displacement = perturbed - x
    y = feature(perturbed)
    return dict(energy=directional_energy(base, y, displacement),
        actual_input_rms=float(displacement.double().square().mean().sqrt()),
        output_difference_norm=float((y.double()-base.double()).norm()))
