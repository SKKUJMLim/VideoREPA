"""Prototype of Jacobian-sensitivity and event-focused latent guidance.

Explicit approximations: a finite-difference Hutchinson estimate of the squared
Jacobian Frobenius norm (per output dimension), stop-gradient denoiser output,
uniform temporal sampling, and configurable low-resolution VAE decoding.
This energy is an experimental proxy, not a validated physics detector.
"""

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from diffusers import CogVideoXDDIMScheduler
from torch import nn
from torch.nn import functional as F


def validate_config(config):
    for name in ("strength", "difference_epsilon", "temporal_sigma", "backward_scale", "decode_scale"):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if any(config[k] <= 0 for k in ("difference_epsilon", "temporal_sigma", "backward_scale", "decode_scale")):
        raise ValueError("epsilon, sigma, backward scale, and decode scale must be positive")
    if config["decode_scale"] > 1 or config["crop_size"] % 16:
        raise ValueError("decode_scale must be <= 1 and crop_size divisible by 16")
    if config["world_frames"] < 6 or config["world_frames"] % 2:
        raise ValueError("world_frames must be even and at least 6")
    for name in ("difference_probes", "boundary_radius", "top_k"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["nms_radius"] < 0 or not 0 <= config["minimum_event_score"] <= 2:
        raise ValueError("invalid NMS radius or event-score threshold")
    if config["world_frames"] // 2 <= 2 * config["boundary_radius"]:
        raise ValueError("boundary window leaves no valid interior temporal tokens")
    if config["energy_reduction"] not in ("global", "local"):
        raise ValueError("energy_reduction must be global or local")
    if not config["guidance_steps"] or any(type(i) is not int or i < 0 for i in config["guidance_steps"]):
        raise ValueError("guidance_steps must be nonnegative, zero-based step indices")
    return config


def boundary_scores(features, radius=1):
    """features: [T,D]; compare means strictly before/after each temporal token."""
    scores = features.new_zeros(features.shape[0], dtype=torch.float32)
    for i in range(radius, len(features) - radius):
        left = features[i - radius : i].float().mean(0)
        right = features[i + 1 : i + radius + 1].float().mean(0)
        if left.norm() > 1e-8 and right.norm() > 1e-8:
            scores[i] = (1 - F.cosine_similarity(left, right, dim=0)).clamp(0, 2)
    return scores


def temporal_nms(scores, top_k, radius, minimum_score=0.0):
    """Stable tie-breaking; suppress candidates within radius of each chosen token."""
    candidates = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    selected = []
    for i in candidates:
        if float(scores[i]) <= minimum_score:
            break
        if all(abs(i - j) > radius for j in selected):
            selected.append(i)
            if len(selected) == top_k:
                break
    return selected


def gaussian_mask(positions, centers, sigma):
    if len(centers) == 0:
        return torch.zeros_like(positions)
    return torch.exp(-0.5 * ((positions[:, None] - centers[None, :]) / sigma).square()).amax(1)


def clean_estimate(sample, model_output, alpha, prediction_type):
    """Differentiate through x_t, treating the denoiser prediction as constant."""
    if prediction_type == "v_prediction":
        return alpha.sqrt() * sample - (1 - alpha).sqrt() * model_output.detach()
    if prediction_type == "epsilon":
        return (sample - (1 - alpha).sqrt() * model_output.detach()) / alpha.sqrt().clamp_min(1e-8)
    raise ValueError("Physics guidance supports v_prediction or epsilon DDIM checkpoints")


def sensitivity_energy(encoder, video, epsilon, probes, generator, reduction="global", weights=None):
    """E_r ||(f(x+eps*r)-f(x-eps*r))/(2*eps)||^2; r is Rademacher noise.

    encoder returns [B,T,P,D]. E is normalized by output dimension. Global pools
    T and P before measuring sensitivity, matching the original slide design.
    Local pools only P and weights temporal energies, an optional ablation.
    Epsilon is measured in normalized RGB units, not latent units.
    """
    energy = video.new_zeros((), dtype=torch.float32)
    for _ in range(probes):
        direction = torch.randint(0, 2, video.shape, device=video.device, generator=generator)
        direction = direction.to(video.dtype).mul(2).sub(1)
        positive = encoder(video + epsilon * direction)
        negative = encoder(video - epsilon * direction)
        difference = (positive.float() - negative.float()) / (2 * epsilon)
        if reduction == "global":
            energy = energy + difference.mean((1, 2)).square().mean()
        else:
            per_time = difference.mean(2).square().mean(-1)
            energy = energy + (per_time * weights[None]).sum() / weights.sum().clamp_min(1e-12)
    return energy / probes


def decode_with_cpu_offload(pipe, clean):
    """Offload saved activations and causal caches to CPU without detaching gradients.

    The original decoder forward is restored immediately. No model weights or
    vendored Diffusers source are changed. This trades host memory and transfers
    for GPU memory and retains gradients across temporal chunk boundaries.
    """
    decoder = getattr(pipe.vae, "decoder", None)
    if decoder is None:
        return pipe.decode_latents(clean)
    original_forward = decoder.forward

    def move_cache(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move_cache(item, device) for key, item in value.items()}
        return value

    def chunk(*args, **kwargs):
        # Keep inter-chunk causal state on CPU, preserving the autograd graph.
        kwargs["conv_cache"] = move_cache(kwargs.get("conv_cache"), args[0].device)
        decoded, cache = original_forward(*args, **kwargs)
        return decoded, move_cache(cache, "cpu")

    decoder.forward = chunk
    try:
        with torch.autograd.graph.save_on_cpu():
            return pipe.decode_latents(clean)
    finally:
        decoder.forward = original_forward


class VJEPA2Tokens(nn.Module):
    """Frozen official ViT-L encoder, using differentiable evaluation preprocessing."""

    def __init__(self, root, config, device):
        super().__init__()
        source = root / config["world_source"]
        checkpoint = root / config["world_checkpoint"]
        if not checkpoint.is_file() or not (source / "src/models/vision_transformer.py").is_file():
            raise FileNotFoundError("Run python inference/download_physics_encoder.py first")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if revision != config["world_revision"]:
            raise ValueError("V-JEPA2 source revision differs from physics_guidance.json")
        if "src" in sys.modules and Path(sys.modules["src"].__file__).parent != source / "src":
            raise RuntimeError("Another package named src is already loaded; use a fresh process")
        sys.path.insert(0, str(source))
        from src.models.vision_transformer import vit_large

        self.encoder = vit_large(
            img_size=(256, 256),
            num_frames=64,
            tubelet_size=2,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            use_rope=True,
            use_activation_checkpointing=True,
        )
        # This is the official Meta checkpoint, which also contains training state.
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        weights = {}
        for key, value in state["target_encoder"].items():
            key = key.removeprefix("module.").removeprefix("backbone.")
            if key != "pos_embed":
                weights[key] = value
        self.encoder.load_state_dict(weights, strict=True)
        del state, weights
        self.encoder.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        self.frames = config["world_frames"]
        self.crop_size = config["crop_size"]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1))
        self.provenance = {
            "source_revision": revision,
            "checkpoint": str(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "architecture": "V-JEPA2 ViT-L/16",
            "checkpoint_key": "target_encoder",
            "dtype": "float32",
            "device": str(device),
        }
        metadata = checkpoint.with_suffix(".provenance.json")
        if metadata.is_file():
            self.provenance["download"] = json.loads(metadata.read_text())

    def preprocess(self, decoded):
        # decoded: [B,3,F,H,W] in [-1,1]. No PIL/NumPy conversion or detach here.
        b, c, frames, h, w = decoded.shape
        indices = torch.linspace(0, frames - 1, self.frames, device=decoded.device).round().long()
        video = decoded.index_select(2, indices).float().add(1).div(2).clamp(0, 1)
        video = video.permute(0, 2, 1, 3, 4).reshape(b * self.frames, c, h, w)
        short_side = int(self.crop_size * 256 / 224)
        size = (short_side, int(w * short_side / h)) if h <= w else (int(h * short_side / w), short_side)
        video = F.interpolate(video, size=size, mode="bilinear", align_corners=False)
        top, left = (size[0] - self.crop_size) // 2, (size[1] - self.crop_size) // 2
        video = video[:, :, top : top + self.crop_size, left : left + self.crop_size]
        video = video.reshape(b, self.frames, c, self.crop_size, self.crop_size).permute(0, 2, 1, 3, 4)
        video = video.to(self.mean.device)
        return (video - self.mean) / self.std, indices

    def forward(self, video):
        tokens = self.encoder(video)
        b, _, frames, h, w = video.shape
        return tokens.reshape(b, frames // 2, (h // 16) * (w // 16), -1)


class PhysicsGuidance:
    def __init__(self, pipe, encoder, config, mode, output_dir):
        self.pipe, self.encoder, self.config, self.mode = pipe, encoder, validate_config(config), mode
        self.output_dir = output_dir
        self.step_index = 0
        self.records = []

    def start_sample(self, index, seed):
        self.step_index, self.records, self.seed = 0, [], seed
        self.log_path = self.output_dir / f"guidance_prompt_{index:03d}_seed_{seed}.jsonl"

    def update(self, scheduler, sample, model_output, timestep, previous):
        index = self.step_index
        self.step_index += 1
        cfg = self.config
        if cfg["strength"] == 0 or index not in cfg["guidance_steps"]:
            return previous
        started = time.perf_counter()
        original_vae_dtype = self.pipe.vae.dtype
        # Keep the backward path in FP32; restore baseline precision before final decoding.
        if original_vae_dtype != torch.float32:
            self.pipe.vae.to(dtype=torch.float32)
        with torch.inference_mode(False), torch.enable_grad():
            noisy = sample.detach().clone().float().requires_grad_(True)
            prediction = model_output.detach().clone().float()
            alpha = scheduler.alphas_cumprod[int(timestep)].to(noisy.device, torch.float32)
            clean = clean_estimate(noisy, prediction, alpha, scheduler.config.prediction_type)
            b, frames, c, h, w = clean.shape
            if cfg["decode_scale"] != 1:
                size = (max(2, round(h * cfg["decode_scale"])), max(2, round(w * cfg["decode_scale"])))
                clean = F.interpolate(
                    clean.reshape(b * frames, c, h, w), size=size, mode="bilinear", align_corners=False
                )
                clean = clean.reshape(b, frames, c, *size)
            decoded = decode_with_cpu_offload(self.pipe, clean.to(self.pipe.vae.dtype))
            video, sampled_frames = self.encoder.preprocess(decoded)
            with torch.no_grad():
                tokens = self.encoder(video.detach())
                temporal = tokens.mean(2)[0]
                scores = boundary_scores(temporal, cfg["boundary_radius"])
                selected = temporal_nms(scores, cfg["top_k"], cfg["nms_radius"], cfg["minimum_event_score"])
                centers = sampled_frames.float().to(video.device).reshape(-1, 2).mean(1) / (decoded.shape[2] - 1)
                sigma = cfg["temporal_sigma"] * (centers[1] - centers[0])
                if self.mode == "global-guidance":
                    latent_mask = noisy.new_ones(frames)
                    token_mask = centers.new_ones(len(centers))
                else:
                    event_centers = centers[selected]
                    latent_mask = gaussian_mask(
                        torch.linspace(0, 1, frames, device=centers.device), event_centers, sigma
                    )
                    token_mask = gaussian_mask(centers, event_centers, sigma)
            record = {
                "step_index": index,
                "timestep": int(timestep),
                "selected_temporal_tokens": selected,
                "selected_video_frames": [float(sampled_frames.float().reshape(-1, 2).mean(1)[i]) for i in selected],
                "boundary_scores": scores.tolist(),
                "latent_mask": latent_mask.tolist(),
            }
            if not bool(latent_mask.any()):
                record.update(status="skipped_no_events", energy=None)
                updated = previous
            else:
                probe_seed = (cfg["probe_seed"] + self.seed * 1000 + index) % (2**63)
                generator = torch.Generator(device=video.device).manual_seed(probe_seed)
                energy = sensitivity_energy(
                    self.encoder,
                    video,
                    cfg["difference_epsilon"],
                    cfg["difference_probes"],
                    generator,
                    cfg["energy_reduction"],
                    token_mask,
                )
                if not torch.isfinite(energy):
                    raise FloatingPointError("Nonfinite Jacobian sensitivity energy")
                grad = torch.autograd.grad(energy * cfg["backward_scale"], noisy)[0].float() / cfg["backward_scale"]
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("Nonfinite guidance gradient; inspect backward_scale/precision")
                rms = grad.square().mean().sqrt()
                mask = latent_mask.to(grad.device).view(1, frames, 1, 1, 1)
                delta = cfg["strength"] * mask * grad / rms.clamp_min(1e-12)
                updated = (previous.float() - delta).to(previous.dtype).detach()
                effective_rms = (updated.float() - previous.float()).square().mean().sqrt()
                record.update(
                    status="applied" if effective_rms > 0 else "skipped_zero_effective_update",
                    energy=float(energy.detach()),
                    gradient_rms=float(rms),
                    update_rms=float(delta.square().mean().sqrt()),
                    effective_update_rms=float(effective_rms),
                    probe_seed=probe_seed,
                )
        if original_vae_dtype != torch.float32:
            self.pipe.vae.to(dtype=original_vae_dtype)
        # The VAE was used between transformer steps; release its model-offload hook.
        for hook in getattr(self.pipe, "_all_hooks", []):
            if hook.model is self.pipe.vae:
                hook.offload()
        record["seconds"] = time.perf_counter() - started
        self.records.append(record)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Physics step {index}: {record['status']}, energy={record['energy']}", flush=True)
        return updated


class PhysicsGuidedDDIMScheduler(CogVideoXDDIMScheduler):
    """DDIM's ordinary step followed by an explicitly logged latent correction."""

    def step(
        self,
        model_output,
        timestep,
        sample,
        eta=0.0,
        use_clipped_model_output=False,
        generator=None,
        variance_noise=None,
        return_dict=True,
    ):
        output = super().step(
            model_output,
            timestep,
            sample,
            eta=eta,
            use_clipped_model_output=use_clipped_model_output,
            generator=generator,
            variance_noise=variance_noise,
            return_dict=True,
        )
        output.prev_sample = self.physics_guidance.update(self, sample, model_output, timestep, output.prev_sample)
        return output if return_dict else (output.prev_sample, output.pred_original_sample)
