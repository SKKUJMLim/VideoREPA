"""Generate original CogVideoX-2B/5B videos and record experiment metadata.

From the repository root, after activating T2V_cogvideox:
    CUDA_VISIBLE_DEVICES=0 python inference/cogvideox_baseline.py --limit 1
    CUDA_VISIBLE_DEVICES=0 python inference/cogvideox_baseline.py --seeds 42 43 44

The included fixed, detailed prompts are development examples, not an official benchmark.
2B uses FP16; 5B uses BF16. Defaults use the checkpoint scheduler, 50 steps,
49 frames at 720x480, constant CFG=6, and MP4 export at 8 fps.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "inference/configs/cogvideox_2b_baseline.json"


def checkpoint_profile(config):
    """Keep checkpoint family, recorded method and inference dtype consistent."""
    name = config["model_id"].rsplit("/", 1)[-1].lower()
    profiles = {"cogvideox-2b": ("2b", "float16"), "cogvideox-5b": ("5b", "bfloat16")}
    if name not in profiles:
        raise ValueError(f"Unsupported checkpoint family: {name}")
    variant, default_dtype = profiles[name]
    dtype = config.get("dtype", default_dtype)
    allowed = ("bfloat16", "float16") if variant == "5b" else ("float16",)
    if dtype not in allowed:
        raise ValueError(f"Unsupported {name} precision: {dtype}")
    return variant, dtype


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", choices=["baseline", "videorepa", "global-guidance", "event-guidance", "cogvideo-rollout", "checked-rollout", "jepa-spectral"], default="baseline")
    parser.add_argument("--lora-path", type=Path, help="Pinned official VideoREPA-5B adapter directory")
    parser.add_argument("--physics-config", type=Path, default=ROOT / "inference/configs/physics_guidance.json")
    parser.add_argument("--world-device", help="Optional separate device for V-JEPA2, e.g. cuda:1")
    parser.add_argument("--physics-strength", type=float, help="Override normalized latent update strength")
    parser.add_argument("--guidance-steps", nargs="+", type=int, help="Zero-based denoising step indices to guide")
    parser.add_argument("--prompt", help="Use one exact prompt instead of the prompts file")
    parser.add_argument(
        "--prompts-file", type=Path, help="Read exact prompts, one per line; paths are relative to the repository root"
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int, help="Override steps; use 50 for baseline measurements")
    parser.add_argument("--limit", type=int, help="Use the first N prompts")
    parser.add_argument("--device", default="cuda:0", help="Device index within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--gpu-memory-fraction", type=float, help="Optional PyTorch allocator limit on the generator GPU")
    parser.add_argument("--offload", choices=["model", "sequential", "none"], default="model")
    parser.add_argument("--output-dir", type=Path, help="New directory; existing directories are never overwritten")
    args = parser.parse_args()
    if args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1:
        parser.error("gpu-memory-fraction must be in (0,1]")
    if args.prompt is not None and args.prompts_file is not None:
        parser.error("choose --prompt or --prompts-file, not both")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.prompts_file is not None:
        config["prompts_file"] = str(args.prompts_file)
        config["prompt_protocol"] = "custom_file_exact"
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.steps is not None:
        config["num_inference_steps"] = args.steps
    if config["num_inference_steps"] < 1 or config["fps"] < 1:
        parser.error("steps and fps must be positive")
    if (config["height"], config["width"], config["num_frames"]) != (480, 720, 49):
        parser.error("This baseline uses CogVideoX's native 720x480 resolution and 49 frames")
    if not config["seeds"] or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in config["seeds"]):
        parser.error("seeds must be integers in [0, 2**63)")
    if len(set(config["seeds"])) != len(config["seeds"]):
        parser.error("duplicate seeds would overwrite samples")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.prompt is not None:
        prompts = [args.prompt.strip()]
        config["prompt_protocol"] = "custom_prompt_exact"
    else:
        prompts = [
            line.strip()
            for line in (ROOT / config["prompts_file"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if args.limit is not None:
        prompts = prompts[: args.limit]
    if not prompts or any(not prompt for prompt in prompts):
        parser.error("at least one nonempty prompt is required")
    if args.method == "videorepa" and args.lora_path is None:
        parser.error("VideoREPA requires --lora-path")
    if args.method == "videorepa" and checkpoint_profile(config)[0] != "5b":
        parser.error("The released adapter is for CogVideoX-5B")
    if args.method not in ("baseline", "videorepa") and args.offload == "sequential":
        parser.error("Physics guidance supports model CPU offload or no offload, not sequential offload")
    return args, config, prompts


def main():
    args, config, prompts = parse_args()
    model_variant, dtype_name = checkpoint_profile(config)
    model_path = ROOT / config["model_path"]
    source = model_path / "baseline_source.json"
    if not source.is_file():
        raise SystemExit("Download the pinned checkpoint first: python inference/download_cogvideox_baseline.py")
    provenance = json.loads(source.read_text())
    if provenance != {"repo_id": config["model_id"], "revision": config["revision"]}:
        raise SystemExit("Checkpoint source does not match the configured model and revision")

    import diffusers
    import torch
    from diffusers import CogVideoXPipeline, CogVideoXDDIMScheduler, CogVideoXDPMScheduler
    from diffusers.utils import export_to_video

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this runner")
    torch.cuda.set_device(device)
    if args.gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run_dir = args.output_dir or ROOT / f"runs/cogvideox-{model_variant}" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    versions = {
        name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers", "accelerate")
    }
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = {
        "status": "loading",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": f"original_cogvideox_{model_variant}" if args.method == "baseline" else args.method,
        "config": config,
        "prompts": prompts,
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "checkpoint_source": provenance,
        "dtype": dtype_name,
        "offload": args.offload,
        "device": str(device),
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "gpu": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_runtime": torch.version.cuda,
        "python_version": platform.python_version(),
        "allow_tf32": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "versions": versions,
        "diffusers_source": diffusers.__file__,
        "repository_commit": git.stdout.strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generator_device": "cpu",
        "vae_slicing": True,
        "vae_tiling": True,
        "samples": [],
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        load_started = time.perf_counter()
        if args.method == "videorepa":
            from videorepa_5b import load_videorepa_5b
            pipe, adapter = load_videorepa_5b(model_path, args.lora_path, getattr(torch, dtype_name))
            manifest['videorepa'] = adapter
            manifest['method'] = 'videorepa_5b'
        else:
            pipe = CogVideoXPipeline.from_pretrained(str(model_path), torch_dtype=getattr(torch, dtype_name), local_files_only=True)
        scheduler_name = config.get("scheduler", "checkpoint")
        if scheduler_name not in ("checkpoint", "ddim", "dpm"):
            raise ValueError(f"Unknown scheduler: {scheduler_name}")
        if scheduler_name != "checkpoint":
            scheduler_cls = {"ddim": CogVideoXDDIMScheduler, "dpm": CogVideoXDPMScheduler}[scheduler_name]
            pipe.scheduler = scheduler_cls.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
            component.eval().requires_grad_(False)
        if args.offload == "model":
            pipe.enable_model_cpu_offload(device=device)
        elif args.offload == "sequential":
            pipe.enable_sequential_cpu_offload(device=device)
        else:
            pipe.to(device)
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        physics = None
        callback_kwargs = {}
        if args.method not in ("baseline", "videorepa"):
            from physics_guidance import (
                PhysicsGuidance,
                PhysicsGuidedDDIMScheduler,
                VJEPA2Tokens,
                validate_config,
            )

            physics_config = json.loads(args.physics_config.read_text())
            if args.physics_strength is not None:
                physics_config["strength"] = args.physics_strength
            if args.guidance_steps is not None:
                physics_config["guidance_steps"] = args.guidance_steps
            validate_config(physics_config)
            if max(physics_config["guidance_steps"]) >= config["num_inference_steps"]:
                raise ValueError("A guidance step is outside the configured sampling schedule")
            if args.method not in ("cogvideo-rollout", "checked-rollout", "jepa-spectral") and type(pipe.scheduler).__name__ != "CogVideoXDDIMScheduler":
                raise ValueError("The physics prototype currently supports the native DDIM scheduler only")
            encoder = VJEPA2Tokens(ROOT, physics_config, torch.device(args.world_device or args.device))
            if args.method in ("cogvideo-rollout", "checked-rollout", "jepa-spectral"):
                from cogvideo_rollout_guidance import CogVideoRolloutGuidance

                if args.method == "jepa-spectral":
                    from jepa_spectral_guidance import JEPASpectralGuidance
                    physics_class = JEPASpectralGuidance
                elif args.method == "checked-rollout":
                    from checked_rollout_guidance import CheckedRolloutGuidance
                    physics_class = CheckedRolloutGuidance
                else:
                    physics_class = CogVideoRolloutGuidance
                physics = physics_class(pipe, encoder, physics_config, run_dir, config)
                callback_kwargs = {
                    "callback_on_step_end": physics,
                    "callback_on_step_end_tensor_inputs": ["latents", "prompt_embeds", "negative_prompt_embeds"],
                }
            else:
                # CPU-offload saved activations; block checkpoints retain GPU causal caches.
                pipe.vae.disable_gradient_checkpointing()
                physics = PhysicsGuidance(pipe, encoder, physics_config, args.method, run_dir)
                pipe.scheduler = PhysicsGuidedDDIMScheduler.from_config(pipe.scheduler.config)
                pipe.scheduler.physics_guidance = physics
            manifest["physics"] = {
                "config": physics_config,
                "encoder": encoder.provenance,
                "guidance_source_sha256": hashlib.sha256(
                    (ROOT / "inference/physics_guidance.py").read_bytes()
                ).hexdigest(),
                "energy": "finite_difference_rademacher_squared_jacobian_frobenius_per_output_dimension",
                "differentiate_denoiser": False,
                "guidance_vae_dtype": "float32 (restored to baseline dtype after each correction)",
                "vae_memory_strategy": "saved activations and differentiable causal caches offloaded to CPU",
                "gradient_normalization": "RMS before temporal masking",
                "latent_update": "DDIM(x_t) - strength * temporal_mask * normalized_gradient",
                "prototype": True,
            }
            if args.method in ("cogvideo-rollout", "checked-rollout", "jepa-spectral"):
                manifest["physics"].update(
                    energy="upstream_one_sided_gaussian_fd_pooled_sensitivity",
                    method_family="CogVideo reference rollout adapter",
                    guidance_vae_dtype=f"baseline {dtype_name}; forward only",
                    vae_memory_strategy="no backward graph",
                    gradient_normalization="upstream per-sample RMS, then scale by current latent RMS",
                    latent_update="post-step latent minus scale * latent_RMS * normalized directional FD estimate",
                    upstream=json.loads((ROOT / "inference/reference/provenance.json").read_text()),
                    adaptation="Explicit scheduler/constant CFG and native FP32 encoder; full-frame resize; no bitwise legacy equivalence claim",
                    rollout_scheduler=type(pipe.scheduler).__name__,
                    rollout_state="DPM previous clean prediction and cloned main generator state" if type(pipe.scheduler) is CogVideoXDPMScheduler else "deterministic DDIM",
                    adapter_sha256=hashlib.sha256((ROOT / "inference/cogvideo_rollout_guidance.py").read_bytes()).hexdigest(),
                    reference_sha256=hashlib.sha256((ROOT / "inference/reference/cogvideo_guidance.py").read_bytes()).hexdigest(),
                )
                if args.method == "checked-rollout":
                    manifest["physics"].update(
                        method_family="Experimental bounded rollout with separate-probe energy acceptance",
                        checked_source_sha256=hashlib.sha256((ROOT / "inference/checked_rollout_guidance.py").read_bytes()).hexdigest(),
                        latent_update="Backtrack relative-RMS candidates; apply only if fit and separate-probe energies both decrease; otherwise preserve latent",
                        acceptance_is_physics_validation=False,
                    )
                if args.method == "jepa-spectral":
                    manifest["physics"].update(
                        energy="negative_complete_pooled_jacobian_nonnull_log_singular_value_sum",
                        method_family="JEPA-SCORE pooled adaptation; bidirectional energy-tested latent proposals",
                        spectral_source_sha256=hashlib.sha256((ROOT/"inference/jepa_spectral_guidance.py").read_bytes()).hexdigest(),
                        latent_update="Evaluate both signs of normalized epsilon CFG residual; accept only strict spectral energy decrease",
                        encoder_derivatives="All 1024 FP32 reverse-AD rows; FP64 Gram; remove structural LayerNorm null; 1023 singular values",
                        latent_gradient="Not computed; derivative-free bounded search",
                        gradient_normalization=None,
                        proposal_normalization="RMS-normalized epsilon CFG residual; update scaled by current latent RMS",
                        acceptance_is_physics_validation=False,
                    )
            else:
                manifest["physics"]["method_family"] = "experimental direct-autograd prototype; not original CogVideo/DynamiCrafter"
        torch.cuda.synchronize(device)
        manifest.update(
            load_seconds=time.perf_counter() - load_started,
            scheduler_class=type(pipe.scheduler).__name__,
            scheduler_config=dict(pipe.scheduler.config),
            pipeline_class=type(pipe).__name__,
            status="running",
        )
        # Fail on truncation instead of silently changing an experiment's prompt.
        for prompt in prompts:
            if len(pipe.tokenizer(prompt).input_ids) > 226:
                raise ValueError("Prompt exceeds CogVideoX's 226-token limit; shorten it explicitly")
        write_json(manifest_path, manifest)
        for index, prompt in enumerate(prompts):
            for seed in config["seeds"]:
                filename = f"prompt_{index:03d}_seed_{seed}.mp4"
                print(f"Generating {filename}: {prompt}", flush=True)
                torch.manual_seed(seed)
                torch.cuda.reset_peak_memory_stats(device)
                if physics is not None and encoder.mean.device.type == "cuda" and encoder.mean.device != device:
                    torch.cuda.reset_peak_memory_stats(encoder.mean.device)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                if physics is not None:
                    physics.start_sample(index, seed)
                with torch.no_grad():
                    frames = pipe(
                        prompt=prompt,
                        height=config["height"],
                        width=config["width"],
                        num_frames=config["num_frames"],
                        num_inference_steps=config["num_inference_steps"],
                        guidance_scale=config["guidance_scale"],
                        use_dynamic_cfg=config["use_dynamic_cfg"],
                        num_videos_per_prompt=1,
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                        **callback_kwargs,
                    ).frames[0]
                torch.cuda.synchronize(device)
                generation_seconds = time.perf_counter() - started
                peak_allocated = torch.cuda.max_memory_allocated(device)
                peak_reserved = torch.cuda.max_memory_reserved(device)
                if len(frames) != config["num_frames"]:
                    raise RuntimeError(f"Expected {config['num_frames']} frames, received {len(frames)}")
                export_started = time.perf_counter()
                export_to_video(frames, str(run_dir / filename), fps=config["fps"])
                manifest["samples"].append(
                    {
                        "file": filename,
                        "prompt": prompt,
                        "seed": seed,
                        "num_frames": len(frames),
                        "generation_seconds": generation_seconds,
                        "export_seconds": time.perf_counter() - export_started,
                        "peak_allocated_bytes": peak_allocated,
                        "peak_reserved_bytes": peak_reserved,
                        "sha256": hashlib.sha256((run_dir / filename).read_bytes()).hexdigest(),
                        **(
                            {
                                "guidance_log": physics.log_path.name,
                                "applied_guidance_steps": sum(r["status"] == "applied" for r in physics.records),
                                "world_encoder_peak_allocated_bytes": torch.cuda.max_memory_allocated(
                                    encoder.mean.device
                                )
                                if encoder.mean.device.type == "cuda"
                                else None,
                            }
                            if physics is not None
                            else {}
                        ),
                    }
                )
                write_json(manifest_path, manifest)
                print(f"Saved {run_dir / filename} ({generation_seconds:.1f}s)", flush=True)
        manifest["status"] = "complete"
    except KeyboardInterrupt:
        manifest.update(status="interrupted", error="KeyboardInterrupt")
        raise
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
