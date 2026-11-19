# Guidance implementation audit — 2026-11-17

## Finding

The severe artifacts in the strengthened VideoREPA run are results of an **experimental direct-autograd implementation**, not a reproduction of the user's earlier CogVideo or DynamiCrafter implementations. Treating the three as interchangeable guidance implementations, and interpreting the damaged videos as evidence about the earlier method, was incorrect. Increasing the prototype's strength and frequency before validating this distinction was also an experimental-design error.

This audit confirms implementation differences. It does **not** establish a single arithmetic bug as the cause of every artifact. The direct-autograd path's gradient formula passes its existing mathematical tests; those tests do not establish equivalence to the earlier implementations or usefulness as physics guidance. [The prior method review](METHOD_REVIEW.md) already documented several differences; that distinction should have governed the subsequent experiment and report.

## Pinned sources

- [CogVideo physics guidance](https://github.com/SKKUJMLim/CogVideo/blob/7256c9046f485ed641af760d912275dac4a02090/inference/physics_guidance.py), commit `7256c9046f485ed641af760d912275dac4a02090`.
- [DynamiCrafter active DDIM sampler](https://github.com/SKKUJMLim/DynamiCrafter/blob/785fc31818fe90d6d0814771138150eb0f07086f/lvdm/models/samplers/ddim.py), commit `785fc31818fe90d6d0814771138150eb0f07086f`.
- [DynamiCrafter active inference configuration](https://github.com/SKKUJMLim/DynamiCrafter/blob/785fc31818fe90d6d0814771138150eb0f07086f/scripts/evaluation/inference.py) imports that sampler. Other `ddim_hutch*` variants exist but are not the active default in this file.
- Current [direct-autograd implementation](physics_guidance.py) and [strong-run report](../runs/videophy-guidance-strong/20261117T100118132430Z/README.md).

The working copy in the separate CogVideo directory has local modifications. This audit reads pinned remote code and does not overwrite that working copy.

## Material differences

| Aspect | Earlier CogVideo | Active DynamiCrafter | VideoREPA prototype that produced artifacts |
|---|---|---|---|
| Video evaluated | Full remaining-step rollout to final video, by default | Decode predicted clean latent | Decode clean estimate with denoiser output detached |
| Guidance direction | Central finite differences in random latent directions | One-sided derivative along normalized denoiser-score direction; rank-one projection | Dense autograd through VAE and encoder |
| Update variable | Post-step latent; evaluate perturbations of that same latent via future rollout | Modify `pred_x0`, then construct DDIM previous latent | Differentiate with respect to current noisy latent, directly subtract from DDIM previous latent |
| Update size | `scale * latent_RMS * normalized_gradient` per sample | `lambda * directional_derivative * normalized_direction` | `strength * normalized_gradient`, absolute RMS, then temporal mask |
| Spatial preprocessing | Resize entire frame to 256×256 with antialiasing | Short-side resize and center crop with antialiasing | Half-resolution latent decode, resize short side, center crop without antialiasing |
| Feature selection | Pooled default; optional token/motion top-k | Active config uses `motion_topk` | Globally pooled sensitivity plus temporal-boundary gradient mask |
| Probe convention | Gaussian, RMS normalized, one-sided pixel FD | Gaussian, L2 normalized, one-sided pixel FD | Rademacher, central pixel FD |
| Schedule example | CLI default starts at 20 with interval 10 | Active config progress 0.7–1.0, every 4 reverse-index steps | Strong run indices 10,14,…,46 |

The same numerical `0.1` is not the same intervention across these implementations. In particular, the prototype normalizes away raw gradient magnitude and applies a fixed absolute RMS correction, while DynamiCrafter retains the directional derivative magnitude. The prototype's temporal event mask is also not the earlier motion/token top-k objective.

The prototype transfers a gradient evaluated with respect to `x_t` to `x_(t-1)` without differentiating the intervening denoiser/scheduler map. That is an explicit heuristic, not the same derivative as CogVideo's final-rollout objective. The concentrated central artifacts are consistent with direct optimization through a center-cropped encoder, but a controlled ablation is needed to identify the contribution of each difference. Center cropping alone is not an implementation error: the active DynamiCrafter preprocessing also uses it, with a very different projected correction.

## Correction and verification

A separate `--method cogvideo-rollout` path now uses [the pinned upstream correction core](reference/cogvideo_guidance.py). Its only vendor edit is making optional HF imports lazy. [Provenance](reference/provenance.json) records the upstream SHA-256; the Apache license is preserved. The [adapter](cogvideo_rollout_guidance.py) retains upstream energy calculation, shared probes, latent finite differences, relative per-sample RMS scaling, and full-frame preprocessing.

The adapter uses the existing native FP32 V-JEPA2 encoder, full-resolution forward VAE decode, and deterministic constant-CFG DDIM matched to the current baseline. These are explicit adaptations, so this is **not** a claim of bitwise reproduction of the legacy HF FP16/DPM/dynamic-CFG CLI. The untouched upstream DPM rollout draws stochastic noise and tries to recover dynamic CFG from the callback value; the adapter avoids those issues by supporting only the controlled native DDIM/constant-CFG setup.

Four focused CPU regression tests pass: (1) correct continuation after the callback timestep with exact CFG and no main RNG/input/scheduler mutation; (2) upstream per-sample relative scaling and descent on a known quadratic using shared probes; (3) invalid-energy preservation; (4) zero-strength bypass. The eight prior prototype tests also pass. Passing these tests does not certify physical quality.

[GPU 1 audit experiment](../runs/guidance-reference-audit/20261117T122552323191Z/experiment.json): regenerated the same bounce baseline, then ran the reference correction at strength 0.1 and the same ten step indices as the failed strong run. One latent direction follows the upstream class default (the CLI default is four). This changes an implementation family, not one isolated factor.

## Completed video check

Both new videos completed on physical GPU 1. [Three-column comparison](../runs/guidance-reference-audit/20261117T122552323191Z/comparison.mp4), left to right: baseline, failed direct-autograd prototype, CogVideo rollout reference. The prompt is `Ball bounces off the floor.`, seed 42, 50 DDIM steps, constant CFG 6, 720×480, 49 frames at 8 fps.

- The regenerated baseline is byte-identical to the previous strong-run baseline (SHA-256 `2378473db3e2ca99af73c816bba7e7421ff49018ba4e3b201cd57fa92310cfbb`). All video hashes, dimensions, shared generation settings, GPU identity and current reference source hashes passed verification.
- All ten reference corrections were applied; each measured relative update RMS is approximately 0.1. Reference generation took 1017.8 seconds.
- Visual inspection of all 49 reference frames shows no recurrence of the prototype's severe central black-dot/colored-block corruption. The ball and background remain recognizable. This supports the user's concern about interpreting the prototype's damage as a result of the earlier method.
- Physical errors remain: ball shape/appearance changes, long offscreen intervals, and two simultaneous balls in frames 44–45. This run does not demonstrate improved physical correctness.
- Baseline-to-prototype pixel MAE is 31.579/255; baseline-to-reference MAE is 2.853/255. These quantify image difference only, not physical quality.

See [run report](../runs/guidance-reference-audit/20261117T122552323191Z/README.md) and [machine-readable validation](../runs/guidance-reference-audit/20261117T122552323191Z/validation.json). This is one prompt and one seed, with the encoder/sampler adaptations stated above; it neither reproduces the entire earlier CLI exactly nor isolates the individual cause of the prototype's artifacts. The earlier broad failure claim is withdrawn.
