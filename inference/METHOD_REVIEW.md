# Method review: original CogVideo implementation and slides-based prototype

Reviewed original repository: https://github.com/SKKUJMLim/CogVideo at
`7256c9046f485ed641af760d912275dac4a02090` (2026-10-16).
The researcher selected the slides as the definition of the main method and
retained final-rollout guidance as an ablation.

| Choice | Original CogVideo implementation | Main VideoREPA prototype |
| --- | --- | --- |
| Video evaluated | Full remaining-step rollout from each perturbed latent | Predicted clean video, with detached denoiser output |
| Pixel sensitivity | One-sided differences, RMS-normalized Gaussian probes | Central differences, Rademacher probes |
| Default feature reduction | Pool all tokens, then squared sensitivity | Pool all tokens, then squared sensitivity |
| Latent direction | Central finite differences in random latent directions | Autograd through VAE and frozen encoder |
| Temporal localization | Optional token/motion top-k energy aggregation | Before/after feature means, cosine boundary scores, temporal NMS, Gaussian gradient mask |
| Update size | Scale times latent RMS | Absolute RMS-normalized strength, then temporal mask |
| Legacy generation | DPM and dynamic CFG | Native DDIM and constant CFG 6 |

These implementations are related sensitivity-guidance approaches, but they
are not numerically equivalent or interchangeable reproductions. Neither
includes a learned physical correctness reward. A small sensitivity value is
not evidence of physical correctness by itself.

## Original repository fixes

The reviewed DPM rollout passed `generator=None` to its scheduler. CogVideoX DPM
draws random noise even with eta zero. Positive and negative branches therefore
received different noise, contaminating their directional energy difference.
Local fixes in `/home/jm.lim/CogVideo` now seed a private rollout generator
identically for every objective evaluation at a given callback step. This also
preserves the global RNG and main-path generator.

CFG settings now travel explicitly from the CLI into the rollout instead of
recovering the initial CFG scale by dividing by a potentially tiny cosine
factor. CLI switches `--scheduler ddim --constant_cfg` permit the ablation to
use the main baseline's scheduler and CFG. Legacy defaults remain unchanged.
The callback's return dictionary was verified present; no return fix was needed.

Remaining limitations include DPM's restarted multistep history, FP16 encoder
quantization in the original CUDA path, finite-difference bias/variance, and
large compute cost. The original repository requires newer Transformers than
the current T2V_cogvideox environment for real HF V-JEPA2 inference; regression
tests use tiny stand-ins and the installed real Diffusers schedulers. No full
rollout-guided video was generated as part of this review.

## Main method status

The slides-based implementation remains `inference/physics_guidance.py` with
settings in `inference/configs/physics_guidance.json`. It does not silently
switch to the original repository's rollout objective or top-k token rules.
The exact scalar norm, numerical estimator, update strength and schedule remain
explicit prototype choices, rather than confirmed details of unpublished code.
Defaults sample 16 frames and decode at half resolution for guidance. The VAE
backward path uses FP32 and offloads activations to host RAM; its standalone
half-resolution test exceeded 130 GiB of host memory.

Validation: eight main-method tests passed; an actual frozen V-JEPA2 gradient
was finite and nonzero; CPU-offloaded real VAE outputs and gradients matched
the reference exactly on a smaller input. One full event-guided video completed
using VideoPhy line 17 and seed 42, with a nonzero step-40 update:
`runs/cogvideox-2b/20261016T082937058808Z/validation.json`.
Sampled baseline/guided frames looked similar; physical improvement is unproven.

Next experiments should compare baseline, global guidance and event guidance
with identical prompts, seeds and generator settings, then evaluate independent
physical correctness judgments. Assess probe count, epsilon and update strength
before drawing conclusions from a single video. Report rollout guidance as a
separate ablation with its extra denoising evaluations and encoder differences.
