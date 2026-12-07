# VideoREPA (NeurIPS 2025)

## Local physical-guidance research snapshot — 2026-12-07

This fork includes experimental frozen V-JEPA2 guidance for CogVideoX-5B.
These experiments are separate from the official VideoREPA results below;
neither energy reduction nor a changed latent establishes better physics.

- `inference/st_jepa_score.py`: spatially pooled, temporally concatenated
  features normalized by `sqrt(T)`, with a fixed eight-direction central
  finite-difference log-volume proxy and sequential gradient recomputation.
- `inference/st_jepa_guidance.py`: clean-latent gradient updates with native
  DPM integration and memory-managed VAE backward. The frozen full-dataset
  run continues on GPU 0 through `inference/scripts/resume_st_jepa_full.sh`.
- `inference/st_jepa_state_guidance.py`: separate post-DPM noisy-state
  interventions. The transferred clean-space gradient is not a full gradient
  through the denoiser.
- `inference/st_jepa_balanced_guidance.py`: separate coordinate-clipping and
  bounded channel-balancing experiments at matched update magnitude.
- `inference/scripts/diagnose_st_jepa_transmission.py`: same-seed single-impulse
  physical/random controls, actual transformer-input verification, and
  trajectory/final-latent/raw-pixel diagnostics.
- `inference/scripts/evaluate_st_jepa_direction_gpu3.py`: queued VideoCon PC/SA
  evaluation with a repeated historical control and prompt-paired summaries.

Research provenance, limitations, and the methodology candidate are retained
under `inference/experiment_records/`. The main generation, GPU 3 development
studies, and evaluators have separate protocols. No physical improvement has
been established for the new ST guidance as of this snapshot.

Generated videos, model weights, virtual environments, downloaded datasets,
and runtime protocol snapshots under `runs/` are intentionally excluded from
Git. Several research runners require those local artifacts and pinned
checkpoints; this commit is a source/provenance snapshot, not a self-contained
distribution of the experiments. Use `T2V_cogvideox` for generator tests and
`T2V_videocon` for `inference/tests/test_videocon_scoring.py`.

### [Project Page](https://videorepa.github.io) | [Paper](https://arxiv.org/abs/2505.23656)

> VideoREPA: Learning Physics for Video Generation through Relational Alignment with Foundation Models\
> Xiangdong Zhang, Jiaqi Liao, Shaofeng Zhang, Fanqing Meng, Xiangpeng Wan, Junchi Yan, Yu Cheng \
> NeurIPS 2025

✨ **A step towards more reliable world modeling by enhancing physics plausibility in video generation.**

|VideoPhy|SA|PC|
-|-|-
CogVideoX-5B | 70.0 | 32.3 |
+REPA Loss+DINOv2 | 62.5 ⚠️ | 33.7 | 
+REPA Loss+VideoMAEv2 | 59.3 ⚠️ | 35.5 |
+TRD Loss+VideoMAEv2 (ours) | **72.1** | **40.1**

### 📰 News

- 🎉 Sept, 2025: [**VideoREPA**](https://github.com/aHapBean/VideoREPA) is accepted by NuerIPS 2025.
- 💡 Feb, 2026: Our work [**DreamWorld**](https://github.com/ABU121111/DreamWorld) is available on [Arxiv](https://arxiv.org/abs/2603.00466), a unified framework that integrates complementary world knowledge into video generators via a **Joint World Modeling Paradigm**.

### ✅ Project Status

🎉 **Accepted to NeurIPS 2025!**  

- [x] Release introduction & visual results  
- [x] Release training & inference code  
- [x] Upload checkpoints and provide reproducing tips.
- [x] Release evaluation code. 
- [x] Release generated videos of VideoREPA. Please refer to the [Google Drive](https://drive.google.com/drive/folders/1VnzNeyPXmH90khmzpjKjFMJKCUJ3DZZp?usp=sharing).

If you find VideoREPA useful, please consider giving us a star ⭐.

### Introduction

<div align="center">
  <div style="display: flex; justify-content: space-between;">
    <img src="https://github.com/user-attachments/assets/7e65716b-27cd-45e1-b4df-1f4c1c7c3d33" alt="test" width="35%" />
    <img src="https://github.com/user-attachments/assets/1952c95f-5453-42d9-84ec-80f49565a961" alt="test" width="35%" />
  </div>
</div>

<p align="center">
  Figure 1. Evaluation of physics understanding on the Physion benchmark. The chance performance if 50%.
</p>

🔍 
**Physics Understanding Gap:** We identify an essential gap in physics understanding between self-supervised VFMs and T2V models, proposing **the first method to bridge video understanding models and T2V models**. VideoREPA demonstrates that *“understanding helps generation.”* in video generation field.

### Overview

<div align="center">
  <div style="display: flex; justify-content: space-between;">
    <img src="https://github.com/user-attachments/assets/4a55f50c-cc02-4467-8b84-4f83ed37869e" alt="test" width="70%" />
  </div>
</div>

<p align="center">
  Figure 2. Overview of VideoREPA.
</p>

VideoREPA enhances **physics plausibility** in T2V models through **Token Relation Distillation (TRD)** — a loss that aligns **pairwise token relations** between self-supervised video encoders and diffusion transformer features.

Each token learns relations about both:
- **Spatial relations** within a frame  
- **Temporal relations** across frames  

🌟 **Novelty:** VideoREPA is the **first successful adaptation of REPA into video generation** — overcoming key challenges in finetuning large pretrained video diffusion transformers and maintaining temporal consistency.



### Qualitative Results

<table align="center" style="width: 100%;">
  <tr>
    <th align="center" style="width: 25%;">CogVideoX</th>
    <th align="center" style="width: 25%;">CogVideoX+REPA loss</th>
    <th align="center" style="width: 25%;">VideoREPA</th>
    <th align="center" style="width: 25%;">Prompt</th>
  </tr>
  <tr>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/b0f6b65d-3b0b-4665-88a9-8fc81a23c613" controls autoplay loop muted></video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/00276b57-e3ea-4f30-b0a7-6522f4dedd31" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/92b51720-f4d8-4867-8c1c-3fb88e2f5e67" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>    
    <td align="center" style="width: 25%;">
      Leather glove catching a hard baseball.
    </td>
  </tr>

  <tr>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/a199b5ab-0829-41de-ab72-2e17ac66f069" controls autoplay loop muted></video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/e5d61296-0b9b-4567-aa27-b986234ce870" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/5acfd53c-83f7-4e18-bb37-b5eec8dcf226" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>    
    <td align="center" style="width: 25%;">
      Maple syrup drizzling from a bottle onto pancakes.
    </td>
  </tr>

  <tr>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/d93283f9-9dff-41b0-8837-d93d06d06356" controls autoplay loop muted></video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/2be513e6-8a7f-4199-bb1e-c411fcda14ac" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/25dca90d-d91b-4ffe-8fc9-3c340c816d95" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>    
    <td align="center" style="width: 25%;">
      Glass shatters on the floor.
    </td>
  </tr>

  <tr>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/3095d887-4cfb-4726-8152-56d6aa72de40" controls autoplay loop muted></video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/2b96fcde-f371-400f-9459-ca223d237c73" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>
    <td align="center" style="width: 25%;">
      <video width="25%" controls src="https://github.com/user-attachments/assets/89299f65-fb1e-4013-969f-bc1c7e715523" controls autoplay loop muted>Your browser does not support the video tag.</video>
    </td>    
    <td align="center" style="width: 25%;">
      A child runs and catches a brightly colored frisbee...
    </td>
  </tr>

</table>

## ⚙️ Quick start

### Environment setup

```bash
git clone https://github.com/aHapBean/VideoREPA.git

conda create --name videorepa python=3.10
conda activate videorepa

cd VideoREPA
pip install -r requirements.txt

# Install diffusers locally (recommended)
cd ./finetune/diffusers
pip install -e .
```

### Original CogVideoX-2B baseline

From the repository root, activate the local environment and download the pinned
original checkpoint:

```bash
source T2V_cogvideox/bin/activate
python inference/download_cogvideox_baseline.py

# Use physical GPU 0 for this project's experiments.
CUDA_VISIBLE_DEVICES=0 python inference/cogvideox_baseline.py --limit 1

# Run all development prompts with multiple seeds.
CUDA_VISIBLE_DEVICES=0 python inference/cogvideox_baseline.py --seeds 42 43 44
```

The runner uses the original `CogVideoXPipeline` with FP16 weights, the checkpoint's
scheduler, 50 denoising steps, constant CFG=6, 49 frames at 720×480, and 8 fps.
Settings are in `inference/configs/cogvideox_2b_baseline.json`. The prompts in
`inference/prompts/physics_baseline_detailed.txt` are fixed, detailed development
examples, not an official evaluation benchmark. Each describes the subject,
action, setting, lighting, framing, and camera behavior. These prompts were
written before evaluating the detailed-prompt outputs and are reused verbatim
across methods and seeds; the runner performs no automatic prompt expansion.
Keep prompts fixed when comparing guidance methods. The original short prompts
remain in `inference/prompts/physics_baseline.txt` for a separate prompt-length
comparison using `--prompts-file inference/prompts/physics_baseline.txt`.
`--prompt "..."` supplies one exact custom prompt without rewriting. The manifest
records the prompt protocol, exact prompts, and their SHA-256 hash. A custom
prompt or custom prompt file is labeled separately from the default protocol.

Each run creates a new directory under `runs/cogvideox-2b/` containing MP4 files and
`manifest.json` with prompts, seeds, checkpoint revision, scheduler configuration,
software versions, generation times, output hashes, and peak PyTorch GPU memory.
Model loading and MP4 export times are recorded separately. The first sample can
include CUDA warm-up overhead; timings are not a warmed-up performance benchmark.
Fixed seeds support controlled comparisons, but do not guarantee identical videos
across hardware or software versions. Model CPU offload and VAE tiling/slicing are
enabled by default; keep these settings consistent across compared runs.

Use `--help` for options, including `--offload none` and a new `--output-dir`.
The checkpoint and generated runs are excluded from Git.

For the original CogVideoX-5B checkpoint, use
`--config inference/configs/cogvideox_5b_baseline.json` with both the download
script and generation runner. This selects the pinned 5B weights, BF16 and DPM;
the existing 2B configuration retains FP16. The 5B config uses the two exact
user-provided diving prompts. `inference/scripts/run_5b_diving_pilot.py` separates
baseline generation/review from the subsequent guidance phase on physical GPU 0.
Review status is stored with the run, and historical 2B outputs are not relabeled.
Use `prepare --variants baseline late45` for the initial matched pilot. DPM
rollouts copy the main path's previous clean prediction and generator state;
candidate evaluations share future noise and do not advance the main generator.
Constant CFG=6 is retained. The older 5B DDIM batch remains a separate failed
baseline diagnostic in the metadata; its rejected media was removed during
cleanup. Changing the sampler alone is not evidence of better physics.

The pooled rollout settings are tracked in
`inference/configs/checked_rollout_pooled.json`; preparing a new pilot does not
require configurations from a previous local `runs/` directory. For one-seed
baseline screening, use `inference/scripts/screen_5b_baselines.py` with `prepare`
and then `run`, supplying the same `--batch` directory. `--lines` selects exact
one-based lines from `videophy_detailed.txt`; excluded domino/cloth entries are
rejected. This driver generates baselines only and records prompt provenance.

The November 19 pilot and screening results are summarized in
`inference/experiment_records/20261119.json`. The two 5B guidance pairs showed
small pixel changes without clear physical improvement. Nine one-seed baseline
screens yielded no confirmed visually natural physical-error example; the
billiards clip remains ambiguous. These are development observations, not a
benchmark result. Upcoming guidance comparisons use pooled aggregation, exclude
`motion_topk`, and should include an all-step condition. The late-step pilot is
not a reproduction of TITAN-Guide's per-step guidance algorithm.

### CogVideoX-5B pooled sensitivity diagnostic

As of November 24, testing prioritizes CogVideoX-5B; the Wan migration is deferred.
The diagnostic below reuses retained 5B DPM videos (wine, book and the second
diving baseline/guidance pair). It compares original inputs with first-frame
repetition and spatial blur, using pooled sensitivity only. Three probe seeds
measure estimator variability; they do not generate additional video seeds.

```bash
source T2V_cogvideox/bin/activate
python inference/scripts/diagnose_5b_pooled.py prepare --output runs/5b-pooled-diagnostic-20261124
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID python inference/scripts/diagnose_5b_pooled.py measure --output runs/5b-pooled-diagnostic-20261124
python inference/scripts/diagnose_5b_pooled.py analyze --output runs/5b-pooled-diagnostic-20261124
```

Preparation requires a new output directory and checks the original video hashes.
The controls diagnose sensitivity shortcuts, not physical correctness. Measurements
use final MP4-decoded inputs and forward-only V-JEPA2; they do not validate latent
guidance, intermediate clean estimates, or full-pipeline runtime.
Results are recorded in `inference/experiment_records/20261124_5b_pooled_diagnostic.json`:
the tested freeze/blur controls increased energy, but original-video scores varied
strongly with finite-difference epsilon. The existing guided dive had lower energy
without clear physical improvement in its prior review. This motivates checking
the derivative approximation before increasing guidance strength.

### VideoCon-Physics versus pooled energy

The November 25 exploratory batch fixes six detailed prompts before measuring
any scores (source lines 10, 38, 65, 100, 104 and 111), one generation seed42,
CogVideoX-5B DPM, BF16, 50 steps, 49 frames, 720x480 and CFG6. All generated
scenes enter the analysis, including visually poor or unassessable outputs.
This is a purposive development sample, not a benchmark estimate.

VideoCon-Physics uses a separate legacy environment; its Transformers 4.28.1
dependency must not replace the generation environment's installation:

```bash
uv venv --python 3.10 --managed-python T2V_videocon
uv pip sync --python T2V_videocon/bin/python --index-strategy unsafe-best-match requirements-videocon.lock
```

The official evaluator checkpoint is `videophysics/videocon_physics`, revision
`2b908dfc044350a1441efc785235c0dc110f14e1`, downloaded to
`ckpt/videocon-physics`. With a completed generation batch, run sequentially:

```bash
CUDA_VISIBLE_DEVICES=0 T2V_cogvideox/bin/python inference/scripts/analyze_pc_energy.py measure --batch runs/5b-pc-energy-20261125
CUDA_VISIBLE_DEVICES=0 T2V_videocon/bin/python inference/scripts/evaluate_videocon_pc.py --batch runs/5b-pc-energy-20261125
T2V_cogvideox/bin/python inference/scripts/analyze_pc_energy.py analyze --batch runs/5b-pc-energy-20261125
```

Both measurement commands acquire the project's GPU0 lock. They preserve original
VideoCon model/processor/dataset code and use batch size1 with 32 sampled frames.
PC uses the official video-only physical-laws question; supplementary SA uses
the corresponding original short VideoPhy caption. Scores retain the official
Yes/(Yes+No) arithmetic and an FP32 numerical cross-check, before thresholding.
The PC environment's decord wheel has legacy CPython metadata; its actual ctypes
decoder and 32-frame processor were checked on a real video.

Energy uses the existing FP32 encoder and 16-frame rollout preprocessing, epsilon
0.01, four probes, averaged over three probe seeds. Epsilon 0.005/0.02 and probe
counts 1/2/8 are robustness checks. Analysis joins scores by video hashes, reports
Spearman correlation with an exact permutation test, an exploratory bootstrap
interval, leave-one-out results and Pearson correlation against log energy.
Repeated probes do not increase the sample count. Final-video correlation does
not establish that energy-reducing latent guidance will improve physical quality.

Completed results are recorded in `inference/experiment_records/20261125_pc_energy.json`.
Primary Spearman rho was -0.086 (exact two-sided permutation p=0.919, n=6);
the exploratory bootstrap interval was [-0.8, 1.0]. The 12 epsilon/probe settings
gave rho between -0.143 and -0.086. This small sample did not show a clear inverse
PC-energy relationship. All six scenes were retained. The wine, book and brick
regenerations reproduce earlier same-seed files exactly and must not be counted
as additional independent observations when pooling historical experiments.
The local batch contains `analysis/scores.csv`, `analysis/pc_energy.png`, and
`analysis/six_scene_overview.mp4`, plus raw scores, provenance and visual notes.

### Pooled Jacobian numerical audit

The November 25 follow-up reuses those six MP4s and their PC scores. It compares
one-sided and central finite differences with forward-mode `torch.func.jvp`,
using identical RMS-normalized Gaussian directions: four probes for each of
three seeds, with 11 epsilons from 0.02 to 1e-7. Pool token derivatives before
squaring. No generation, latent update, predictor, or event selection is involved.

```bash
# Choose a fresh output directory; measurement refuses to overwrite a protocol.
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID T2V_cogvideox/bin/python inference/scripts/audit_pooled_jvp.py measure --batch runs/5b-pc-energy-20261125 --output runs/5b-jvp-audit-20261125
T2V_cogvideox/bin/python inference/scripts/audit_pooled_jvp.py analyze --batch runs/5b-pc-energy-20261125 --output runs/5b-jvp-audit-20261125
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID T2V_cogvideox/bin/python inference/scripts/check_jvp_precision.py --output runs/5b-jvp-audit-20261125
T2V_cogvideox/bin/python -m unittest inference/tests/test_pooled_jvp_audit.py
```

This PyTorch version's fused SDPA does not support forward AD. The audit selects
the encoder's existing explicit attention branch in memory, checks forward
parity, and checks JVP against native reverse-mode derivatives. Weights and
installed source remain unchanged. `no_grad` preserves forward AD; do not replace
it with `inference_mode`. Checkpointing is disabled for JVP and enabled for the
independent reverse-mode check.

At the old epsilon 0.01, median one-sided derivative relative error was 1.358
and cosine with JVP was 0.024 across 72 directions. Central differences at 1e-5
reduced median error to 0.028, but the maximum was 0.945; still smaller FP32
epsilons amplified numerical error. A targeted FP64 check on scene 1/probe 0
converged to relative error 7.16e-8 at epsilon 1e-8. Its FP32 JVP differed from
FP64 by 0.00230 in relative L2, supporting JVP as a better numerical reference.
Do not treat epsilon 1e-5 as a universally validated replacement.

JVP took a median 0.364 seconds per direction, with maximum allocated memory
2.66 GiB for encoder-only derivative measurement on GPU0. The full FP32 audit
took 221.5 seconds. These costs exclude the generator, VAE, rollout and the
derivative of sensitivity energy with respect to a diffusion latent.

The resulting JVP energy had PC Spearman rho +0.257 (exact p=0.658, n=6), with
exploratory bootstrap interval [-0.806, 1.0]. Four-probe energy estimates had
10.8–30.9% CV across three repeat seeds. Removing finite-difference bias did not
establish the expected inverse association or eliminate probe sampling noise.
Validate the objective before increasing guidance strength or scheduling more
updates. See `inference/experiment_records/20261125_pooled_jvp_audit.json` and
the local `jvp_audit.png`, `scores.csv`, and `convergence.csv`; plot error bars
are standard deviations across probe repeat means, not confidence intervals.

### JEPA-SCORE motivation and objective distinction

The user clarified that the research was inspired by
[Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density](https://arxiv.org/html/2510.05949v1).
Equation 5 defines a sum of log Jacobian singular values, with larger values
interpreted as higher learned density under the paper's assumptions. Appendix B
constructs a Jacobian, computes singular values, clips them below 1e-6 and sums
their logarithms. The existing minimized pooled sensitivity instead estimates
the sum of squared singular values, divided by output dimension. These are
different spectral functionals; neither sign-flipping a trace nor its observed
failure is a reproduction/test of JEPA-SCORE.

A paper-motivated density energy would be the negative spectral score. For
full row rank the score equals half the log determinant of `J @ J.T`; rank
deficiency needs a pseudo-determinant/rank convention or the paper's clipping
rule. Adding a ridge and truncating to a small random sketch define surrogates,
not automatically the same score. Random JVP squared norms alone estimate a
trace, not a log determinant. Matrix-free JVP/VJP spectral estimation is a next
candidate to audit; accuracy and latent-guidance costs have not been established.

The Gaussian embedding, invariance and optimality assumptions also need scrutiny
for globally pooled V-JEPA2 features. The paper's pretrained image experiments
do not establish V-JEPA2 video physics or equate data density with physical
correctness. The previous diagnostic findings remain valid for their measured
objectives. A pooled spectral adaptation has now been measured in the follow-up below; physical guidance remains unvalidated.
See `inference/experiment_records/20261125_jepa_score_audit.json` for the paper
and code comparison, two checked spectral counterexamples and the next protocol.


### Full pooled JEPA-SCORE spectrum audit

`runs/5b-jepa-spectrum-20261125` contains the complete pooled V-JEPA2 input
Jacobian spectra for six retained CogVideoX-5B videos and four controls: wine
and hammer, each frozen or spatially blurred. All are development data. The
encoder is frozen; no generation or latent update is performed. We compute all
1024 reverse-AD rows, store the 12 GiB FP32 Jacobian on CPU, and accumulate its
Gram matrix in FP64 on physical GPU0. An orthonormal projection removes the
known final-LayerNorm null direction, proportional to reciprocal affine gamma.
The remaining 1023 singular values define `S=sum(log(sigma))`; larger is favored
and the corresponding minimized density energy is `-S`. A floored structural
zero would add the same `log(1e-6)` constant to every score.

The spectral score had Spearman rho **+0.029** with PC (exact two-sided p=1.0,
n=6; leave-one-out rho -0.7 to +0.3). Wine freeze **increased** S by 48.30;
hammer freeze decreased it by 182.74. Blur decreased S by 188.99 and 87.32.
A static scene is not necessarily physically invalid, but this score alone does
not ensure the requested action. These measurements do not establish a physical
reward or refute JEPA-SCORE's general density interpretation.

Median score evaluation was **142 seconds**, including a 112-second Jacobian
and 18-second Gram/spectrum phase, with **3.55 GiB peak GPU allocation**. Timing
was on shared GPU0 and excludes the derivative through this score or the VAE
and generator. The largest assembled-versus-direct VJP relative error was
3.48e-6; all non-null singular values exceeded 0.314, so floors from 1e-7 to
1e-4 did not change scores. cuDNN deterministic backward was about 10x slower
in preflight; disabling that setting matched the checked first-row gradient.
TF32 stayed off and model/environment files were unchanged.

An offline stochastic Lanczos audit uses the **stored full Gram**, separating
quadrature bias from stochastic trace error. At 16 probes, depth32 had mean
absolute S error 234.42 and matched only 9/12 paired-control directions across
three seeds. Depth128 reduced the error to 11.68 and matched 12/12, at 2048 Gram
operator calls. This is not measured matrix-free encoder runtime. An additional
oracle top-eigenspace deflation audit reduces bias but excludes the cost of
finding those eigenspaces. Cross-video rank agreement alone is insufficient
for guidance, which depends on much smaller within-video changes.

For a fresh output directory, use the existing CogVideoX environment:

```bash
SPECTRAL_RUN=runs/5b-jepa-spectrum-new
T2V_cogvideox/bin/python inference/scripts/study_jepa_spectrum.py prepare --output "$SPECTRAL_RUN"
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 T2V_cogvideox/bin/python inference/scripts/study_jepa_spectrum.py measure --output "$SPECTRAL_RUN"
T2V_cogvideox/bin/python inference/scripts/study_jepa_spectrum.py analyze --output "$SPECTRAL_RUN"
T2V_cogvideox/bin/python inference/scripts/audit_spectral_slq.py --output "$SPECTRAL_RUN"
```

`audit_spectral_deflation.py` performs the oracle experiment;
`report_spectral_approximations.py` joins the completed audits. See
`inference/experiment_records/20261125_jepa_spectrum.json`, plus local
`spectrum_pc_controls.png`, `slq_accuracy.png`, `scores.csv` and saved Gram
matrices. Following the user's clarification, the next experiment directly
tests matched guidance effects on PC; cross-video correlation is not a gate.
Action preservation remains a separate check.

### Direct JEPA-SCORE guidance intervention (November 25)

`runs/5b-pc-guidance-20261125` tests whether minimizing the full pooled spectral
energy `E=-sum(log(sigma))` increases independently evaluated VideoCon-Physics
PC. It uses original CogVideoX-5B, seed42, DPM50, constant CFG6, 49 frames at
720x480, and exact detailed VideoPhy prompts: hammer (line111) and wheel
(line26). Both models run on physical GPU0. PC never selects a proposal.

At zero-based steps30 and40, the optimizer tries both signs of a 3% relative
latent-RMS step along the epsilon-space CFG residual. Each candidate receives
a complete continuation with cloned DPM history and common future noise, then
the full 1023 non-null singular-value energy. This is a derivative-free search,
not an exact latent gradient or a TITAN-Guide reproduction. Acceptance requires
`E_new < E_old - 0.001*max(abs(E_old),1)`, including when energies are negative.
The final generated latent exactly matched the accepted rollout in both runs.

| Scene | Accepted updates | Raw rollout energy, before → after | PC, baseline → guided | SA, baseline → guided |
| --- | ---: | ---: | ---: | ---: |
| Hammer | 0 | -1343.02 → -1343.02 | 0.02295 → 0.02295 | 0.75391 → 0.75391 |
| Wheel | 2 | -1018.73 → -1086.13 | 0.13281 → 0.16406 | 0.94531 → 0.94141 |

Wheel PC increased by 0.03125; FP32 yes/no normalization confirms the direction.
The contact sheet retains a coherent tire, ground and shadow, with changed
textures and shading and no obvious collapse. Cropping and camera motion prevent
a confident physical rolling/slip judgment. Hammer's initial video is byte-identical
to baseline because all proposals were rejected; it does not test the effect of
an actual correction. The energy-only smaller-step hammer follow-up in
`runs/5b-pc-guidance-refined-20261125` also rejected all six candidates: three
successively halved steps at each scheduled point, starting at 0.694% and
0.487%. Its final video is byte-identical to baseline. The quadratic fit only
proposed trial sizes; actual spectral evaluations governed acceptance. This
adaptive follow-up is the same prompt and seed, not a third independent sample.

These are two selected development prompts and one seed, with sparse guidance;
the wheel result is a matched PC improvement case, not established general
physical improvement. There is no direction-only or matched-compute control yet,
so the PC gain cannot be attributed uniquely to spectral energy selection.
Raw rollout energy and compressed-MP4 energy differ and
must not be interchanged. Guided generation took 1787s (hammer) and 1715s
(wheel) on shared GPU0, with five full energy evaluations each and about
14.65 GiB peak allocated GPU memory for the generation process. The earlier
142s figure describes one encoder score, not a guided video. Each complete
Jacobian temporarily occupies 12 GiB of CPU memory. The regenerated hammer
baseline exactly reproduces its retained SHA;
the wheel baseline reuses its exact retained video.

Artifacts include `scene_01_comparison.mp4`, `scene_02_comparison.mp4`,
`paired_pc_sa.png`, energy records and terminal-rollout checks. The implementation
is `inference/jepa_spectral_guidance.py`, driven by
`inference/scripts/run_jepa_pc_intervention.py`. See the protocol, provenance and
results in `inference/experiment_records/20261125_jepa_pc_intervention.json`.

### Clean-estimate guidance frequency (November 26)

`runs/5b-clean-frequency-20261126` compares two clean-estimate guidance calls
(zero-based steps30/40) against five middle/late calls (25/30/35/40/45), using
the same wheel and hammer prompts, seed42 and original CogVideoX-5B DPM50/CFG6.
Baseline and previous two-call rollout videos are retained comparisons. The
complete pooled JEPA-SCORE energy, bidirectional 3% relative-RMS noisy-latent
proposals, and 0.001 relative energy-decrease threshold remain unchanged.

The callback receives the noisy latent after a scheduler step. Each candidate
gets exactly one denoiser call at the **next** timestep and is converted from
v-prediction to a clean latent using native DPM arithmetic. Its decoded video
is evaluated with the complete 1024-row Jacobian and 1023 non-null singular
values. The selected noisy latent returns to the original sampler; auxiliary
evaluation never steps the scheduler, changes its multistep history or consumes
the main generator's noise. At the following main step, the selected candidate's
clean prediction must match the native prediction exactly. Decreases refer to
the clean estimate at that step, not guaranteed final-video energy decreases.

An initial no-update audit caught a CPU/GPU scalar difference: moving the
scheduler's FP64 CPU alpha scalar to CUDA changed BF16 multiplication rounding.
Preserving native scalar placement/arithmetic fixed it. Fifteen relevant tests,
including a GPU0 BF16 regression, passed. A full 5B no-update run then reproduced
the baseline MP4 SHA exactly and passed all five next-prediction checks. Failed
preflight logs are retained in `runs/5b-clean-frequency-20261126-preflight-failed-01`.

The experiment is a development schedule comparison, not an equal-compute test.
More calls also expand the covered timestep range and maximum cumulative update.
The complete Jacobian cost remains; removing rollout does not make each guidance
call cheap. Historical rollout times came from a different shared-GPU session,
so they do not establish a controlled speedup ratio. Compare final PC, SA,
appearance/action preservation, accepted updates and measured time separately.

The runner is `inference/scripts/run_clean_jepa_frequency.py`, the implementation
is `inference/clean_jepa_guidance.py`, and the record is
`inference/experiment_records/20261126_clean_frequency.json`. The four-way videos
and `pc_sa_runtime.png` were produced after generation, assistant visual review
and independent VideoCon-Physics evaluation. All 14 selected next-prediction
checks passed, and retained baseline/rollout PC and SA reproduced exactly.

| Scene | Condition | PC | SA | Accepted updates | Generation minutes |
| --- | --- | ---: | ---: | ---: | ---: |
| Wheel | Baseline (retained) | 0.13281 | 0.94531 | 0 | 6.1 |
| Wheel | Rollout, 2 calls (retained) | 0.16406 | 0.94141 | 2 | 28.6 |
| Wheel | Clean estimate, 2 calls | 0.16406 | 0.93359 | 1 | 20.8 |
| Wheel | Clean estimate, 5 calls | 0.14746 | 0.94141 | 2 | 44.1 |
| Hammer | Baseline (retained) | 0.02295 | 0.75391 | 0 | 6.8 |
| Hammer | Rollout, 2 calls (retained) | 0.02295 | 0.75391 | 0 | 29.8 |
| Hammer | Clean estimate, 2 calls | 0.02039 | 0.73047 | 1 | 20.5 |
| Hammer | Clean estimate, 5 calls | 0.03320 | 0.75391 | 3 | 43.8 |

Five calls improved PC over baseline in both scenes, but compared with two clean
calls they reduced wheel PC by 0.01660 and increased hammer PC by 0.01282. FP32
yes/no normalization confirms these directions. Frequency is not uniformly
beneficial; do not select a per-prompt schedule on these same development scores
and present it as validated generalization. Contact sheets retain coherent
objects/action, but establish no clear physical correction: wheel rolling/slip
is difficult to judge, and hammer nail penetration still appears unchanged.

Full spectral scoring consumed about 79% of the five-call generation time
(34.5–34.6 of 43.8–44.1 minutes); peak process GPU allocation was about14.64 GiB.
The four new guided videos required 42 full energy evaluations. Removing rollout
alone therefore does not enable cheap dense guidance. An approximation must be
validated against within-step candidate energy differences before replacing
the complete score. These results do not establish that five calls are optimal.

### CogVideo current-decode compatibility (November 26)

The user selected **CogVideo's existing `current_decode` implementation** as
the reference. The latest JEPA-SCORE diving experiment matched several generator
settings but used a different guidance algorithm. Use
`inference/scripts/run_cogvideo_current_decode.py` for implementation matching;
the other guidance entrypoints remain separate research methods.

| Component | CogVideo-compatible current_decode | Recent JEPA-SCORE clean estimate |
| --- | --- | --- |
| Energy | Pooled encoder finite-difference response squared | Complete non-null log singular-value sum, negated |
| Evaluated video | Direct decode of post-step noisy latent | One next-timestep clean prediction |
| Encoder | HF V-JEPA2, FP16, skip predictor | Native V-JEPA2, FP32 |
| Correction | Central latent FD, one random Gaussian direction | Select between two CFG-residual directions |
| Update strength | 1% latent RMS | 3% latent RMS |
| Schedule | All 50 steps | 25/30/35/40/45 |
| Acceptance test | None; skip only invalid/zero numerical updates | Strict energy decrease |
| CPU offload | Sequential | Model |

The compatibility entrypoint delegates to byte-identical snapshots of the
current CogVideo batch script and guidance class, with source hashes and an
Apache license in `inference/reference/cogvideo_current_decode/`. It also checks
the sibling CogVideo checkout for source drift when present. No new energy or
correction implementation is substituted. It records invocation provenance and
serializes GPU0 access. Existing JEPA-SCORE code and run records are preserved.

Both repositories must use **the same `T2V_cogvideo_reference` interpreter**,
resolved in `requirements-cogvideo-reference.lock`. It pins Torch2.8.0+cu128,
Diffusers0.35.2, Transformers4.57.1 and Accelerate1.11.0, meeting the reference's
declared minimums. This is a new common runtime, not the unrecorded historical
runtime. Existing CogVideoX/Wan/VideoCon environments are untouched. The HF
encoder snapshot is `ckpt/vjepa2-hf-reference`, revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`; the original 5B remains pinned in
`ckpt/cogvideox-5b`.

From the VideoREPA root, the selected diving line can be run with:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
T2V_cogvideo_reference/bin/python inference/scripts/run_cogvideo_current_decode.py \
  --prompts_path inference/videophy_detailed.txt --start_index 31 --end_index 32 \
  --mode current_decode --model_path ckpt/cogvideox-5b \
  --physics_guidance_model ckpt/vjepa2-hf-reference \
  --output_root runs/5b-current-decode-diving
```

For a paired baseline, change only `--mode` to `baseline`. For the original
entrypoint comparison, invoke `/home/jm.lim/CogVideo/inference/batch_generate_videophy.py`
with this same interpreter and arguments, using a separate output root and the
same working directory. Original batch probe RNG persists across prompts, so
running line32 alone is not equivalent to reaching it after 31 guided videos.
Match prompt order and skipped prefixes as well as the diffusion seed.

Validation and its limits are recorded in
`inference/experiment_records/20261126_current_decode_alignment.json`.
The GPU integration audit compares both implementations at an actual first
denoising callback, including real VAE decode, encoder input/tokens, energy,
probes, corrected latent and unchanged main RNG/scheduler. This is distinct
from verifying a complete 50-step MP4 or recovering an old historical video.
All seven compatibility tests and four original CogVideo tests passed. The
actual GPU0 first-callback audit also passed exact tensor equality at t999:
FP16 encoder inputs/tokens, pooled energies, probes and corrected latent match.
Relative correction was0.010002, with main/global RNG unchanged and no extra
scheduler steps. Audit elapsed70.35s and peak allocation5.07GiB include loading
and comparing two guides; these are not full-video generation performance.

### Diving with documented CogVideo settings (November 26)

`runs/5b-dynamic-diving-20261126` generates a matched baseline and physical-guidance
pair using the exact detailed VideoPhy line32 diving prompt. It matches saved
CogVideo generation settings: original CogVideoX-5B, FP16, DPM trailing, Dynamic
CFG with base6, CPU generator seed42, 50 steps, 49 frames at480x720 and8fps.
Both new runs use model CPU offload; the historical batch command used sequential
offload. Historical video and runtime are unavailable, so this is documented
setting matching, not a verified bitwise reconstruction of the old video.

The clean-estimate adapter now reproduces the installed pipeline's Dynamic CFG
formula at the next training timestep, while legacy rollout adapters still
require constant CFG. Eighteen tests passed, including GPU0 FP16 Dynamic-CFG
prediction parity and unchanged no-update output. Guidance uses the full pooled
JEPA spectrum and the existing five-call schedule25/30/35/40/45 with3% RMS
proposals. Exact next-main-prediction checks remain enabled in the real run.
See `inference/experiment_records/20261126_dynamic_diving.json` for run status
and results, and `inference/scripts/run_dynamic_diving.py` for the protocol.

Completed results: four of five proposals were accepted (steps25/30/40/45),
and all five next-main-prediction checks passed. PC **decreased0.13281 to0.07568**
and SA decreased0.95703 to0.94141; FP32 yes/no normalization confirms both
directions. This is a failed PC-improvement intervention for this prompt/seed.
Baseline/guided generation took4.80/43.41min. The fifteen full spectral scores
took34.00min (78.3% of guided generation); guided peak allocation14.63GiB.
Video pixel MAE is6.14/255: entry/splash action persists, but water/shadow details
and some local distortions change. Visual review establishes no physical
improvement. Outputs and `scene_01_comparison.mp4` remain in the run directory.

### Pooled sensitivity objective search (November 25)

`study_pooled_variants.py` compares four fixed input covariances (white,
spatially smooth, spatiotemporally smooth, and temporally constant), three pooled
feature definitions (raw, relative scale, and unit-normalized derivative), and
six dynamic/static sensitivity ratios. `study_motion_directions.py` adds 24
configurations based on temporal changes, spatial derivatives, contrast and
brightness. All retain a frozen encoder and pool before squaring. These are
different objectives, not interchangeable estimators of one Jacobian norm.

```bash
T2V_cogvideox/bin/python inference/scripts/study_pooled_variants.py prepare --output runs/5b-pooled-variants-20261125
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID T2V_cogvideox/bin/python inference/scripts/study_pooled_variants.py development --output runs/5b-pooled-variants-20261125
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID T2V_cogvideox/bin/python inference/scripts/study_pooled_variants.py controls --output runs/5b-pooled-variants-20261125
T2V_cogvideox/bin/python inference/scripts/study_pooled_variants.py analyze --output runs/5b-pooled-variants-20261125
T2V_cogvideox/bin/python inference/scripts/study_motion_directions.py prepare --output runs/5b-motion-directions-20261125
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID T2V_cogvideox/bin/python inference/scripts/study_motion_directions.py measure --output runs/5b-motion-directions-20261125
T2V_cogvideox/bin/python inference/scripts/study_motion_directions.py analyze --output runs/5b-motion-directions-20261125
```

Use fresh output directories. The development protocol fixes eight directions
per seed, three probe seeds and all 42 configurations before candidate-score
inspection. Joint analysis applies an exact maximum-|Spearman| permutation
correction over the whole family. Raw and relative dynamic/static ratios are
algebraically identical because feature scale cancels; they are configuration
labels, not independent findings.

On the six development videos, spatiotemporal/static sensitivity ratio reached
rho -0.886; the joint 42-configuration adjusted p was 0.292. All three probe
repeat seeds had negative rho, and the K=2/4/8 aggregate ranks agreed. This is a
candidate diagnostic, not established physics guidance. In matched K4 controls,
raw white-JVP energy decreased on all six frozen videos; the candidate ratio
decreased on two. Median frozen/original energy ratios were 0.465 and 3.323,
respectively. Temporal data-dependent directions vanish on frozen clips and
cannot serve as unconstrained standalone minimized physics losses.

The selected ratio and raw-white baseline are evaluated separately on three
retained custom-prompt clips and a prospective three-prompt VideoPhy batch
(exact detailed lines 26, 37, 82, seed42). Selection is frozen before validation
PC scoring. `evaluate_candidate_validation.py` analyzes only the two fixed
objectives on the new batch; all completed videos are retained. Lossless frozen
copies of the original six videos additionally test PC and SA separately.
Improved cross-video score correlation does not establish that differentiating
the ratio will improve a generated video: optimization could increase its
denominator, and remaining motion/blur shortcuts require attention.

The retained three-clip transfer check did **not** reproduce the inverse
association: candidate rho was +0.5, versus +1.0 for raw white JVP (n=3).
Freezing the six development videos raised PC in four and left it unchanged in
two; SA fell in three but did not reliably detect every removed action. PC and
SA therefore need explicit motion and visual checks. These frozen scenes are
not automatically physically impossible; their failure is missing requested
action. The candidate has not been promoted to a guidance loss.

The JVP shortcut result also revises the earlier finite-difference diagnostic:
on the identical wine video, freeze/original energy was 6.14 with FD epsilon
0.01 but 0.290 with JVP. That historical FD result must not be interpreted as
evidence that the actual local-Jacobian objective avoids freezing.

The prospective new VideoPhy validation also failed to reproduce the expected
inverse association: ratio rho **+1.0** (exact p=1/3, n=3), raw-JVP rho **+0.5**.
The wheel, tap and leaf videos had PC 0.133, 0.680 and 0.500, respectively.
The leaf was already floating at the beginning, omitting the requested fall;
the tap often resembled a stream rather than discrete drips. All three stayed
in the analysis. At n=3, a perfect sample ordering and a degenerate bootstrap
interval are not evidence of a reliable population relationship.

```bash
T2V_cogvideox/bin/python inference/scripts/evaluate_candidate_validation.py --batch runs/5b-variant-validation-20261125
T2V_cogvideox/bin/python -m unittest inference/tests/test_pooled_variants.py inference/tests/test_motion_directions.py inference/tests/test_pc_energy_analysis.py
```

Full records: `inference/experiment_records/20261125_sensitivity_variants.json`
and `inference/experiment_records/20261125_candidate_validation.json`.
Local viewing artifacts are `runs/5b-pooled-variants-20261125/combined_comparison.png`
and `runs/5b-variant-validation-20261125/analysis/three_scene_overview.mp4`.
The latter contains new baseline videos, not guided improvements. The candidate
is retained as an unsuccessful validation result; future work must establish
within-prompt physical-error discrimination and action preservation before
promoting it to a latent guidance objective.

### Isolated Wan2.1 environment

Wan2.1 uses `T2V_wan21`, separately from the existing CogVideoX environment and
its editable Diffusers fork. From the repository root, recreate and activate it:

```bash
uv venv --python 3.10 --managed-python T2V_wan21
uv pip sync --python T2V_wan21/bin/python --index-strategy unsafe-best-match requirements-wan21.lock
source T2V_wan21/bin/activate
export CUDA_VISIBLE_DEVICES=0
```

The runtime pins PyTorch 2.6.0/CUDA 12.4, Diffusers 0.35.1 and Transformers
4.51.3. Direct dependencies are in `requirements-wan21.in`; the lock file also
pins transitive dependencies. Do not install these into `T2V_cogvideox` or
install `finetune/diffusers` into the Wan environment.

Validate imports, frozen-model input gradients and GPU 0 BF16 autograd with:

```bash
python inference/scripts/check_wan21_environment.py --cuda \
  --output runs/wan21-environment-20261119/validation.json
```

The check requires the existing native source in `ckpt/vjepa2-source` (prepared
by `inference/download_physics_encoder.py`). It uses tiny randomly initialized
Wan and V-JEPA2 models on CPU and a small CUDA matrix operation. It does not
download Wan weights, generate video, or validate the full guidance pipeline.
The Wan runner and guidance adapter remain to be implemented; see
`inference/experiment_records/wan21_transition_20261119.json` for the protocol.

### Physics-guided CogVideoX prototype

The slides define the main method. The original CogVideo final-rollout code is
kept as an ablation; see the [implementation comparison and review](inference/METHOD_REVIEW.md)
for differences, fixes, and validation limits.

This implements the research-note pipeline: frozen V-JEPA2 features → temporal
boundary scores → temporal NMS → Gaussian temporal masks → denoising latent
corrections. `baseline`, `global-guidance`, and `event-guidance` share the same
runner and generation settings. Use the same exact VideoPhy prompt and seed for
each method:

```bash
source T2V_cogvideox/bin/activate
python inference/download_physics_encoder.py

# Keep CogVideoX and V-JEPA2 on physical GPU 0.
CUDA_VISIBLE_DEVICES=0 python inference/cogvideox_baseline.py \
  --method event-guidance --world-device cuda:0 \
  --prompt "$(sed -n '17p' inference/videophy_detailed.txt)" --seeds 42
```

Replace `event-guidance` with `global-guidance` for guidance without the temporal
mask, or with `baseline` for the original generator. V-JEPA2 uses the official
ViT-L target encoder and a pinned source revision. The setup script records the
checkpoint URL, file size, and SHA-256. No encoder, VAE, or generator weights are
trained.

The slides do not specify a scalar Jacobian reduction or all numerical details.
This is an explicit **prototype**, not a validated reproduction of unpublished
code. Its scalar energy is a finite-difference Rademacher estimate of the squared
Frobenius norm of the globally pooled encoder Jacobian, divided by output
dimension. The latent update subtracts the RMS-normalized energy gradient,
weighted by the temporal mask. `energy_reduction=local` is an optional ablation
that measures sensitivity before temporal pooling; the default `global` retains
the original globally pooled energy and masks only its gradient.

Parameters are in `inference/configs/physics_guidance.json`. Initial development
defaults use 16 uniformly sampled frames, a 256-pixel V-JEPA2 crop, half-resolution
VAE decoding **only for guidance**, one finite-difference probe, strength 0.005,
and corrections at zero-based steps 30 and 40 of a 50-step run. The VAE backward
path uses FP32, then restores the baseline FP16 dtype for final video decoding.
Decoder activations and causal caches are offloaded to CPU without detaching
their gradients. This uses host RAM and adds CPU/GPU transfer overhead.
The half-resolution 49-frame backward test used over 130 GiB of host memory;
this is a resource-intensive development prototype. A smaller `decode_scale`
reduces memory use but also changes the video used to compute the energy.
The denoiser output is detached when differentiating the predicted clean video;
the VAE, preprocessing, and world encoder remain differentiable with respect to
the latents. These are approximations and unvalidated hyperparameters. A final
video still has the baseline resolution and frame count. Guidance currently
supports the native DDIM scheduler with model CPU offload or no offload.

Each run records these choices in `manifest.json`. Per-video `guidance_*.jsonl`
files record event scores, selected frame positions, temporal masks, energy,
gradient and update magnitudes, probe seeds, and guidance time. An applied update
or lower energy does not establish improved physical plausibility; evaluate with
independent judgments and metrics. Event selection uses feature change as a
heuristic and does not itself detect physical violations. The generation loop
still evaluates all frames; temporal masking alone is not a speedup.

Run the mathematical checks without downloading weights or using a GPU:

```bash
python -m unittest discover -s inference/tests -v
```

### Current inference research checkpoint (2026-11-19)

This local research extension uses frozen V-JEPA2 encoder sensitivity as an
experimental guidance objective. Its physical validity remains unproven.
CogVideoX-2B runs are development experiments; the research specification's
CogVideoX-5B target has a separate BF16 runner configuration and baseline-screened
pilot workflow. Consult run manifests for actual completion and results. See [AGENTS.md](AGENTS.md) for
the current GPU, prompt, and methodology constraints.

- Prefer exact entries from `inference/videophy_detailed.txt`, recording source
  lines and hashes. Compare baseline and guidance with identical prompts, seeds,
  checkpoints, and generation settings. Historical short-prompt runs follow a
  different protocol.
- `checked-rollout` evaluates sensitivity after completing the remaining DDIM or DPM
  steps, estimates latent directions by finite differences, and accepts bounded
  updates only when both fit and separate check probes reduce energy. Rejected
  candidates leave the latent unchanged. These checks do not measure physics.
- `inference/scripts/run_checked_comparison.py` and
  `run_diverse_checked_comparison.py` generate matched comparisons. The
  `run_guidance_response_pilot.py` diagnostic varies timing, repetition, and
  magnitude on two non-ball VideoPhy prompts. These queues use physical GPU 0,
  a shared project lock, a memory availability check, and pinned source hashes.
- `inference/scripts/audit_guidance_contract.py` checks encoder/input contracts;
  `screen_sensitivity.py` measures energy stability and forward costs on saved
  videos. Guidance energy, pixel changes, physical plausibility, and visual
  quality must be interpreted separately.

The queue scripts are research harnesses for this workspace. Some preparation
paths and prompt provenance reference historical files under `runs/`; those
artifacts must be available to reproduce the corresponding preparation step.
Run manifests, logs, videos, checkpoints, and the local Python environment remain
excluded from Git. The historical audit documents preserve their original run
settings, including older GPU assignments; they do not override current policy.

Methodology references include [VideoREPA](https://arxiv.org/abs/2505.23656) for
relational alignment and detailed-prompt evaluation, and
[TITAN-Guide](https://arxiv.org/abs/2508.00289) for forward-mode directional
guidance. The current finite-difference rollout implementation is not a
TITAN-Guide reproduction, and neither reference validates the sensitivity energy
used here. No TITAN-Guide implementation is included in this checkpoint.

### Dataset download
Download the [OpenVid](https://github.com/NJU-PCALab/OpenVid-1M) dataset used in VideoREPA. We use parts 30–49 and select subsets containing 32K and 64K videos, respectively. The corresponding CSV files are located in `./finetune/openvid/`.

```bash
pip install -U huggingface_hub

# Download parts 30–49
huggingface-cli download --repo-type dataset nkp37/OpenVid-1M \
--local-dir ./finetune/openvid \
--include "OpenVid_part3[0-9].zip"

huggingface-cli download --repo-type dataset nkp37/OpenVid-1M \
--local-dir ./finetune/openvid \
--include "OpenVid_part4[0-9].zip"
```

Then unzip into `./finetune/openvid/videos/`.

### Training 

```bash
# Download pretrained CogVideoX checkpoints
huggingface-cli download --repo-type model zai-org/CogVideoX-2b --local-dir ./ckpt/cogvideox-2b
huggingface-cli download --repo-type model zai-org/CogVideoX-5b --local-dir ./ckpt/cogvideox-5b

# Download pretrained vision encoder such as VideoMAEv2, VJEPA and put them into ./ckpt/. Such as ./ckpt/VideoMAEv2/vit_b_k710_dl_from_giant.pth

# Precompute video cache (shared for 2B/5B)
cd finetune/
bash scripts/dataset_precomputing.sh

# Training (adjust GPU count in scripts)
bash scripts/multigpu_VideoREPA_2B_sft.sh
bash scripts/multigpu_VideoREPA_5B_lora.sh
```

### Inference

Inference with the VideoREPA

```bash
# Transform checkpoint to diffuser format (only for sft)
# Put the scripts/merge.sh into the saved checkpoint-xxx/ and run:
bash merge.sh

# Then copy cogvideox-2b/ from ckpt/ to cogvideox-2b-infer/
# Delete the original transformer dir in cogvideox-2b-infer/
# Move the transformed transformer dir into it

# Modify model_index.config in cogvideox-2b-infer/
# "transformer": [
#   "models.cogvideox_align",
#   "CogVideoXTransformer3DModelAlign"
# ],

# Inference
cd inference/
bash scripts/infer_videorepa_2b_sft.sh
# bash scripts/infer_videorepa_5b_lora.sh
```

Or run inference directly with our released checkpoints.
Please download the weights from [Huggingface](https://huggingface.co/aHapBean/VideoREPA) and 

- For VideoREPA-5B, place `pytorch_lora_weights.safetensors` in `./inference/`

- For VideoREPA-2B, place the transformer directory inside `./ckpt/cogvideox-2b-infer/`

```bash
huggingface-cli download --repo-type model aHapBean/VideoREPA --local-dir ./
```

### Reproducing tips

We provide guidance for convenient results reproduction.

All experiments use **seed = 42** by default in our paper. However, note that randomness exists in both **video generation** and **VideoPhy evaluation**, so identical results across different devices (e.g., GPUs) may not be perfectly reproducible even with the same seed.

To reproduce demo videos, simply download the released [VideoREPA](https://huggingface.co/aHapBean/VideoREPA) checkpoints and run inference — similar videos can be generated using **VideoREPA-5B** (or **2B**).

To approximately reproduce the **VideoPhy scores**, you may either:
- Use the released evaluation videos, or  
- Run inference with the released checkpoints.

After the code release, we reproduced **VideoREPA-5B** on a **different device** and found differences in results due to randomness in the benchmark and generation process. Adjusting certain parameters such as `proj_coeff` (from **0.5 → 0.45**) helped restore the reported results, since the original settings were tuned with a different environment (device).

| Model | SA | PC |
|--------|------|------|
| VideoREPA-5B (reported) | 72.1 | 40.1 |
| VideoREPA-5B (reproduced) | 74.1 | 40.4 |

Changing the seed slightly may also help. It is expected that you can reproduce the performance trends without further parameter tuning.

## Contact

If you have any questions related to the code or the paper, feel free to email Xiangdong (`zhangxiangdong@sjtu.edu.cn`).

## Acknowledgement

This project is built upon and extends several distinguished open-source projects:

- [**CogVideo**](https://github.com/zai-org/CogVideo): A large-scale video generation framework developed by Tsinghua University, which provides the core architectural foundation for this work.  

- [**finetrainers**](https://github.com/huggingface/finetrainers): A high-efficiency training framework that helped enhance our fine-tuning pipeline.

- [**diffusers**](https://github.com/huggingface/diffusers): A go-to library for state-of-the-art pretrained diffusion models for generating images, audio, and even 3D structures of molecules.

## Citation

```
@article{zhang2025videorepa,
  title={VideoREPA: Learning Physics for Video Generation through Relational Alignment with Foundation Models},
  author={Zhang, Xiangdong and Liao, Jiaqi and Zhang, Shaofeng and Meng, Fanqing and Wan, Xiangpeng and Yan, Junchi and Cheng, Yu},
  journal={arXiv preprint arXiv:2505.23656},
  year={2025}
}
```

### More Generated Videos

<table border="0" style="width: 100%; text-align: center; margin-top: 1px;">
  <tr>
    <td><video src="https://github.com/user-attachments/assets/6ae1ef3f-5cf8-491b-87bb-5c53384ae74e" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/de55cc3e-64ed-4961-bde4-ae84e1f47a93" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/59a6a046-6b6d-4c1c-8f50-af12a943d9f3" width="100%" controls autoplay loop muted></video></td>
  </tr>
  <tr>    
    <td><video src="https://github.com/user-attachments/assets/a529ad95-b0d6-40f7-aa87-1c2e0c68a923" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/d09520cf-d305-48b3-a8ab-c2619f343a84" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/d86ee8a1-3448-4344-89d4-4f04f60bb3dd" width="100%" controls autoplay loop muted></video></td>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/c377ad89-6324-486d-86fb-6489dec1d6af" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/2d01754d-5b4d-4f13-9c75-298af07701dd" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/88f5a3f1-a626-445e-a310-1f76753a6a74" width="100%" controls autoplay loop muted></video></td>
  </tr>

  <tr>
    <td><video src="https://github.com/user-attachments/assets/6fed6cc7-3b64-4821-aec3-8727a26f8a44" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/240fa721-08b9-4168-8659-024472ea7155" width="100%" controls autoplay loop muted></video></td>
    <td><video src="https://github.com/user-attachments/assets/040e37f2-ee6c-47ee-8953-bd7814695226" width="100%" controls autoplay loop muted></video></td>
  </tr>

</table>
