# VideoREPA (NeurIPS 2025)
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
