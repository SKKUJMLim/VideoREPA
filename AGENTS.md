# GPU assignment

- Run this project's GPU experiments on physical GPU 0, as requested by the
  user on 2026-11-18. This supersedes older GPU 1 and split-GPU examples in
  project documentation and experiment scripts.
- Keep both the generator and guidance encoder on physical GPU 0 when using
  CUDA. With `CUDA_VISIBLE_DEVICES=0`, both use logical `cuda:0`.
- Inspect launch commands for hard-coded device assignments before starting
  an experiment. Do not move work to another physical GPU without the user's
  instruction.

# Research specification

- The user's research specification is in
  `/home/jm.lim/.codex/attachments/5ab8c754-c230-454a-bfae-2d70de85e827/Pasted text.txt`.
  Read it when resolving methodology questions. Treat its reported historical
  settings as claims to compare against actual code and run manifests.
- The objective is training-free physics guidance using the input Jacobian
  sensitivity of the frozen V-JEPA2 vision encoder. Predictor omission is
  intentional, not a defect; do not replace this objective with prediction
  error without a new user instruction. Sensitivity as a physical anomaly
  signal is a hypothesis to validate, not an established physical reward.
- Freeze model parameters while preserving the required input derivatives in
  autograd implementations. Distinguish finite-difference latent guidance from
  direct autograd; do not describe one as an equivalent reproduction of the
  other, or assume rollout is superior.
- The planned event extension uses spatially pooled temporal features,
  before/after cosine distance, Top-K with temporal NMS, and a Gaussian temporal
  mask. Audit token-to-video-to-latent time mapping. Distinguish masking the
  global-energy gradient from redefining the energy over selected events.
- The specification targets CogVideoX-5B. Existing VideoREPA runs inspected in
  this session use CogVideoX-2B and are development evidence, not 5B results.
  Do not silently change checkpoints or relabel historical runs.
- Compare unguided, global, and event guidance under matched conditions and
  report physical plausibility, visual quality, temporal consistency, runtime,
  and memory separately. A lower sensitivity energy or a nonzero latent update
  alone does not demonstrate better physics.
- The user requests alternative methodology if improvements are absent
  (2026-11-18). Investigate objective validity, event localization, and update
  mechanics separately; do not simply increase guidance strength or assume
  rollout/event-autograd must work. Compare candidates under matched compute
  budgets and evaluate on held-out prompts/seeds. A one-seed late-step pilot
  does not establish failure of all sensitivity-based guidance. Keep predictor
  rewards and counterfactual prompting explicitly separate from the current
  encoder-only Jacobian research hypothesis.
- The user requests TITAN-Guide (ICCV 2025) as a methodology reference
  (2026-11-19): https://arxiv.org/abs/2508.00289 and
  https://github.com/sony/titan-guide . Sections 4.1-4.2 describe rollout-based
  loss evaluation, forward-mode directional derivatives, and random,
  score-based, and sampled-gradient direction guesses. Distinguish its outer
  latent-loss JVP from our encoder-input sensitivity energy and our current
  finite-difference directional estimator. It does not establish physics
  validity of that energy or superiority of rollout in our setting.
- When adapting TITAN-Guide, separately compare direction quality and derivative
  estimator under measured compute/memory budgets. Convert CogVideoX v-prediction
  appropriately before interpreting denoiser output as epsilon/score. Preserve
  V-JEPA2 temporal context when exploring event-based sampled directions; do not
  directly copy the paper's two-frame sampling into the video encoder.
- Audit the selected public implementation against the paper before reuse:
  `methods/titanguide.py` currently uses `torch.func.jvp` but hard-codes a
  one-step inner rollout plus a clean estimate; `titanguide_styleguide.py`
  uses five inner steps and a sampled-gradient direction. The paper's full
  rollout formulation and these code paths must not be silently equated.

# CogVideoX prompt protocol

- As requested on 2026-11-19, primarily select exact prompts from
  `inference/videophy_detailed.txt`. Record source line numbers and hashes.
  Prefer diverse non-ball scenes; do not substitute custom or VideoPhy2 prompts
  into a batch described as using this file.
- Include diverse physical phenomena, as requested by the user on 2026-11-18;
  do not center evaluation solely on balls. Cover interactions such as falling
  objects, sequential contacts, fluids, and deformable materials, with the same
  generation and guidance conditions across each matched pair.
- Use detailed prompts for CogVideoX experiments, as requested by the user on
  2026-11-18. VideoREPA (NeurIPS 2025), Section 4.2 and Appendix E, expands
  VideoPhy prompts and uses VideoPhy2's supplied upsampled prompts. Its figure
  captions show short descriptions, not the actual generation inputs.
  Reference: https://papers.nips.cc/paper_files/paper/2025/file/b1d4973f5d21708abef3cd6f17d842c8-Paper-Conference.pdf
- Prefer the matched entries in `inference/videophy_detailed.txt` and the
  `upsampled_caption` column of `inference/videophy2.csv` for benchmark scenes.
  Preserve prompt provenance; label custom prompts separately. Custom expansion
  should clarify the scene, action sequence, and effects while preserving the
  intended task. Appendix E's VideoPhy rewrite template requests under 150 words;
  this is distinct from the model's tokenizer limit.
- Freeze the exact detailed text before generation and share it across baseline
  and all guidance conditions. Check actual tokenizer length (the current runner
  permits 226 tokens); do not silently truncate or independently rewrite prompts
  for different methods. Changing a prompt requires a matched baseline rerun.
- Keep historical short-prompt results as exploratory records. Do not describe
  them as following the detailed-prompt evaluation protocol or infer that prompt
  expansion alone improves physical plausibility.
- VideoREPA trains token-relation alignment, principally using VideoMAEv2.
  Our frozen V-JEPA2 input-sensitivity guidance is a different, training-free
  hypothesis; the paper does not validate our Jacobian energy or update rule.
