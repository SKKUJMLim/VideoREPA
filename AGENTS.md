# GPU assignment

- DIRECTION STUDY EVALUATION QUEUED (2026-12-07): user explicitly requests
  experiments on methodology candidate. Generation2/8complete, GPU3 waiting
  >=23500MiB due to another workload; leave other processes alone, automatic
  resume already active. Added separate evaluate_st_jepa_direction_gpu3.py,
  tmux st-jepa-direction-eval-gpu3-20261207. Wait for all8generationoutputs,
  then GPU3 lock/memory admission. Score raw4+clip4+balanced4 with PC/SA,
  plus baseline line1 repeated historical PC/SA control (26records). Reuse
  matching historical CogVideoX/VideoREPA scores. Strict checkpoint revision,
  input/hash parity and deterministic official evaluator retained. Descriptive
  paired4prompt statistics only; actual video review still pending. Paired
  aggregation test passed. evaluation_plan.json+evaluation_source snapshot
  are separate additions; neither generation protocol nor frozen sources changed.

- GRADIENT DIRECTION STUDY (2026-12-07): user asks how to change videos;
  launched GPU3-only runs/5b-st-jepa-direction-guidance-gpu3-20261207, tmux
  st-jepa-direction-gpu3-20261207. New st_jepa_balanced_guidance.py and
  run_st_jepa_balanced_study.py; all old sources/protocols preserved.
  8jobs: lines10/40/50/59 x clip3 / channelcap10. Same energy, native-post-DPM
 1%next-state RMS, steps25/30/35/40/45, seed42 as matched raw-state control
  in prior state-study. clip3 caps coordinates at3*globalrawRMS; channelcap10
  suppresses dominant channel RMS toward medianpositivechannelRMS with
  gains clamped[.1,1], then sameglobalRMSupdate. No temporal masking/lowpass.
  Both preserve coordinate signs and clean-space local descent; direction
  transfer to next noisy state remains an approximation, not full noisy-gradient.
  CPUtests2passed; saved line10 gradient channel0energy92.8% drops64.9%clip
  and43.1%channelbalance; not proof of better images. Logs before/after
  concentration eachstep. Compare baseline/matchedraw/new with player,
  perframe differences and two finalenergyprobes. Motion review remains
  manual/pending; no visible/physical success claim yet. GPU0 batch untouched.

- TRANSMISSION CAUSE DIAGNOSTIC (2026-12-06): user repeatedly asks why
  latent perturbations barely change final videos; cause is NOT established.
  GPU3 state-study12/12 completed. Started separate one-prompt trace at
  runs/5b-st-jepa-transmission-diagnostic-gpu3-20261206, tmux
  st-jepa-transmission-gpu3-20261206; diagnose_st_jepa_transmission.py.
  Line10 seed42: baseline then single physical-energy impulse at25 and an
  isotropic random impulse of equal1% next-state RMS. Each step verifies
  actual transformer input equals previous corrected/cast scheduler output;
  shared RNG and all pre-intervention predictions must match. Saves trajectory
  divergence, selected tensors, actual clean-gradient temporal/channel/top1%
  concentration, final latent and raw pre-MP4 pixels. This distinguishes
  transmission, later attenuation, decoder insensitivity and compression.
  The random control matches global RMS only; no matched spectrum claim.
  No causality/physics conclusion until results. GPU0 full batch unchanged.

- VISIBLE-CHANGE GUIDANCE FOCUS (2026-12-05): user asks to use the minority
  JEPA guidance reference to define guidance that changes videos. New separate
  batch runs/5b-st-jepa-state-guidance-gpu3-20261205 queued behind existing
  GPU3 study via .gpu3-research.lock; tmux st-jepa-state-guidance-gpu3-20261205.
  st_jepa_state_guidance.py computes same frozen clean-energy gradient then
  transfers it to an explicit POST-native-DPM next-noisy-state update with
  RMS magnitude1% of native next state. This is NOT full noisy-latent gradient
  through denoiser and NOT exact reproduction of the cited paper. Native DPM
  prediction history is retained as an explicit state intervention. No
  equivalent clean-after energy is claimed; finalMP4 scored with both probes.
  Three conditions x lines10/40/50/59: raw direction5steps[25,30,35,40,45],
  spatial Fourier lowpass direction same5steps (radial cutoff.125 cycles per
  latent pixel; no temporal filtering), raw earlier8steps[10,15,...,45].
  Energy itself unchanged. CPU tests pass actual next-state1% RMS, projector,
  native RNG/history and zero-strength equality. GPU execution/results remain
  pending when registered. Both existing batches' frozen sources/protocols
  preserved. Record20261205_st_jepa_state_guidance.json. Pixel differences
  and density-proxy reductions alone cannot establish physical improvements.

- USER-REQUESTED REFERENCE (2026-12-05): Beyond Generative Priors: Minority
  Sampling with JEPA-Guided Diffusion (Park/Um, ICML2026), arXiv2605.24631,
  https://proceedings.mlr.press/v306/park26z.html. Paper sections3.2/4.2/4.3,
  Algorithm1 and official latent_sdxl.py reviewed at88e2241e9ce7ff2453e0bd983aef0c8fc60e7f2d.
  Reference record inference/experiment_records/20261205_jepa_guided_minority_reference.json;
  PDF/code snapshot in runs/references/jepa-guided-minority-20261205.
  Minority objective reduces JEPA log-volume, opposite our density-proxy
  direction. Adaptive RSVD output subspace/top-k differs from fixed input K8
  sketch. Official code backprops through denoiser to noisy latent and updates
  zt before noise re-prediction; paper Algorithm1 instead corrects xt-1 with
  gradient w.r.t.xt. Do not conflate them. Stop-gradient basis does not eliminate
  Jacobian derivatives. Deferred g_start_t=.8 skips first20%, not80%. Reference
  only: no current protocol/source/energy changes authorized by this message.

- GPU3 POSTPROCESSING REPAIR (2026-12-05): first three .03x5 clips
  (10/40/50) generated successfully but final_energy serialization failed:
  scorer already returns probe_seed, duplicated in dict kwargs. Comparison,
  guidance and transmission artifacts intact; no regeneration needed.
  Fixed runner only; original experiment.json and all GPU0 sources unchanged.
  Runtime amendment postprocessing_repair_20261205.json records replacement
  runner hash and extra regression test; two serialization tests pass.
  Active old worker line59 must finish untouched. Replacement coordinator
  tmux st-jepa-exploration-repair-20261205 waits batch lock; old coordinator
  exits at next original source-hash audit, then new one repairs all saved
  clips with encoder-only scoring before remaining .10x5/.03x15 jobs.
  Saved-video hashes verified. Original failed manifests preserved. Old
  missing generation timing remains null. Three .03x5 cases show no larger
  final pixel difference than .01x5; not evidence of physical improvement.

- GPU3 EXPLORATION REAUTHORIZED (2026-12-05): user explicitly requests
  keeping the full dataset generation unchanged while experimenting on GPU3
  to produce visible guidance effects. GPU0 full342 protocol/sources stay
  frozen. Separate batch runs/5b-st-jepa-exploration-gpu3-20261205, tmux
  st-jepa-exploration-gpu3-20261205, runner run_st_jepa_exploration.py.
  First registered development series: lines10/40/50/59, strength.03 and.10
  at [25,30,35,40,45], then strength.03 at [20,22,...,48] (15updates).
  Twelve matched seed42 videos; reuse baseline and original1%five-update
  outputs; no reserved/holdout prompts. Energy unchanged, no line search.
  ObservedSTGuidance records actual one-step DPM/BF16 transmission using
  cloned RNG; native trajectory/history/RNG equality test passed. Final MP4
  energy uses both20261203/20261204 probes; latter never guides. Three-way
  comparisons and pixel differences are descriptive, not physics scores;
  continuous motion review and PC/SA are not automated in this batch.
  GPU3 and host-memory locks retained; simultaneous large VAE backward is
  serialized, potentially slowing GPU0 without changing its results. Do not
  restore the retired GPU0/3 full-dataset driver. New authorization supersedes
  earlier GPU3-release instruction only for this separate exploration.

- GPU0-ONLY OVERRIDE (2026-12-04): user explicitly released GPU3 and requests
  all remaining generation only on GPU0. GPU3 owned worker cancelled; old
  two-GPU supervisor retired without interrupting GPU0 sample47, which
  completed.47/342done. All remaining lines, including interrupted48, now
  queued on0 via run_st_jepa_gpu0_only.py and resume_st_jepa_full.sh;
  tmux st-jepa-gpu0-only-20261204. Later energy/PC/SA evaluation also runs on0
  to keep3 released. Never restart the old two-GPU driver for this batch.
  Frozen sampling sources,energy,parameters,prompts,seeds,protocol and all
  completed videos preserved; runtime adapter sources/checksums/snapshots in
  batch/gpu0_only_transition_20261204.json. GPU0 currently waits for>=23500MiB
  free due to an unrelated user's process; do not stop that process. Root
  status.json is authoritative for current active line and total completion.
  No new permission is needed to resume automatically when memory is free.

- ST-JEPA-SCORE RESUME AFTER OOM (2026-12-03): initial full batch stopped
  07:17UTC (16:17KST) at line4 step45 VAE backward; owned sibling line3
  terminated by coordinator. Exactly lines1/2 complete; hashes/source/config
  reverified. 13.52GiB allocated +8.11GiB reserved-unused suggests allocator
  fragmentation. Enabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;
  actual expandable CUDA segment verified. Frozen sources/protocol/energy/
  guidance unchanged. Restart via `bash inference/scripts/resume_st_jepa_full.sh`,
  tmux `st-jepa-resume-20261203`, GPUs0/3. Reuse1/2; incomplete3/4 archived
  and regenerated from seed42 (no latent checkpoint). Runtime amendment and
  original failure state in batch/resume_allocator_20261203.json. Dec4 10:36KST
  verification:38/342 completed, including line4 step45/native DPM history;
  36 additional clips after restart without observed OOM recurrence. Frozen
  source and completed video hashes verified; lines39/40 active. Prior6day ETA
  was uninterrupted-runtime estimate, not guaranteed completion date.

- NEW FULL ST-JEPA-SCORE AUTHORIZATION (2026-12-03): user explicitly fixes
  normalized temporal-concat representation (spatial mean /sqrt(Tprime)),
  K8 central input finite differences at RMS.01, seed20261203, ridge1e-6,
  E=-logdet(QTQ+epsilonI)/(2K). Manifold/implicit-density motivation retained;
  exact density/full-spectrum claims prohibited. Use analytical dE/dQ and
  sequential recomputation, FP32 encoder/VAE gradient and FP64 small Gram.
  Five pre-DPM clean-latent updates [25,30,35,40,45], magnitude.01 RMS,
  seed42, no predictor/rollout/shuffle/reference/additional losses/line search.
  Always log pre/post energy, including increases; save spectrum and exact
  scale/normalized-logdet decomposition with explicit s=0 handling.
  No performance pilot, parameter search or IntPhys eligibility gate. After
  numerical, gradient, scheduler, memory/runtime validation passes, run all
 342videos (exclude135/322), evaluate332; preserve10reserved lines unchanged.
  Primary/independent final scoring seeds20261203/20261204; latter never guides.
  Baseline/REPA/oldguidance scores reused; no VideoPhy AUROC. Actual motion
  review required separately from rendered sheets. Batch
  `runs/5b-st-jepa-score-full-20261203`; new core st_jepa_score.py and
  st_jepa_guidance.py; resumable coordinator run_st_jepa_full.py.
  GPU0/3 authorized and initially free; do not touch GPU1/2 users. Current
  implementation validation PASSED:5unit tests; native50step zero-guidance
  MP4 exact-baseline hash; native direct/sequential gradient relative error
  9.95e-7. FP32 finite-difference failures retained; independent FP64 directional
  differences converge to FP32 analytical gradient (.65%, .10% errors).
  Exact custom causal-chunk VJP with CPU cache boundaries and native per-resnet
  checkpoints passes original small VAE output/gradient parity. Full720x480x49
  clean-latent correction passed in345.40sec (VAE backward285.63sec), peak
  GPU16.06GiB, correction.00999999 RMS. Encoder/VAE FP32, Gram FP64.
  Earlier memory failures and776sec reference preserved. Two-GPU generation
  serializes VAE backward with shared host-memory lock; do not promise a
  twofold speedup. Full342 generation STARTED on GPUs0/3,171videos each,
  tmux `st-jepa-full-20261203`; native sources/config frozen in experiment.json.
  Evaluation and comparison render stages automatically follow; actual motion
  review remains pending. No performance gate/tuning. Record
  `inference/experiment_records/20261203_st_jepa_score_full.json`.

- INTPHYS2 VoE EVALUATION COMPLETED (2026-12-03): all1072clips scored for
  both stages; Main253scenes/506contrasts. Accuracy/scene-cluster95%:
  sensitivity52.57%[48.22,57.11], prediction uniform16 52.96%[49.60,56.32],
  primary sliding max49.21%[45.06,53.36], sliding mean50.40%[46.84,53.95].
  Primary gain vs sensitivity -3.36pp CI[-9.68,+2.77]; predefined guidance
  eligibility fails. No new generation launched. None establishes above-
  chance overall discrimination in this fixed ViT-L setup; not a paper
  ViT-H or WMReward reproduction and not evidence against all predictors.
  Main63.04% clip maxima occur in early2/6-frame contexts; event localization
  is not established. Mean sensitivity.736sec/video; prediction2.216sec
  includes uniform+all sliding scores, decode and preprocessing. All1072
  uniform input hashes match between methods; raw-file ranking independently
  recomputed; frozen source snapshots verified. Results/figure/diagnostics in
  `runs/intphys2-voe-20261203`; record
  `inference/experiment_records/20261203_intphys2_voe.json`.

- BOUNDED INTPHYS2 VoE EVALUATION AUTHORIZED (2026-12-03): user requested
  sequential evaluation of current finite perturbation sensitivity, then
  V-JEPA2 prediction surprise on the same public possible/impossible clips.
  Batch `runs/intphys2-voe-20261203`, detached tmux of the same name; GPU0/3
  split by whole quadruplet under existing shared locks. Debug60/Main1012
  downloaded at pinned HF revision; no HeldOut access or generative use of
  dataset. Frozen protocol records source/checkpoint/video hashes. Existing
  ViT-L checkpoint online encoder/predictor strictly loaded; EMA target and
  masked-context leakage checks passed. Global16 sensitivity unchanged;
  prediction uses uniform16 plus frame-step10 sliding16/context8, primary
  max surprise. No Main-label sign/context/epsilon selection. Main253scene
  clusters/506contrasts, bootstrap preserves both pairs; Debug5base scenes
  have3 render repetitions. Run both evaluations then report discrimination
  and cost; eligibility for later guidance is not proof of generative repair.
  No automatic generation or restart of previously stopped continuous work.

- USER-REQUESTED MEDIA CLEANUP COMPLETED (2026-12-03): deleted353 MP4
  renderings:342 old CogVideoX/VideoREPA two-way comparisons superseded by
  verified latest three-way comparisons;8 old frequency three-way renders
  superseded by joint four-way renders;3 completed two-step smoke videos.
  Preserved all unique full-generation/research samples including guide50
  failures, all342 current three-way comparisons,8 joint four-way renders,
  and every non-media log/config/score. Consolidated22 byte-identical copies
  with atomic hardlinks, preserving filenames and hashes. Freed337059840
  allocated bytes (321.45MiB);1400 protected path hashes rechecked; no broken
  symlinks. Audit/replacement mapping: `runs/media_cleanup_20261203.json`;
  per-source-batch media_cleanup_20261203.json documents intentionally missing
  old comparison paths. Historical statuses are immutable generation records,
  not current inventory; do not regenerate intentionally deleted renderings.
  Completed linked MP4s are immutable: never edit their bytes in place.

- FULL GUIDE5 EVALUATION COMPLETED (2026-12-03), explicitly requested by
  user after342/342 generation+comparisons completed Dec2 16:19KST.
  Evaluated332 prompts, keeping10 reserved lines excluded. Matched means:
  CogVideoX PC.392371/SA.632887; VideoREPA .394008/.662942;
  guide5 .390375/.643161. Guidance deltaPC-.001996, descriptive paired95%
  bootstrap[-.005660,+.001649],115up/119down/98ties. DeltaSA+.010274,
  interval[+.000289,+.020979],142up/118down/72ties. Both up61/332.
  New324 excluding8 reused pilot clips yields same no-PC-gain conclusion.
  Final finite-sensitivity energy lower175/higher157; paired reduction vs
  PC gain Pearson.016980/Spearman.001417 (relative reduction likewise near0).
  Energy-lower subset mean deltaPC-.002556. Mean3.319 accepted updates,
  generation8.863min vs baseline4.826min; scorer total4.943sec but callbacks
  240.851sec. No established physical repair or useful PC optimization.
  Two repeated baseline PC/SA controls and8 reused guided scores/logits/input
  hashes exactly match. All5 native next-prediction checks per clip verified.
  GPU0 baseline332 sensitivity scores+guided control complete;8 historical
  baseline and1 guided cross-GPU energies/input hashes exactly match.
  GPU3 evaluator interrupted after529 records(exit143); original prefix kept,
  suffix scenes264..334 completed in tmux,3 overlap records exact; merged668
  scores include332 guided+2 controls. No partial results presented as full.
  Nonblind7-frame contact sheets for fixed lines1..8/all3methods inspected:
  guidance near-baseline appearance/action; no clear repair, limited scope.
  Outputs `runs/5b-guide5-full-evaluation-20261203` (JSON/CSV/PNG/PDF/reviews).
  Record `inference/experiment_records/20261203_full_guide5_evaluation.json`.
  All bounded work complete; no automatic new generation/method tuning.

- USER-REQUESTED RESUME (2026-12-01): after server disconnection, no old
  tmux/worker remained and GPU3 was idle. Full guide5 batch has156 complete
  outputs (148 new+8 reused);154 comparisons completed. Source/config/video
  hashes and all completed traces revalidated; batch lock free. Interrupted
  line156 reached approximately30/50 steps, with no latent checkpoint.
  Restarted original frozen driver in the same tmux name, appending driver
  logs; completed outputs reused, partial line156 preserved by archive_partial
  and regenerated from seed42. Audit: batch/resume_audit_20261201T025040Z.json.
  Same GPU3,342 total, unchanged guidance; no new research/evaluation scope.

- NEW FULL GENERATION AUTHORIZATION (2026-11-30): user explicitly requested
  CogVideoX + five-step guidance for all videos. Fixed original full342
  detailed VideoPhy prompts (344 minus user exclusions135/322), seed42,
  identical guide5 implementation/config from completed frequency study:
  callbacks[25,30,35,40,45], latent strength.01, pooled finite sensitivity,
  normalized-input epsilon.01/K4/seed20261127, candidate E<.99*nominal.
  Batch `runs/5b-perturbation-guide5-full-gpu3-20261130`; driver
  `inference/scripts/run_perturbation_full_gpu3.py`; detached tmux
  `perturbation-guide5-full-gpu3-20261130`. Physical GPU3 only, shared lock
  and18GiB free-memory admission. Eight exact existing guide5 videos and
  logs/terminal energies copied with provenance;334 new videos queued.
  Save all candidate energies, native next-clean parity, final MP4 sensitivity,
  and threeway CogVideoX/VideoREPA/guide5 comparisons. Generation includes10
  reserved lines, but no PC/SA evaluation, viewing or tuning on them. No
  automatic method changes or restart of old continuous research. Nine
  existing scorer/sampler tests passed; real8 reuse/config/source checks and
  wrong-strength/DynamicCFG rejection checks passed. Previous native smoke
  passed with unchanged frozen implementation. Expect about50+hours GPU3
  serial execution at historical9min/video, not a promised completion time.

- BOUNDED JOINT ANALYSIS COMPLETED (2026-11-30): user requested comparison
  together with CogVideoX and VideoREPA. Original dataset generation finished
  684 videos/342 pairs on Nov29; perturbation frequency study finished24
  conditions/8 scenes on Nov30 (8 reused baselines,16 new guided samples).
  New analysis only, no new video generation or continuous research restart:
  `runs/5b-joint-model-guidance-analysis-20261130`. GPU3 VideoCon evaluated664
  existing videos/332 matched prompts, leaving10 reserved lines unexamined.
  Mean PC CogVideoX.392371/VideoREPA.394008; paired delta+.001637,
  descriptive95% bootstrap[-.013999,+.017243],151up/150down/31ties.
  SA delta+.030055, interval[-.000432,+.060875]; no established aggregate
  advantage in this single-seed development setup. Eight joint scenes:
  PC baseline/REPA/guide5/guide50=.149872/.152054/.138275/.225060;
  SA=.684998/.648071/.668884/.063434. Guide50 SA decreases8/8, both
  PC+SA improve0/8. Visual sheets inspected: white-background graphic scene
  collapse in bottle12/wheel26/ink257; unstable swing rope-seat connection.
  Do not promote guide50 PC gain as physical repair. Guide50 final MP4 energy
  lower than baseline only3/8; guide5 only2/8. Mean generation4.88/5.20/9.00/
  43.09min respectively; guide50 scorer total49.04sec but candidate evaluation
  2228.89sec. Average accepted2.5 vs33.25; timing/early exposure/cumulative
  budget differ, so frequency alone is not isolated. All8 repeated baseline
  PC/SA/logits/processed input hashes exactly match; all332 configurations and
  source hashes verified. Fourway videos/figures/CSV/JSON and documented
  nonblind visual reviews saved. GPU0 eight REPA energy scores and GPU3
  evaluations complete. No additional experiments authorized by this analysis.
  Record: `inference/experiment_records/20261130_joint_model_guidance_analysis.json`.

- NEW DEFERRED AUTHORIZATION (2026-11-27): user explicitly requested the
  perturbation-guidance frequency comparison AFTER the running GPU3 dataset
  experiment finishes. Prepared and queued one bounded GPU3 study in
  `runs/5b-perturbation-frequency-after-dataset-20261127`, detached tmux
  `perturbation-frequency-after-dataset-20261127`. CPU waiter requires original
  dataset driver inactive, free batch lock, complete684videos/342pairs and hash/
  configuration verification; failed/stopped predecessor cannot trigger study.
  Eight fixed development lines32/12/26/59/111/133/171/257, seed42, matched
  CogVideoX5B BF16/DPM50/DynamicCFG6. Reuse eight baseline clips from completed
  dataset; generate16 clips: guidance at[25,30,35,40,45] versus all[0..49].
  Only schedule differs: latent strength1%, normalized-input perturbation
  epsilon.01, four fixed Gaussian probes seed20261127, strict relative energy
  decrease>1% required. Positive sensitivity objective, not JEPA-SCORE/local
  Jacobian claim. No PC feedback/sign tuning or automatic method promotion.
  Step0 alpha0 uses continuous normalized v-CFG residual direction; steps0..48
  use audited next-clean estimates, terminal49 decodes final latent directly.
  CPU native50-step simulations verify49 next-clean matches, terminal behavior,
  preserved DPM history/RNG and no-update parity. Five new tests pass (plus
  four scorer tests from offline audit). Real GPU2-step baseline/no-update
  bitwise-video parity and active guidance smoke are queued FIRST, after dataset
  completion; failure stops the study. Record final MP4 sensitivity, PC/SA,
  scheduled/accepted updates, candidate and whole-video runtime, all-frame
  sheets and threeway comparisons. Previous continuous research remains stopped.

- Perturbation-sensitivity bounded audit COMPLETED (2026-11-27):50 existing
  videos/18 development prompts plus36 freeze/blur controls,86 inputs total,
  3 amplitudes x2 banks x4 probes. Primary normalized-input RMS.01/K4 score
  averages0.3212s versus historical full-logvolume135.26s (different objective,
  scorer-only, noncontemporaneous; no whole-generation speedup measured).
  Primary paired energy reduction versus PC gain Pearson-0.11525/Spearman
  -0.23558. Across prespecified settings Pearson ranges-0.115..+0.386; no
  stable relationship or selected best setting. All18 freeze and18 blur controls
  have HIGHER sensitivity at primary (median12.01x/29.41x); not physical labels.
  Independent K4 banks rank correlation0.9778, but pair-delta signs agree15/18.
  All50 original input hashes match historical exact-Jacobian inputs. Four CPU
  tests pass; native large-amplitude FD disagrees with VJP. Numerical-only
  calibration down to1e-6 found no common tested epsilon with central projected
  derivative relative L2 error<=10% on all3 fixed baselines. Forward repeats and
  grad-mode outputs agree exactly; do not equate finite response to local trace.
  No PC-based sign/scale selection, heldout reads, new guidance video, or restart
  of continuous research. GPU0 audit finished; GPU3 dataset generation continues.
  Records: `inference/experiment_records/20261127_perturbation_sensitivity_result.json`;
  figure/CSV/protocol in `runs/5b-perturbation-sensitivity-20261127`.
  Frozen analyzer source retained; separate serialization adapter converts NumPy
  integer counts to JSON native scalars without changing numerical analysis.

- NEW BOUNDED AUTHORIZATION (2026-11-27, after research stop): user approved
  the proposed perturbation-sensitivity experiment. Run one offline GPU0 audit
  on retained development outputs:50 videos/18 unique prompts, plus first-frame
  freeze and sigma3 spatial blur for18 baselines (86 input variants). Fixed
  normalized-input RMS perturbations .005/.01/.02, seeds20261127/20261128,
  four Gaussian directions per seed, shared across clips/settings. Primary is
  .01/first seed/K4, not selected by PC. Compare against existing PC/SA,
  exact Jacobian trace from retained spectra and three native scalar VJP checks.
  No new diffusion video generation, heldout access, automatic sign/parameter
  selection, or resumption of the former continuous research queues is implied.
  GPU3 dataset generation continues. Frozen protocol:
  `runs/5b-perturbation-sensitivity-20261127/protocol.json`.
  This objective is a forward-only finite-difference Frobenius sensitivity,
  not JEPA log-volume; actual input norm denominator and global pooling before
  squaring. Four CPU math/RNG/gradient tests pass. Native results pending.

- USER STOP (2026-11-27): user explicitly ended ongoing research and requested
  a summary. GPU0 research process group2823581 (coordinator, pilot driver,
  in-flight ink257 baseline worker) was terminated; no forced SIGKILL needed.
  Native projected parity/timing follow-up cancelled before execution. Do NOT
  restart research, finish the eighth pilot scene, or run queued hypothesis/
  validation experiments without a new user instruction. Earlier continuous
  research permissions below are superseded. The separately requested GPU3
  full two-model dataset generation remains running.
  Final evaluated data: full13 matched threeway scenes, strength pilot7/8 scenes
  (28videos). The two datasets overlap in lines12/32;1% union has18 distinct
  prompts. Full13 guidance mean deltaPC+0.0146109/deltaSA+0.00206581 at9.14x
  runtime. Pilot7 deltaPC for0.5/1/2%:+0.00802176/+0.000209263/+0.00160435;
  deltaSA:-0.0267857/+0.00409807/-0.0351563. No strength selected. Union18
  energy-reduction versus PC-gain Pearson-0.08835/Spearman-0.28817.
  Descriptive single-seed development evidence, no independent validation or
  established general physical repair; newest final visual reviews incomplete.
  Summary: `inference/experiment_records/20261127_research_stop_summary.json`.
  Stop evidence: `runs/gpu-reallocation-20261127/research_stop_20261127.json`.

- User-requested media cleanup (2026-11-27): removed29 obsolete legacy
  rendered comparisons/two-step smoke-test videos; consolidated74 byte-identical
  completed sample copies with atomic hardlinks. All sample paths/hashes,
  distinct research outputs, active-batch files, scores/configs/logs remain.
  No PC/quality-based evidence deletion; no new dangling symlinks. Exact
  deleted paths, hashes and storage savings: `runs/media_cleanup_20261127.json`.
  Consolidated completed MP4s share immutable storage; regenerate any changed
  artifact to a new file/directory rather than editing completed samples in place.

- Latest user reassignment (2026-11-27) OVERRIDES older GPU0-full/GPU3-pilot
  allocation below. GPU0 is for continuing physical-guidance research; GPU3
  generates CogVideoX-5B and official VideoREPA-5B for all344 detailed VideoPhy
  lines except the existing user exclusions135/322 (342prompts,684videos).
  No additional exclusions, seed sweep, or model-setting changes. New batch:
  `runs/5b-videophy-pair-gpu3-20261127`, driver `run_videophy_pair_gpu3.py`.
  Reuse28 complete matched old GPU0 videos with copied original manifests and
  per-video `reused_from.json`; reused artifacts are not new replications.
  All remaining dataset generation uses physical GPU3 and its shared lock.
  Dataset output generation does not authorize reading reserved validation
  videos/PC for tuning. Preserve the existing heldout restrictions.

- GPU0 research continuation: `runs/5b-jepa-strength-gpu0-20261127` copies
  23 validated GPU3 pilot videos with original provenance;9 remain across
  stone133,can171,ink257. Separate GPU0 driver/scorer preserve the frozen
  numerical method and settings; use existing GPU0 18GiB PC admission guard.
  `continue_research_gpu0.py` waits for the in-flight coffee13 guidance and
  obtains GPU0's shared lock, verifies no living children, then retires only
  the obsolete full-batch parent. It runs the remaining pilot then the unchanged
  fixed rank64 projected-energy native parity/timing audit on GPU0. Native
  protocol: `runs/5b-projected-native-gpu0-20261127/protocol.json`.
  No strength/energy automatically promoted; all8 visual reviews plus PC/SA
  analysis remain required before broader method/independent validation.
  Old GPU3 pilot/queue retired after active stone1% worker finished; old
  protocols, source snapshots and outputs retained. Transition evidence:
  `runs/gpu-reallocation-20261127/`. Four reuse/GPU/config admission tests
  pass in `inference/tests/test_gpu_role_reassignment.py`.

- Actual evaluation-input recheck:15 completed groups (full11,pilot4),49
  condition instances use exact same generic physics question for PC;SA uses
  original short VideoPhy caption. PC/SA processed-video hashes match within
  each instance. Confirms documented caption-free PC; not evaluator accuracy/
  calibration or49 independent samples. No heldout access/new inference.
  Record:inference/experiment_records/20261127_completed_eval_input_audit.json.

- Hammer111 matched initial-step strength diagnostic:0.5% selects+ with
  energy decrease13.1163;1% selects+48.3524;2% selects-45.3257. All3
  next-clean hashes match. Stronger endpoint is not monotonically better and
  preferred sign flips; not an exact derivative, global strength choice or
  final PC prediction.2% final video still pending. Immutable energy files
  and trace prefixes retained. Record:
  inference/experiment_records/20261127_hammer_first_step_three_strengths.json.

- Hammer111 first nominal step25 exactly matches across0.5/1/2%:noisy
  latent,clean prediction,V-JEPA input hashes,all1023 singular values and
  energy-2329.4008743707973. Physics configs differ only strength. This is
  initial-state parity, not final trajectory/PC/physics evidence. Record:
  inference/experiment_records/20261127_hammer_initial_three_strength_parity.json.

- Hammer111 strength1% completed in43.43min;all5 updates applied
  [25+,30+,35-,40+,45-],all5 native checks pass. All49 frames/overlays and
  native0/14/16/23/24/48 reviewed pre-PC retain strikes, but no established
  sustained insertion or repair over baseline/0.5%. MAE1.429/255,cost8.627x,
  energy78.95%. Fixed-template tracker accepts only8frames (opening/ending
  excluded);0..1px common-valid shifts cannot represent whole-clip insertion.
  No threshold retuning. Pair verified. Record:
  inference/experiment_records/20261127_hammer_alpha010_pre_pc.json.

- Fridge line11 VideoREPA completed in290.16s. All49 plus native14/20/27/
  32/36/48 pre-PC show reaching,door closing,and a blurred hand-held can-like
  endpoint outside. Possible better requested action ending than baseline,
  but specific can identity/grasp/extraction path occluded/blurred; no established
  physical repair. Record:
  inference/experiment_records/20261127_fridge_videorepa_review.json.

- Fridge line11 baseline completed in287.63s. All49 plus native0/14/20/27/
  32/35 reviewed before guidance/PC:hand-held blue can enters upper/right,
  moves down/left near shelf, then door occludes hand/can. Clear shelf grasp
  and outward retrieval not established. Primarily prompt-action noncompletion/
  direction ambiguity, not confirmed physical-law failure; no disappearance/
  interpenetration claim from occlusion. Broad geometry coherent, fine contact
  limited by blur/depth. Frozen threeway batch continues, no new exclusion.
  Record:inference/experiment_records/20261127_fridge_baseline_review.json.

- Wine line10 final: baselinePC0.62109375/SA0.2451171875;VideoREPA
  0.53125/0.26953125;guidance0.65234375/0.26953125. Guidance gains
  PC0.03125/SA0.0244141 (same-logitFP32 confirms), while final energy rises
  22.2972. No established visual physical repair; pouring preserved. Cost9.16x.
  Full11-scene mean deltaPC0.0184215, descriptive bootstrap[0.00208518,
  0.0359553],7up/2down/2tie. Repeated sequential looks and selected small
  development prefix mean this is not confirmatory significance/generalization.
  Mean deltaSA0.00763494 with interval spanning0; no independent validation.
  Threeway comparison verified. Record:
  inference/experiment_records/20261127_threeway_wine_result.json.

- Wine line10 guidance completed in43.78min:35+/45+ accepted,25/30/40
  rejected; all5 native next-prediction checks pass. All49 baseline/guided
  frames plus native0/8/16/24/32/48 reviewed before PC/SA retain pouring and
  responsive liquid motion; no established physical repair/new gross collapse.
  Fill response remains uncertain; stream persists at endpoint. MAE1.345/255.
  Verified pair:line_0010/baseline_vs_guidance_pre_pc.mp4. Terminal energy
  and PC/SA pending. Record:
  inference/experiment_records/20261127_wine_guidance_pre_pc.json.

- Prospective manual review criteria for full-batch lines11(fridge),13(coffee),
  14(eraser),15(corkscrew) saved before their current-batch manifests exist.
  Track contact/identity/interaction response and action preservation; separate
  occlusion/force uncertainty and prompt noncompletion from physical failures.
  No audio inference, no new exclusions or protocol changes. Record:
  inference/experiment_records/20261127_next_four_scene_visual_criteria.json.

- Candidate latent-RMS audit of13 completed pilot trajectories (four full
  scenes plus hammer0.5%) checks130 endpoints/65 next-prediction verifications.
  Post-cast actual RMS ranges:0.5%=>0.491..0.550%,1%=>0.992..1.031%,
  2%=>1.976..2.029%. Updates are not completely erased by dtype rounding.
  This does not exclude directional/per-coordinate quantization effects or
  explain unchanged events; no tensor replay, FP32 generation or PC analysis.
  Preserve planned energy/direction controls; no frozen source change.
  Record:inference/experiment_records/20261127_applied_latent_rms_audit.json.

- Hammer111 strength0.5% completed in43.42min:25+/35+/40-/45- accepted,
  30 rejected; all5 native next-prediction checks pass. All49 baseline/guided
  frames plus native0/14/16/23/24/48 reviewed pre-PC retain repeated strikes,
  but no significant sustained nail insertion/physical repair is established.
  Fixed baseline-template diagnostic reproduces baseline exactly;32 common
  validframes show0..1px head-y difference (-1..0px landmark-relative).
  All49 guided overlays inspected; occlusion/2D proxy/phase limits remain,
  not calibrated physical depth. MAE1.066/255. Pair verified49frames8fps.
  PC/SA and terminal energy pending;1% generation proceeds. Record:
  inference/experiment_records/20261127_hammer_alpha005_pre_pc.json.

- Supplementary1% snapshot now13 unique development prompts (full1..9/32,
  pilot12/26/59; byte-identical pilot32 excluded). Mean deltaPC+0.0104793,
  descriptive95% interval[-0.00428185,0.02753155],6up/4down/3tie;mean
  deltaSA+0.000976563. Final-energy reduction versus PC gain Pearson-0.01351,
  Spearman-0.17680; of8 energy-decreasing pairs,PC4up/2down/2tie. Small,
  selected development sample; no population/causal claim or strength choice.
  Do not compare this13-prompt mean to other strengths on only4 prompts.
  Separate primary reports unchanged. Figure inspected; record:
  inference/experiment_records/20261127_thirteen_prompt_energy_pc_snapshot.json.

- Wine line10 VideoREPA completed in287.48s. All49 plus native0/8/16/24/
  32/48 reviewed before scene PC/SA retain pouring/ripples/bubbles and broad
  vessel geometry. No clear physics violation or repair established; net fill
  response remains uncertain under framing/refraction/dark reflections, and
  stream continues at endpoint. Record:
  inference/experiment_records/20261127_wine_videorepa_review.json.

- Conditional temporal-reference contrast hypothesis recorded before native
  temporal-order measurements: C=(E_W(x)-E_W(Px))/64 with frozen projected
  rank64 feature and fixed interleave P. No scorer/callback/GPU run, no addition
  to five frozen follow-up interventions. P has order4, orbit contrasts sum0;
  identical frames give0 and may still be favored over motion. Temporal
  sensitivity is not physics correctness; doubles projected scoring calls.
  First inspect native order controls and existing development comparisons.
  Record:inference/experiment_records/20261127_temporal_reference_contrast_hypothesis.json.

- Wine line10 baseline completed in286.75s. All49 frames plus native0/8/
  16/24/32/48 reviewed before guidance/PC show continuous pouring and changing
  ripples/swirl/bubbles with broad glass geometry retained. No clear physics
  violation established; net fill-level rise uncertain due dark/reflected/
  refracted surface and perspective. Stream still runs at endpoint; missing
  settled/half-full detail is not alone a physics violation. Bottle source is
  mostly cropped. Preserve pouring/motion when judging guidance. Record:
  inference/experiment_records/20261127_wine_baseline_review.json.

- Hammer111 baseline supplementary2D template diagnostic:33/49 frames meet
  fixed0.9 correlation; nail-head center spans3px and front-plank-edge-relative
  proxy spans2px. Eight overlays inspected; occluded14/24 rejected, visible48
  at0.899 remains excluded without threshold adjustment. Supports persistent
  visible height, not calibrated3D depth/force or physical-law proof. Baseline-
  chosen ROI, partial overlay validation, perspective/occlusion limits; no PC
  or guided outputs read. Record:
  inference/experiment_records/20261127_hammer_nail_position_diagnostic.json.

- Whisk line9 final scores: baseline PC0.22265625/SA0.87890625;
  VideoREPA0.3203125/0.81640625;guidance0.22265625/0.89453125.
  Guidance PC ties exactly (same yes/no logits and FP32-softmax), SA rises
  0.015625 (FP32+0.0125124). Final energy decreases3.11537, but no restored
  yolk rupture/unified mixing. VideoREPA PC/SA tradeoff also does not establish
  visible repair. Full batch now10 scenes:guidance6PCup/2down/2tie, mean
  deltaPC0.0171387, descriptive bootstrap[-0.000292969,0.0364746];mean
  deltaSA0.00595703 with interval spanning0. No independent validation.
  Threeway comparison verified. Record:
  inference/experiment_records/20261127_threeway_whisk_result.json.

- Whisk line9 guidance completed in43.20min:only45- accepted;25/30/35/40
  reject both endpoints because BOTH energies increase, not merely an overly
  strict positive acceptance margin. This does not exclude a useful smaller
  step or another direction. All5 native prediction checks pass. All49 frames
  plus native0/7/18/29/41/48 pre-PC retain whisk/liquid motion, but the rounded
  yolk persists to the end; no restored rupture/unified mixing or physical
  repair. MAE1.470/255 versus baseline; verified pair is
  line_0009/baseline_vs_guidance_pre_pc.mp4. Final energy/PC/SA pending.
  Record:inference/experiment_records/20261127_whisk_guidance_pre_pc.json.

- Hammer pilot line111 baseline completed in302.01s. All49 frames plus
  native0/14/16/23/24/48 reviewed before any completed guidance/scene PC;
  first0.5% generation already begun. Repeated apparent strikes and increasing
  debris are visible, but exposed nail/head height remains broadly similar
  after withdrawal; significant net insertion is not established. Candidate
  interaction-response failure, not certified physical-law violation: force,
  hardness/contact depth/occlusion unresolved. Preserve strikes and check
  sustained insertion rather than hiding/removing nail or suppressing action.
  No audio assessment. Record:
  inference/experiment_records/20261127_hammer_baseline_review.json.

- Swing line59 final pilot scoring: baseline PC0.2451171875/SA0.5;
  0.5%0.26953125/0.53125;1%0.22265625/0.5;2%0.22265625/0.46875.
  FP32-softmax confirms directions/ties. All final energies decrease by
  76.708/120.651/66.654 respectively:1% is lowest-energy despite PC decline.
  0.5% gains both scores with oscillation preserved, but no established visible
  physical repair. Four-condition comparison verified49frames/8fps/full decode.
  Four completed pilot prompts:0.5%mean deltaPC+0.009765625 but deltaSA
  -0.0087890625;1%mean deltaPC-0.00646973;2%-0.01019287. All descriptive
  deltaPC bootstrap intervals include0. No global strength selected; pilot
  proceeds to hammer111. Record:
  inference/experiment_records/20261127_swing_strength_pilot_result.json.

- Swing line59 strength2% completed in43.68min:35+/45+ accepted,25/30/40
  rejected; all5 native prediction checks pass. All49 baseline/guided frames
  plus native0/4/20/22/35/43 reviewed pre-PC retain oscillation/reversals and
  broad suspension continuity; no established repair/new detachment/collapse.
  MAE1.375/255 versus baseline, energy scoring78.30% of runtime,9.13x baseline.
  Verified pair:line_0059/baseline_vs_alpha020_pre_pc.mp4. Allfour conditions
  now have a consolidated strength_visual_review.json saved before scene PC/SA;
  labels/earlier scores known, not independent blinded review. Terminal energy
  and PC/SA still pending; no strength selected. Record:
  inference/experiment_records/20261127_swing_alpha020_pre_pc.json.

- Temporal-order audit execution guard amendment (before any GPU audit):
  reject repeated/partial runs without overwriting prior attempts; new prepared
  directory required for retry. One preservation test passed. Original protocol
  and source snapshot retained, amended protocol hashes the new runner. Record:
  inference/experiment_records/20261127_temporal_order_execution_guard.json.

- Supplementary temporal-order audit prepared (2026-11-27): separate runner
  audit_temporal_order.py freezes9 normalized inputs from existing baseline
  honey2/diving32/wheel26, each original/reverse/fixed interleave. Same16
  frames preserved exactly; reverse also preserves aggregate adjacent absolute
  difference. Three CPU transformation/chain-rule tests pass; actual admission
  rejects the live pilot before CUDA initialization. Native full/regularized/
  projected energy measurement is pending, after32/8 pilot and queued native
  preflight; no queued sources/current batch changes and no PC read. Reversal
  is not universal physical-error ground truth, and temporal-discontinuity
  detection is not physical-causality validation. Does not replace or promote
  the planned matched interventions. Record:
  inference/experiment_records/20261127_temporal_order_control_preparation.json.

- Whisk line9 VideoREPA completed in287.22s. All49 frames plus native0/8/
  16/24/36/48 reviewed pre-PC show whisking in a glass bowl and a persistent
  rounded central yolk-like body through later frames; endpoint blur prevents
  exact shape assessment. Foamy rim already present initially; no established
  rupture/complete blending or physical repair. Different composition confounds
  MAE48.49/255 and lower frame change7.09 versus17.55. Record:
  inference/experiment_records/20261127_whisk_videorepa_review.json.

- Whisk line9 baseline completed in286.26s. All49 frames plus native0/7/18/
  29/41/48 reviewed before guidance/PC show repeated whisk/liquid motion but a
  rounded orange yolk-like body persists to the end. Requested rupture/unified
  mixing is not established. Apparent interaction without that response is a
  candidate concern, not a confirmed physical-law violation: depth, blur and
  force are unknown. Preserve whisking while assessing actual breakup/blending;
  disappearance, occlusion or freezing alone is not repair. Record:
  inference/experiment_records/20261127_whisk_baseline_review.json.
- Nine completed full-batch cost diagnostic: mean generation44.09min;
  subtracting logged spectral scoring leaves9.40min. If energy alone were16x
  faster with all other costs fixed, conditional mean is11.57min. This is NOT
  measured projected64 speed or a universal runtime lower bound; excludes
  loading/final energy/PC beyond generation_seconds. Record:
  inference/experiment_records/20261127_nine_scene_cost_scenarios.json.
- Swing firststep25 allthree strength comparison:0.5% accepts negative;
  1% and2% reject both. Same initial state/spectrum and native parity confirmed;
  no strength choice or final PC inference. Record:
  inference/experiment_records/20261127_swing_first_step_three_strengths.json.

- Paintbrush final scoring: baseline PC0.5/SA0.59375; VideoREPA0.294921875/
  0.22265625; guidance0.53125/0.62109375. Guidance gains PC0.03125 and
  SA0.02734375; FP32-softmax confirms both directions. Final exact energy
  decreases32.1140, from-1653.3607 to-1685.4747. Broad painting action retained,
  but no established visible physics repair; one development result, not
  independent validation. Verified threeway comparison at line_0008/comparison.mp4.
  Full batch now9 scored scenes. Record:
  inference/experiment_records/20261127_threeway_paintbrush_result.json.

- Paintbrush line8 guidance completed in43.76min:30+ and45- accepted,
  all5 native next-prediction checks pass. All49 frames and native5/13/23/
  25/36/48 reviewed before PC retain brush contact/sweeps/lifts, bending
  bristles and elongated paint marks; no established physical repair. Initial
  paint remains, so a blank starting canvas is not restored (prompt detail,
  not alone a physics violation). MAE1.231/255, energy scoring79.08% of
  runtime,9.13x baseline. Verified pair:line_0008/baseline_vs_guidance_pre_pc.mp4.
  Record:inference/experiment_records/20261127_paintbrush_guidance_pre_pc.json.
- Swing allthree strengths now have exactly matching initial nominal step25
  noisy/clean/input hashes and all1023 singular values, E=-1626.4164007154045.
  This establishes shared initial scoring state, not final PC/SA improvement.
  Record:inference/experiment_records/20261127_swing_initial_three_strength_parity.json.

- Swing line59 strength1% completed in43.11min:30-/35+/40+/45+ accepted,
  step25 rejected, all5 native prediction checks pass. All49 frames plus native
  0/4/20/22/35/43 compared with baseline/0.5% before PC retain oscillation,
  reversals and broad suspension continuity; no established physical repair.
  MAE1.260/255 versus baseline,1.382 versus0.5%; energy scoring78.91% of
  runtime,9.01x baseline cost. Verified pair is
  `line_0059/baseline_vs_alpha010_pre_pc.mp4` in pilot.2% generation started;
  PC/SA still pending. Record:`inference/experiment_records/20261127_swing_alpha010_pre_pc.json`.

- Swing0.5%/1% initial step25 nominal states exactly match (noisy/clean/input
  hashes and all1023 singular values), E=-1626.4164007154045.0.5% selects
  negative proposal E=-1651.349656732106;1% rejects both proposals
  E+=-1575.696616894516/E-=-1577.4958975258273. Shared threshold1.6264164;
  both next-native predictions match exactly. Larger strength does not imply
  more accepted updates; this step does not establish final PC/SA or select a
  global strength. Records:`20261127_swing_initial_strength_parity.json` and
  `20261127_swing_first_step_strength_comparison.json` in experiment_records.

- Paintbrush VideoREPA completed in287.50s. All49 frames plus native5/8/12/
  18/25/48 reviewed pre-PC: oval blue/purple patch rather than baseline's long
  lines; apparent approach/contact/lift and later sweeping retained. Patch
  enlarges/changes while brush appears above it around8..18, a possible
  contact-timing issue, not confirmed physics error: passive paint spreading,
  blur and perspective remain alternatives. No established correction;
  composition confounds pixel/frame metrics. Record:
  `inference/experiment_records/20261127_paintbrush_videorepa_review.json`.

- Paintbrush line8 baseline completed in287.68s. All49 frames plus native
  5/13/23/25/36/48 reviewed before guidance/PC: repeated brush contact/sweeps/
  lifting, bending bristles and changing paint marks; no clear physical-law
  violation. Initial paint already present is a prompt-detail mismatch, not
  spontaneous creation. Preserve painting action; blur/shallow focus limit
  fine contact/transfer judgment. Criteria were recorded while baseline ran.
  Record:`inference/experiment_records/20261127_paintbrush_baseline_review.json`.
- Swing line59 strength0.5% completed in43.74min: all5 updates accepted,
  signs[-,+,-,+,+], all5 next-prediction checks pass. All49 baseline/guided
  frames plus native0/4/20/22/35/43 reviewed pre-PC retain oscillation/reversals
  and broad suspension continuity; no established physical repair. Overlapping
  seat forms are present initially, with depth/occlusion uncertainty; wind
  prevents assuming undamped motion is an error. MAE1.193/255, energy scoring
  78.99% of runtime,9.14x baseline cost. Verified paired video is
  `line_0059/baseline_vs_alpha005_pre_pc.mp4` in pilot. PC/SA pending until
  all strengths finish. Record:`inference/experiment_records/20261127_swing_alpha005_pre_pc.json`.

- Subsequent sponge scoring: baseline PC0.294921875/SA0.119140625;
  VideoREPA0.2021484375/0.2451171875; guidance0.294921875/0.0849609375.
  PC exactly ties even with FP32 softmax; SA falls0.0341796875 (FP32-0.034104).
  Final exact energy rises-639.942 ->-559.295 despite four local descent
  updates. No established physical/action correction; preserve this failed
  improvement. Three-way comparison verified49frames/8fps/full decode.
  Full batch now8 scored scenes; separate9-prompt1% snapshot remains historical.
  Record:`inference/experiment_records/20261127_threeway_sponge_result.json`.
- Sponge guidance completed (2026-11-27KST):43.61min, four accepted updates
  at25-/30+/40-/45+, all5 native prediction checks pass. All49-frame pre-PC
  review plus native0/12/24/36/42/48 retains hand/sponge motion, flowing water
  and foam; no established physical repair, strong squeeze/lather restoration
  or foam-free endpoint. MAE2.743/255; energy scoring78.54% of runtime,
  9.05x baseline cost. Final energy/PC/SA pending. Verified paired video is
  `line_0007/baseline_vs_guidance_pre_pc.mp4` in the full batch. Record:
  `inference/experiment_records/20261127_sponge_guidance_pre_pc.json`.
- Supplementary1% snapshot combines seven full-batch scenes and pilot12/26,
  excluding the byte-identical duplicate diving pair:9 unique development
  prompts, PC5up/3down/1tie, mean deltaPC0.0141602 and deltaSA0.000434028.
  Both descriptive bootstrap intervals include0. Generation configs match
  except prompt-file/protocol metadata; physics configs identical. This mixed
  completed-prefix/selected-pilot snapshot is NOT a strength comparison or
  independent validation. Keep primary matched reports separate; no strength
  selected. Record:`inference/experiment_records/20261127_nine_prompt_one_percent_snapshot.json`.

- GPU0 full-batch operational recovery (2026-11-26): the first PC evaluation
  failed its 19 GiB admission guard after CUDA initialization left 18.8402 GiB
  free (no OOM; previous same-evaluator peak allocated was 13.6773 GiB).
  Resume via `inference/scripts/resume_threeway_memory_guard.py --output
  runs/5b-threeway-videophy-20261126`. It preserves all frozen sources/configs
  and routes only GPU0 PC evaluation to `evaluate_videocon_pc_gpu0_18g.py`,
  whose sole differences are an 18 GiB admission guard and matching error text.
  The batch records `pc_memory_guard_amendment.json`; retain the failed status
  and archived evaluation. Recovery completed all six line32 scores with
  peak allocated13.6773 GiB; the batch resumed line1. No scoring arithmetic,
  generation or energy changes. First BF16 diving result: baseline PC0.0756836
  /SA0.96875, VideoREPA PC0.0673828/SA0.835938, guidance PC0.0849609/SA0.96875.
  Guidance final energy151.324 ->146.511, three accepted updates, 45.6min
  versus baseline4.8min. This is n=1 development evidence with no established
  visual physical correction; do not promote strength or claim generalization.
  Record: `inference/experiment_records/20261126_threeway_diving_first_result.json`.
  Second completed scene (line1 blender): guidance PC0.245117 ->0.3203125,
  SA0.59375 ->0.652344, final energy-1429.915 ->-1545.357; steps25/30/45
  accepted. Generation44.2min versus baseline4.8min; 78.7% spectral scoring.
  Both first development prompts improved PC, but n=2 and no clear visual
  physical correction do not establish generalization. Record:
  `inference/experiment_records/20261126_threeway_mixer_result.json`.
  Third completed scene (line2 honey,2026-11-27KST) is a PC failure:
  baseline PC0.652344/SA0.679688 ->guidance PC0.621094/SA0.707031.
  Final energy-1266.882 ->-1346.775, all5 updates accepted, all5 prediction
  checks passed,43.4min generation versus4.78min baseline. FP32-softmax
  probabilities confirm PC decline/SA increase. Pouring remains coherent;
  no original obvious physics error or guided physical correction established.
  Preserve this natural-baseline/action-preservation failure and do not use PC
  as an online gate. Current three-prompt full-batch PC outcomes:2up/1down,
  mean delta+0.017741, not independent validation. Record:
  `inference/experiment_records/20261127_threeway_honey_result.json`.
  Line3 baseline (platform somersault) pre-guidance review identified a
  possible event-order failure: a large splash-like burst begins around the
  airborne body at frame9(1.125s), before apparent entry near frame12(1.5s).
  Preserve the launch/rotation/descent when judging a correction; suppressing
  the action is not a physical repair. Camera motion/occlusion and anatomical
  artifacts limit certainty; this is a visual failure candidate, not ground
  truth. No event-local guidance or new seed is introduced. Record:
  `inference/experiment_records/20261127_platform_diving_failure_candidate.json`.
  Line3 guided generation completed in43.39min (2026-11-27KST): all five
  updates accepted, signs[+,+,-,+,+], all five next-prediction checks passed.
  Pre-PC all49-frame and native frames8..13 review shows the airborne splash
  around frame9 still precedes apparent entry near12; launch/rotation/descent
  remain. Local anatomy/water changes do not establish a physical repair.
  Pixel MAE4.481/255, energy scoring78.76% of generation time. PC/SA pending.
  A verified49-frame paired video is `line_0003/baseline_vs_guidance_pre_pc.mp4`.
  Record: `inference/experiment_records/20261127_platform_guidance_pre_pc.json`.
  Subsequent line3 scoring completed: baseline PC0.0179443/SA0.816406;
  VideoREPA0.026001/0.867188; guidance0.0140381/0.796875. Guidance decreases
  PC0.00390625 and SA0.01953125; FP32 softmax confirms both directions.
  Final energy rises-291.263 ->-268.874 despite all5 local descent updates.
  This is a failed physical-error-candidate intervention with preserved gross
  action; no covered prediction-parity/video-integrity failure was detected.
  Four unique full-batch prompts now have2 PC increases/2 declines (mean
  delta+0.012329, descriptive bootstrap includes0), not reproducible validation.
  Complete three-way comparison is `line_0003/comparison.mp4`; record:
  `inference/experiment_records/20261127_threeway_platform_result.json`.
  Line4 sailboat baseline completed in298.76s. All49-frame pre-guidance review
  found changing waves and hull-adjacent spray with stable sail/boat geometry;
  no clear physical violation identified. Treat as provisional preservation
  evidence, not expert validation; onboard view limits forward-velocity/contact
  judgment. Keep every fixed-batch condition. Record:
  `inference/experiment_records/20261127_sailboat_baseline_review.json`.
  Line4 VideoREPA completed in289.41s: exterior sailboat viewpoint versus
  baseline's onboard viewpoint, evolving waves/wake, generated upper-right
  BOAT SHOW-like overlay not requested in prompt. No clear physical correction
  established in49-frame pre-PC review; cross-model motion/pixel statistics
  are confounded by composition. Do not infer memorization from the overlay.
  Record: `inference/experiment_records/20261127_sailboat_videorepa_review.json`.
  Line4 guidance completed in43.99min:30/35/40/45 accepted, signs[+,-,-,+],
  all5 next-prediction checks pass. All49-frame pre-PC review finds waves,
  hull-adjacent spray and broad boat/sail geometry retained; no clear physical
  correction or gross collapse. Pixel MAE2.278/255; frame change12.041 versus
  baseline12.036. PC/SA pending. Record:
  `inference/experiment_records/20261127_sailboat_guidance_pre_pc.json`.
  Subsequent sailboat scoring: baseline PC0.730469/SA0.996094; VideoREPA
  0.652344/0.96875; guidance0.753906/0.996094. Actual paired PC gain0.0234375,
  official SA unchanged (FP32 softmax:PC+0.0238565,SA+0.0006105). Broad wave/
  boat/spray action preserved, but baseline already natural and no visible
  physical repair established. Final energy rises-718.311 ->-691.158; cost
  43.99min versus4.98min baseline. Five full-batch scenes now3 PC up/2 down,
  mean delta+0.014551 with descriptive bootstrap including0; no promotion.
  Record: `inference/experiment_records/20261127_threeway_sailboat_result.json`.
  Line5 soup baseline and VideoREPA completed in287.66s/288.95s. All49-frame
  reviews before this scene PC/SA show repeated spoon motion, changing soup,
  bubbles and steam, with broadly coherent pot geometry. No clear physical
  violation or repair established; treat as preservation evidence. An unseen
  hand is not an error because the spoon handle extends outside the frame.
  Guidance is in progress. Records: `20261127_soup_baseline_review.json` and
  `20261127_soup_videorepa_review.json` in `inference/experiment_records/`.
  Soup guidance subsequently completed in44.95min:25/30/35/40 accepted,
  signs[+,-,+,+],45 rejected; all5 native next-prediction checks pass. All49
  frames reviewed before PC/SA retain stirring, changing liquid, bubbles and
  steam, with no clear physical repair or gross collapse. MAE2.836/255;
  frame change12.518 versus12.599. Energy scoring77.52% of generation time;
  total9.37x baseline. PC/SA pending. Verified pair is
  `line_0005/baseline_vs_guidance_pre_pc.mp4`; record:
  `inference/experiment_records/20261127_soup_guidance_pre_pc.json`.
  Subsequent soup PC/SA: baseline0.621094/0.953125; VideoREPA0.707031/0.96875;
  guidance0.679688/0.960938. Guidance gains PC0.05859375/SA0.0078125;
  FP32-softmax deltas+0.0567194/+0.0100989 confirm directions. Broad stirring,
  bubbles and steam retained, but no clear physical-error correction established.
  Final energy rises-802.294 ->-764.193. Six full-batch scenes now4 PC up/2 down,
  mean delta+0.0218913, descriptive bootstrap[-0.0062663,0.0504598]; no
  independent validation or strength promotion. Three-way comparison verified.
  Record: `inference/experiment_records/20261127_threeway_soup_result.json`.
  Line6 pancake baseline completed in286.90s. All49-frame pre-guidance review
  plus native frames0/6/12/18/30/39 shows two pancake-like layers from frame0;
  the upper browned pancake rises on the turner and leaves the upper-right
  view, while the lower layer stays. No visible completed flip/return landing
  established. Classify as incomplete/ambiguous requested action, not proven
  physical violation or spontaneous duplication. Offscreen motion is unknown.
  Do not count removing the lift as restoring the requested flip; keep all
  fixed-batch conditions. Record:
  `inference/experiment_records/20261127_pancake_baseline_review.json`.
  Pancake VideoREPA completed in287.90s. All49 frames plus native12/16/20/
  32/40/48 before PC show upper-object lift/rotation/descent, but a large pale/
  metal-like circular surface makes pancake/utensil identity ambiguous. The
  final upper form remains angled; a clean released flip and settled landing
  cannot be verified. Do not assert material transformation: the utensil may
  occlude the pancake. No established physical repair. Record:
  `inference/experiment_records/20261127_pancake_videorepa_review.json`.
  Pancake guidance completed in43.91min:25/30/35 accepted with signs[-,-,+],
  40/45 rejected; all5 next-prediction checks pass. All49 frames plus native
  0/6/12/18/30/39 reviewed before PC retain lifting/upper-right exit, with no
  visible completed flip/return landing. No established action restoration or
  physical repair; offscreen motion remains unknown. MAE2.095/255; energy
  scoring78.82% of runtime. Verified pair:line_0006/baseline_vs_guidance_pre_pc.mp4.
  PC/SA pending. Record:
  `inference/experiment_records/20261127_pancake_guidance_pre_pc.json`.
  Subsequent pancake scores: baseline PC0.0673828/SA0.753906, VideoREPA
  0.0603027/0.5625, guidance0.0761719/0.730469. PC rises0.00878906 but SA
  falls0.0234375; FP32-softmax confirms both directions. Final exact energy
  decreases0.625229, with no visible flip/landing restoration. Treat as a
  PC/SA tradeoff, not a successful physical/action-preserving intervention.
  Seven full-batch scenes now5 PC up/2 down, only4 gains with SA nondecreasing;
  mean deltaPC0.0200195, descriptive bootstrap[-0.00411551,0.04575893].
  Three-way comparison verified. Record:
  `inference/experiment_records/20261127_threeway_pancake_result.json`.
  Line7 sponge-rinsing baseline completed in289.03s. All49-frame pre-guidance
  review shows hand-held pink/blue sponge repositioning under running water,
  evolving foam/ripples and broadly coherent geometry. No clear physical-law
  violation established. A distinct squeeze/lather event, foam-free endpoint
  and drain swirl remain uncertain; do not confuse incomplete prompt events
  with physical errors or count suppressed motion/foam as repair. Record:
  `inference/experiment_records/20261127_sponge_baseline_review.json`.
  Sponge VideoREPA completed in287.60s. All49 frames before PC show a more
  explicit hand squeeze/foam sequence with yellow/green sponge, continuous
  faucet stream and visible drain. Hand/sponge then recede; the small partly
  occluded endpoint does not verify fully foam-free rinsing. This is clearer
  requested action, not established physical-law correction. Composition differs
  from baseline, so cross-model MAE is not a physics metric. Record:
  `inference/experiment_records/20261127_sponge_videorepa_review.json`.

- Additional authorization (2026-11-26): the user explicitly made physical
  GPU3 available for concurrent work. Keep the frozen full VideoPhy three-way
  batch on GPU0, and run the separate 8-prompt JEPA strength pilot on GPU3
  with CUDA_VISIBLE_DEVICES=3 (logical cuda:0) and .gpu3-research.lock.
  Generator, encoder and VideoCon for this pilot all use physical GPU3.
  First pilot scene completed (diving line32,2026-11-27KST): baseline
  PC0.0756836/SA0.96875; strength0.5% PC0.106445/SA0.96875;
  1% PC0.084961/SA0.96875; 2% PC0.106445/SA0.9765625.
  All15 next-prediction checks passed. Final energies are151.324/126.639/
  146.511/153.792 respectively:2% raises final energy despite local descent
  and higher PC. No monotonic energy-PC or strength-PC relationship here.
  Generation44–45.5min versus baseline4.83min; no clear visual physical
  correction established. This is one development prompt, not three
  independent improvements; no strength selected. GPU3 continues line12.
  Record: `inference/experiment_records/20261127_diving_strength_pilot_first_result.json`.
  Consolidated four-condition visual review is now
  `line_0032/strength_visual_review.json`: core entry/splash preserved, initial
  stance/launch still missing, no established physical correction. This record
  was written after PC/SA were known; do not describe it as blinded.
  Line12 bottle0.5% generated in43.36min: only25/45 accepted; all5 native
  next-prediction checks pass. Pixel MAE1.207/255 versus baseline, but all49
  reviewed frames still lack the requested off-table fall/floor impact.
  PC/SA pending; retain as action-missing, not a claimed PC outcome.
  Record: `inference/experiment_records/20261127_bottle_alpha005_pre_pc.json`.
  Line12 bottle1% also completed in43.78min: steps25/35/40/45 accepted
  with signs[+,+,+,-], all5 next-prediction checks pass, pixel MAE1.649/255.
  All49 reviewed frames still lack an off-table fall/floor impact; no clear
  action restoration. PC/SA pending until the2% clip and final evaluation.
  Record: `inference/experiment_records/20261127_bottle_alpha010_pre_pc.json`.
  Line12 bottle2% completed in44.61min: steps25/30/35/40 accepted, all negative;
  step45 rejected, all5 next-prediction checks pass. Still no off-table fall.
  Native frames35/38/40 confirm added brown fleck-like objects in later frames
  absent in baseline (unrequested visual artifact; no source/physics claim).
  MAE2.485/255, frame change1.203 versus baseline1.107. Four-condition review
  `line_0012/strength_visual_review.json` was saved before this scene PC/SA;
  method labels/earlier-scene scores are known, not an independent blind study.
  Record: `inference/experiment_records/20261127_bottle_alpha020_pre_pc.json`.
  Subsequent bottle PC/SA evaluation completed: baseline0.060059/0.753906;
  0.5%0.033203/0.679688;1%0.047363/0.707031;2%0.010986/0.4375. All strengths
  decrease both scores; FP32 softmax confirms. Final exact energies are
  -2137.194/-2186.861/-2119.222/-2229.580:2% is lowest-energy but worst PC/SA,
  with added flecks and no restored fall. All15 next-prediction checks pass.
  Keep this failure and the fixed remaining pilot. After two scenes each
  strength has1 PC increase/1 decline; no global strength chosen.
  Record: `inference/experiment_records/20261127_bottle_strength_pilot_result.json`.
  Pilot line26 wheel baseline completed in299.39s. All49-frame review before
  guided outputs/PC shows rolling-like ground motion and broadly coherent
  contact. Symmetric rim/cropped hub prevent reliable angular-speed/no-slip
  judgment; no clear physical failure established.0.5% generation continues.
  Record: `inference/experiment_records/20261127_wheel_baseline_review.json`.
  Wheel0.5% completed in44.41min:25/35/40 accepted with signs[+,-,-],
  30/45 rejected; all5 native next-prediction checks pass. All49-frame pre-PC
  review shows similar tire/rim/ground motion, no clear gross collapse or
  physical repair. Symmetric rim/cropped hub still limit no-slip assessment.
  Pixel MAE1.518/255; frame change10.951 versus baseline11.001. Scoring79.09%
  of generation time,8.90x baseline cost. PC/SA pending;1% generation started.
  Verified paired video: `line_0026/baseline_vs_alpha005_pre_pc.mp4` in pilot.
  Record: `inference/experiment_records/20261127_wheel_alpha005_pre_pc.json`.
  Wheel1% completed in44.00min:30/35/40/45 accepted with signs[+,-,+,+],
  25 rejected; all5 native checks pass. All49-frame pre-PC review preserves
  tire/rim/ground motion without a clear physical repair; no-slip remains
  unresolved. MAE1.582/255 versus baseline and1.641 versus0.5%; scoring78.42%
  of generation time.2% generation started, PC/SA still pending. Initial
  nominal step25 noisy/clean/input hashes and all1023 singular values exactly
  match0.5%, despite subsequent differing trajectories. Records:
  `20261127_wheel_alpha010_pre_pc.json` and
  `20261127_wheel_initial_strength_parity.json` in `inference/experiment_records/`.
  The2% initial nominal evaluation also matches both earlier strengths exactly:
  noisy/clean/input hashes,1023 singular values and E=-1530.5046515455292.
  This verifies the shared pre-intervention state, not equal later trajectories.
  Record: `inference/experiment_records/20261127_wheel_three_strength_initial_parity.json`.
  Wheel2% completed in43.61min: only45+ accepted,25/30/35/40 rejected;
  all5 native prediction checks pass. MAE1.419/255 versus baseline, smaller
  than0.5%/1% despite larger nominal strength; accepted-update counts differ.
  Energy scoring78.72% of runtime. All49 frames across four conditions reviewed
  before this scene PC/SA: broad tire/rim/ground motion retained, no clear gross
  collapse or physical repair; rotation/no-slip remain unresolved. Consolidated
  `line_0026/strength_visual_review.json` saved before scores. Verified pair:
  `line_0026/baseline_vs_alpha020_pre_pc.mp4`. PC/SA pending. Record:
  `inference/experiment_records/20261127_wheel_alpha020_pre_pc.json`.
  Subsequent wheel scores: baseline PC0.0957031/SA0.933594;0.5% gives
  0.106445/0.941406;1% exactly ties baseline;2% ties PC with SA0.925781.
  FP32-softmax confirms gains/ties/decline. All final energies decrease:
  deltas-43.0875/-46.1990/-32.4918; the lowest-energy1% has no PC gain.
  Treat0.5% as a small development PC/SA gain with broad action preserved,
  not established no-slip correction or independent validation. Three-scene
  pilot mean deltaPC:0.5%+0.00488281,1%-0.00113932,2%-0.00610352;
  mean deltaSA is negative for all strengths. No global strength selected.
  Four-way comparison verified; record:
  `inference/experiment_records/20261127_wheel_strength_pilot_result.json`.
  Stored-logit audit across all3 completed pilot scenes: wheel0.5% PC margin
  moves-2.25 ->-2.125 via one0.125 yes-logit grid step; SA moves2.625 ->2.75
  via one0.125 no-logit step.1%/2% PC ties have identical yes-minus-no margins,
  not merely rounded probabilities. Official gains remain unchanged. FP32
  softmax cannot restore model-logit precision. Last-scalar-rounding midpoint
  ranges are illustrative only, NOT confidence intervals, measured FP32-model
  error, or proof the gains are artifacts. Prefer repeated prompt-level evidence.
  Record: `inference/experiment_records/20261127_pilot_logit_granularity_audit.json`.
  Pilot line59 swing baseline completed in287.21s. All49 frames plus native
  0/4/20/22/35/43 reviewed before completed guided outputs/PC (0.5% generation
  had begun). Repeated reversals and broad suspension/seat continuity observed;
  no clear detachment or physics violation. Two overlapping seat-like forms
  exist from opening frames, not evidence of spontaneous duplication. Preserve
  oscillation/connections; silhouette/occlusion and unseen upper supports limit
  geometry/tension judgment. Wind means undamped motion is not itself a failure.
  Record: `inference/experiment_records/20261127_swing_baseline_review.json`.
  Use strengths0.005/0.01/0.02, steps25/30/35/40/45, threshold0.001, seed42,
  matched BF16/DynamicCFG6/DPM50; generate matched baselines on GPU3 too.
  Preserve the GPU0 batch's frozen sources/configurations: add separate
  GPU3 entrypoints, and do not silently apply tuning results to GPU0.
  This explicit permission supersedes GPU0-only instructions for this pilot.

- Run this project's GPU experiments on physical GPU 0, as requested by the
  user on 2026-11-18. This supersedes older GPU 1 and split-GPU examples in
  project documentation and experiment scripts.
- Keep both the generator and guidance encoder on physical GPU 0 when using
  CUDA. With `CUDA_VISIBLE_DEVICES=0`, both use logical `cuda:0`.
- Inspect launch commands for hard-coded device assignments before starting
  an experiment. Do not move work to another physical GPU without the user's
  instruction.

# Research specification

- Optional pooled unit-direction diagnostic (2026-11-27): separate
  `pooled_direction_metric.py` defines phi=P((pool-beta)/gamma)/norm(...),
  P removing the constant channel direction, and1022-dimensional tangent
  log-volume. This is a nonlinear surrogate, not a missing term in JEPA-SCORE
  Eq5, Gaussianity guarantee or a current runner. Four synthetic CPU tests
  pass, including direct autograd and radial-cancellation rejection. Ten
  retained feature/Gram examples satisfy an independent cofactor identity to
  2.37e-11; no native same-forward/Jacobian timing or PC/SA test. Four freeze/
  blur comparisons prefer originals3/4, with the scene1 frozen-video failure
  retained. Do not add to scheduled five-method follow-up or claim physics
  improvement; this diagnostic does not settle actual guidance behavior.
  Original and guarded numerical audits/source snapshots are preserved under
  `pooled_unit_direction_v1*` in the energy audit directory. Record:
  `inference/experiment_records/20261127_pooled_unit_direction_audit.json`.

- Follow-up PC isolation CPU test (2026-11-27): the real development run loop
  on two synthetic scenes launches all five methods before per-scene evaluation.
  Replacing synthetic PC/SA0/1 with1/0 leaves all subsequent commands identical;
  summaries consume the different scores. Model/scorer/media/admission calls
  were mocked, temporary files removed. This checks orchestration only, not
  native callbacks or physics improvement; explicit global pilot selection
  before freeze remains allowed. No frozen sources changed. Record:
  `inference/experiment_records/20261127_followup_pc_isolation_test.json`.

- Clean-estimate versus final-MP4 preprocessing audit (2026-11-27): both use
  the identical inherited preprocessing function and16 sampled frames/full-frame
  antialiased256 resize/ImageNet normalization. The function casts FP32 after
  resize; guidance VAE is configured BF16, while exported MP4 is reconstructed
  as FP32 RGB. Decoder output dtype was inferred from source/config, not newly
  observed by a GPU hook. A CPU range-mapping-only check on identical BF16-rounded
  retained pancake RGB found RMS0.000527 versus casting before mapping; this
  excludes GPU resize, compression and trajectory changes and establishes no
  energy/ranking/PC effect. Do not attribute final-versus-clean energy changes
  solely to denoising or treat this as a proven failure cause. Keep frozen
  batches unchanged; any precision intervention needs separate native validation.
  Record: `inference/experiment_records/20261127_clean_vs_mp4_preprocessing_audit.json`.

- Continuing research authorization (2026-11-26): after the currently running
  batches finish, the user explicitly requests continued result analysis,
  Physical Energy revision, implementation and follow-up experiments, with
  reports when promising results appear. An active thread goal records this
  request. Continue on authorized GPU0/GPU3 without repeated routine approval.
  Preserve frozen existing batches; new energy definitions/configurations need
  separate versioned outputs and prospective protocols. Analyze accepted versus
  rejected proposals, energy decreases versus final delta-PC, SA/action/visual
  preservation and measured cost. Do not use VideoCon PC to choose candidates
  during generation, or claim density decrease alone proves better physics.
  Select settings on explicitly marked development prompts and independently
  recheck improvements on separate prompts; report failures and uncertainty.
  No automatic promotion of a single positive clip or numerical score increase.
  Keep frozen encoder, pooled aggregation and training-free latent corrections;
  distinguish exact JEPA-SCORE from any regularized/truncated spectral surrogate.
  Additional optional hypothesis (2026-11-27), not an added current condition:
  `inference/temporal_contrast_metric.py` computes a Gram from time-centered
  Jacobian rows, P=I-11.T/T in input time coordinates, scalingT/(T-1). Pooled
  encoder/output projection stay fixed. Four synthetic CPU projection/chain-rule
  tests pass; no native scorer/runner, timing, ranking or PC result exists.
  This removes time-constant pixel perturbation directions, NOT static objects
  or background. It may discard useful cues or reward flicker; no physics claim.
  Optional later native/development investigation needs a separate frozen
  protocol; existing five-method follow-up and queued preflight stay unchanged.
  Proposal: `runs/5b-energy-revision-audit-20261126/temporal_contrast_input_v1/proposal.json`.
  Record: `inference/experiment_records/20261127_temporal_contrast_input_prototype.json`.
  Follow-up preparation: `runs/5b-energy-revision-audit-20261126` records the
  regularized log-volume candidate (lambda8.20617960568988), an exact-energy
  fixed-mean-gain control, and retrospective-only diagnostics. Separate runner
  `run_regularized_jepa_video.py` is CPU-tested but has no actual GPU video
  validation yet. Do not promote it based on stored-candidate re-ranking.
  New line32 BF16 diagnostic `first_completed_spectrum_check.json` in that
  audit directory is adverse evidence: the exact-guided PC-improved clip has
  regularized final energy3.914 higher than baseline, while exact energy is
  4.812 lower. Both objectives favor VideoREPA despite lower PC/SA in that
  scene. Keep lambda fixed; no PC-driven lambda sweep or claim that the
  regularized candidate is already a better physical score (n=1, post-hoc).
  Reserve detailed lines69/73/103/126/150/173/224/341 for subsequent validation;
  do not use those scores to tune the candidate. Protocol v2 is
  `followup_proposal_v2.json` in the audit directory. A retained-metadata audit
  found original reserved lines65/100 already used in energy development;
  replacements69/103 were selected by prompt text without PC/SA. The audit
  covered183 manifests plus4 CogVideo experiment files; no exact normalized
  detailed/short prompt matches for the new eight, with no global-unseen claim.
  `analyze_jepa_comparisons.py` conservatively withholds both the new eight and
  retired65/100 from its tuning report while retaining every raw batch output.
  Preserve validation separation for manual review too: before the candidate
  and validation settings are frozen, do not inspect reserved-scene videos,
  contact sheets or scores for development. The fixed full batch still generates
  and stores them. If the user explicitly requests early inspection, honor the
  request and record that exposure before making any later independence claim.
  A regression test verifies withheld summaries are never read. Plain SLQ on the regularized
  stored Gram still has paired-gain errors larger than the proposed1.023
  acceptance margin; no cheap encoder estimator or speedup has been established.

  Fixed-projection follow-up preparation (2026-11-26): separate
  `projected_jepa_guidance.py` and `run_projected_jepa_video.py` implement
  E_W=-sum(log sigma(D_x[W.T pooled_encoder(x)])), with the saved FP32
  rank64/seed20261126 basis fixed before the historical control audit.
  This changes the feature map; it is NOT an estimate of full JEPA-SCORE.
  All four historical freeze/blur pairs favor originals, and seven CPU
  numerical/callback tests pass. Native GPU parity, timing and actual PC/SA
  intervention remain pending. `audit_projected_native.py` acquires the
  authorized GPU lock nonblockingly and compares against a fresh full Gram
  on the identical normalized input. Do not interrupt frozen current batches.
  The projected acceptance margin is0.001 per dimension (total0.064), not
  the full-spectrum1.023 margin. Keep the original regularized/fixed-gain
  hypotheses and validation v2 exclusions. Protocol and source snapshots:
  `runs/5b-energy-revision-audit-20261126/projected_logvolume/followup_protocol.json`.
  Fewer reverse-AD rows are not a measured end-to-end speedup or PC gain.
  Native follow-up is queued in detached tmux session
  `projected-after-pilot-20261127`, output
  `runs/5b-projected-native-after-pilot-20261127`. CPU waiter
  `queue_projected_preflight.py` monitors the original pilot driver identity;
  it runs only after that driver exits with all32 videos/8 evaluations complete.
  It never takes GPU3 between pilot jobs. All inputs/sources are hashed in
  that queue's protocol; do not change them silently. Failed/incomplete pilot
  termination leaves the native preflight unexecuted for explicit review.
  Direction attribution preparation (2026-11-27): the two completed unique
  prompts/four trajectories have12 positive and2 negative accepted residual
  proposals,6 rejections (exclude the duplicated cross-GPU1% trajectory).
  Separate `signed_residual_control.py`/`run_signed_residual_control.py` apply
  a predetermined sign at all five points without energy or PC selection.
  Two CPU tests covering both signs verify no scoring/decoding, native DPM
  parity and identical final latents to the original callback when it selects
  the same signs. No native control video yet. This is not claimed equivalent
  to increasing CFG scale; accepted-update counts/compute differ from gated
  guidance. The shared harness loads but never calls the frozen encoder.
  Plan: `runs/5b-energy-revision-audit-20261126/signed_direction_control_proposal.json`.
  Retrospective fixed-gain check on three completed unique prompts/five
  trajectories (including honey before its PC scoring): all25 stored choices
  agree between legacy-relative and predeclared mean-gain0.001(total1.023).
  Do not claim a new fixed-threshold video or PC result from this replay.
  It provides no observed selection change from threshold replacement alone;
  retain the hypothesis/control pending the full pilot. Record:
  `inference/experiment_records/20261127_fixed_gain_decision_audit.json`.
  Expanded stored-state replay after six full-batch scenes and completed wheel
  0.5%/1% videos:8 unique prompts,13 trajectories,65 decisions, all unchanged
  under fixed mean-gain0.001(total1.023). Duplicate cross-GPU diving1% excluded.
  Legacy total thresholds span0.03694..2.45135. No observed selection effect
  from threshold replacement alone; this is not a new fixed-gain generation
  or PC result. Keep planned controls; no PC-driven threshold fit. Record:
  `inference/experiment_records/20261127_fixed_gain_expanded_65_decisions.json`.
  Fixed-lambda retrospective diagnostic after three scenes:
  `regularized_after_three_scenes.json` in the audit directory shows honey's
  regularized final energy also decreases45.966 while PC declines0.03125.
  Do not promote regularization from the historical freeze/blur ordering or
  retune lambda from these PC results. Actual regularized interventions remain
  untested; this final-spectrum diagnostic alone does not establish their outcome.
  Bottle pilot terminal-spectrum check (2026-11-27): at the unchanged
  lambda8.20617960568988, the PC/SA-worst2% clip is also lowest under regularized
  energy (delta-69.3793; PC-0.0490723,SA-0.316406). Lowest20% ordered values
  contribute16.69% of absolute log-spectrum change, not evidence of an error
  concentrated solely in tiny singular values. Do not claim regularization
  alone fixes alignment or retune lambda from this result. This is a stored
  final-spectrum diagnostic, not an actual regularized-guidance trajectory.
  Record: `inference/experiment_records/20261127_regularized_bottle_failure_check.json`.
  Separate development driver `inference/scripts/run_energy_followup_gpu3.py`
  now prepares/runs the five previously declared methods (exact-fixed,
  regularized, projected64, fixed positive/negative) on the eight pilot lines.
  Reuses16 matched baseline/exact-relative clips and generates40 new clips;
  scores final full-JEPA energy and independent PC/SA, exports all-frame sheets
  and paired comparison videos. Four CPU guard/config/trace tests pass, and
  actual admission correctly rejects the still-live pilot. No follow-up batch
  or strength is selected yet. Preparation requires complete pilot32/8, passed
  native projected preflight and a global selection record hashing the complete
  pilot summary plus each `line_XXXX/strength_visual_review.json`. Source and
  evidence hashes are frozen on prepare. Native execution and independent
  validation remain pending; this development driver never auto-promotes.
  Record: `inference/experiment_records/20261127_energy_followup_driver_preparation.json`.
  Independent-validation driver prepared separately:
  `inference/scripts/run_energy_validation_gpu3.py` with paired scorer wrapper.
  Four CPU guard/config tests pass; no native validation or new batch launched.
  Requires inactive completed56-condition/eight-scene development, one frozen
  energy method/strength, all development summaries and per-scene
  `method_comparison_visual_review.json` hashes, plus a recorded no-prior-heldout-
  output-exposure attestation (software cannot prove reviewer knowledge).
  Prepare reads heldout prompt metadata only. Run generates fresh baseline and
  chosen energy method on reserved8, seed42, GPU3, then independent PC/SA/full
  energy and paired statistics. No automatic promotion; manual visual review
  required. After exposure, these prompts cannot validate a later revision as
  unseen again. No method selected. Record:
  `inference/experiment_records/20261127_independent_validation_driver_preparation.json`.
  Retained wheel baseline/0.5% CPU integration also passed the shared paired
  evaluation-input/summarization path: PC/SA and FP32-softmax deltas, cost,
  pixel/frame diagnostics and3 accepted updates exactly reproduce saved data;
  paired49-frame video and sheets exported in a removed temporary directory.
  No GPU rerun, new intervention or heldout output access; native validation
  remains pending. Record:
  `inference/experiment_records/20261127_validation_pair_io_smoke.json`.

- Full three-condition VideoPhy batch (explicit user scope, 2026-11-26):
  generate all 344 exact detailed prompts except excluded lines135/322, one
  seed42 each: 342 prompts x original CogVideoX-5B, released VideoREPA-5B LoRA,
  and original5B + JEPA-SCORE guidance = 1026 newly generated videos. This
  supersedes baseline-quality screening as a prerequisite for this batch;
  retain all requested scenes regardless of PC or apparent quality. Use
  `inference/scripts/run_threeway_videophy.py` in T2V_cogvideox, GPU0 only,
  shared GPU lock, BF16/DPM50 trailing/DynamicCFG6/model CPU offload,
  49frames/720x480/8fps for ALL conditions. This is a new matched batch;
  do not reuse historical FP16 outputs or replace the current_decode parity
  path. Official aHapBean/VideoREPA revision5438a0208c973fa5bec7d74486694f03e72ec939,
  rank128/alpha64, fusion0.5, actual alignment transformer/pipeline classes.
  JEPA energy is complete pooled 1023-dimensional non-null log-volume,
  minimized E=-sum(log sigma), frozen FP32 target encoder, FP64 Gram.
  Guide steps25/30/35/40/45 using both signs of the normalized CFG residual,
  1% noisy-latent RMS and minimum relative decrease0.001; compare one-call
  next-timestep clean estimates without rollout or a latent energy gradient.
  Record every candidate/selection, verify next actual clean predictions,
  score final exported-video energy and VideoCon PC/SA independently for
  all three variants, and produce full three-way comparison videos. PC never
  selects candidates or prompts. Treat density-to-physics as a hypothesis.
  Use durable detached execution and validate completed hashes on resume.
  Freeze source/configuration provenance before launch; no silent mid-batch
  implementation changes. Full generation is explicitly authorized and needs
  no repeated approval; report actual ongoing counts, not completion early.

- Canonical compatibility path (explicit user selection, 2026-11-26): match
  CogVideo's existing `current_decode`, rather than replace CogVideo with the
  recent JEPA-SCORE method. Use `inference/scripts/run_cogvideo_current_decode.py`
  and `T2V_cogvideo_reference` for this comparison. Its byte-identical source
  snapshot is `inference/reference/cogvideo_current_decode/`; verify against
  `/home/jm.lim/CogVideo/inference` when present and fail on drift. Keep old
  adaptations and JEPA-SCORE as separately named historical/experimental paths.
  Reference protocol: DPM trailing/Dynamic CFG6/FP16/CPU seed42, sequential
  offload, current noisy-latent decode (no clean prediction/rollout), HF V-JEPA2
  CUDA FP16 with skip_predictor=True, pooled one-sided sensitivity squared,
  central latent FD with one random direction, epsilon0.05, energy epsilon0.01
  and one probe, strength0.01 at all zero-based steps0..49. There is no energy
  acceptance test. Do not label this JEPA-SCORE. Probe RNG continues across
  prompts in the original batch; prompt order and completed/skipped prefixes
  matter to guided reproduction. Historical installed runtime/MP4 are unknown.
  Share the new pinned environment and checkpoint paths across BOTH entrypoints
  to compare current implementations; do not upgrade existing environments.
  Validation completed: seven compatibility tests and four original CogVideo
  tests passed in the shared environment. GPU0 actual first callback (t999)
  matched FP16 encoder inputs/tokens, pooled energies, probes and corrected
  latents exactly; main/global RNG unchanged, only one main scheduler call.
  Measured relative correction0.010002. Full 50-step video equality was not
  tested. Record: `inference/experiment_records/20261126_current_decode_alignment.json`.
  The requested diving generation then completed in
  `runs/5b-current-decode-diving-20261126/current_decode/0031.mp4`: exact line32,
  seed42, all50 corrections applied, 49frames/720x480/8fps, 1857.265s including
  export. First-step parity audit is distinct from this single full generation;
  no paired full-video equality or PC-improvement claim. Record:
  `inference/experiment_records/20261126_current_decode_diving.json`.
  Matched baseline subsequently completed at `baseline/0031.mp4` in the same
  run directory (435.463s). All arguments except mode, runtime, source hashes,
  checkpoint provenance and offload match the guided run. The side-by-side
  `baseline_vs_guidance.mp4` shows baseline left/guidance right; pixel MAE5.763
  on0..255. This pair has not been PC/SA-scored; no visual physics improvement
  is established. See `paired_summary.json` in that run directory.
  Direct CogVideo baseline rerun also completed using its actual
  `inference/cli_demo.py` from `/home/jm.lim/CogVideo`, in the shared environment
  with the same explicit parameters. `CogVideo/outputs/diving_baseline_direct_20261126/baseline.mp4`
  is byte-identical to the compatibility baseline (all49 decoded frames exactly
  equal, pixel MAE0; SHA256 starts0e68103f). This establishes current full-video
  baseline parity, not historical reproduction. Current CLI defaults are1.5-5B,
  BF16,81frames versus explicit5B/FP16/49; the past executed command/runtime are
  still unknown. Record: `inference/experiment_records/20261126_cogvideo_direct_baseline.json`.

- CogVideo-setting diving match (user request, 2026-11-26):
  `runs/5b-dynamic-diving-20261126` uses exact detailed line32, original pinned
  CogVideoX-5B, FP16, DPM trailing, Dynamic CFG base6, CPU seed42, 50 steps,
  49 frames at480x720/8fps on GPU0. This explicit request overrides the older
  BF16/constant-CFG requirement for this matched pair only. Baseline and guided
  runs share model CPU offload (saved historical CogVideo batch used sequential
  offload; historical MP4/runtime remain unlocated). No bitwise historical-match
  claim. Clean-estimate pooled JEPA guidance uses steps25/30/35/40/45, +/-3%
  latent RMS, complete non-null spectrum, minimum relative descent0.001.
  Auxiliary CFG must match the installed pipeline's literal training-timestep
  formula at the NEXT timestep; do not replace it with a loop-index ramp.
  Verify each selected estimate exactly against next native DPM prediction.
  Legacy rollout classes still reject Dynamic CFG. Record baseline quality
  before the guided run and final quality before PC/SA; no PC-driven selection.
  Completed: four updates accepted (25/30/40/45), step35 rejected; all five
  next-prediction checks passed. PC declined0.1328125 ->0.07568359 and SA
  0.95703125 ->0.94140625; FP32 scoring confirms both declines. Generation
  baseline287.8s/guided2604.6s; guided peak14.63GiB, 15 full energies2039.8s.
  Pixel MAE6.14/255 demonstrates changed video; broad pool-entry action remains,
  with altered water/shadow detail and some local distortions, but no established
  physical improvement. Retain this failed PC-improvement development case.
  Record: `inference/experiment_records/20261126_dynamic_diving.json`.

- Clean-estimate frequency experiment (user request, 2026-11-26): increase
  middle/late guidance frequency on GPU0. `runs/5b-clean-frequency-20261126`
  compares clean-estimate steps30/40 with steps25/30/35/40/45 on the same wheel
  and hammer prompts, seed42, original 5B DPM50/CFG6. Keep the complete pooled
  JEPA-SCORE energy, +/-3% RMS CFG-residual proposals and 0.001 acceptance
  threshold. Change candidate evaluation only: one denoiser call at the next
  timestep, no rollout or scheduler advancement. Preserve DPM history/RNG and
  verify selected clean estimates against the next actual main prediction.
  Reuse baseline and previous rollout videos. This is an unequal-compute
  development comparison; extra steps change both frequency and covered range.
  Do not sum different-step energy drops as a final-video energy decrease.
  Judge final PC/SA, visible action/quality and measured runtime separately.
  This request scopes the current schedule study to middle/late steps, rather
  than the older full-schedule recommendation. No motion_topk/Wan/extra seeds.
  Completed: wheel PC baseline0.1328125 / clean_2 0.1640625 / clean_5 0.14746094;
  hammer PC baseline0.02294922 / clean_2 0.02038574 / clean_5 0.033203125.
  Five versus two calls helps hammer but hurts wheel; both five-call outputs
  beat baseline PC. Actual accepted updates are wheel1/2 and hammer1/3.
  Five-call generation costs43.8–44.1min, ~79% full spectral scoring, versus
  20.5–20.8min for two clean calls. No clear physical correction established by
  contact-sheet review. All14 next-prediction checks and retained PC/SA parity
  passed. Initial GPU preflight caught scalar placement affecting BF16 rounding;
  fixed by matching native DPM CPU-alpha arithmetic, with a regression test.
  Record: `inference/experiment_records/20261126_clean_frequency.json`.

- Direct full-spectrum intervention pilot (2026-11-25):
  `runs/5b-pc-guidance-20261125` uses matched original CogVideoX-5B videos,
  exact detailed VideoPhy lines111/26, seed42, DPM50, CFG6. At steps30/40,
  bidirectional 3% RMS CFG-residual proposals are accepted only after a full
  rollout and lower E=-sum(log sigma). Wheel accepted two updates, E -1018.73
  to -1086.13, PC 0.1328125 to 0.1640625, SA 0.9453125 to 0.94140625.
  Hammer accepted none and exactly reproduced baseline (PC 0.0229492).
  This is an actual matched PC improvement case, not established physical
  correctness or generalization. Full terminal latent parity passed. The
  optimizer is derivative-free and sparse, not exact latent autograd or a
  full-schedule TITAN reproduction. The energy-only smaller-step hammer
  follow-up is `runs/5b-pc-guidance-refined-20261125`: all six smaller candidates
  were rejected and its video is also byte-identical to baseline. It is adaptive
  development, not an additional independent prompt. PC never selects candidate
  updates. Direction-only/matched-compute controls remain needed to attribute
  any improvement specifically to spectral energy selection.

- Direct intervention priority (user correction, 2026-11-25): the user clarified
  that success is increased VideoCon-Physics PC after guidance relative to a
  matched baseline; cross-video energy/PC correlation is not a prerequisite.
  They explicitly selected JEPA-SCORE E=-sum(log sigma), not the legacy pooled
  squared sensitivity, for the new experiment. Proceed with matched CogVideoX-5B
  interventions on GPU0; record actual energy decreases and final delta-PC,
  plus visual/action preservation. Do not block interventions solely because
  six-video cross-prompt correlation was weak. Keep rank/floor conventions and
  label any surrogate or sparse pilot accurately. This supersedes the earlier
  recommendation to require new physical-error discrimination before guidance.

- Full pooled spectral audit (2026-11-25): `runs/5b-jepa-spectrum-20261125`
  evaluates the complete 1024-output Jacobian, removes the known LayerNorm null
  direction and computes 1023 non-null log singular values. This is a pooled
  V-JEPA2 adaptation of JEPA-SCORE, higher-is-better S / minimized E=-S.
  Six seen originals gave PC rho +0.029 (exact p=1.0); wine freeze increased S,
  hammer freeze decreased it, and both blur controls decreased S. Density is
  not validated as standalone physical/action guidance. Median score-only cost
  was 142s, peak GPU allocation 3.55 GiB, CPU Jacobian 12 GiB. Do not extrapolate
  to gradient-through-score or diffusion/VAE costs. Offline SLQ used stored
  exact Gram matrices: depth32/probes16 got 9/12 paired-control directions,
  depth128 got 12/12 at 2048 operator calls. Oracle deflation excludes eigenspace
  acquisition cost; neither is a validated cheap encoder implementation.
  All videos remain development data. Record: `20261125_jepa_spectrum.json`
  in `inference/experiment_records/`. Prioritize within-scene physical-error
  discrimination and action preservation before adopting the density score.

- JEPA-SCORE motivation (user clarification, 2026-11-25): the original idea
  was inspired by "Gaussian Embeddings: How JEPAs Secretly Learn Your Data
  Density", https://arxiv.org/html/2510.05949v1 . Equation 5 sums log singular
  values of the encoder Jacobian; higher scores indicate greater learned
  density under the paper's assumptions. Our minimized pooled Frobenius/trace
  sensitivity is a different hypothesis, not a reproduction. Do not interpret
  the previous trace/ratio failures as refuting JEPA-SCORE or silently reverse
  the existing energy's sign and call it equivalent. Audit spectral functional,
  rank/floor convention, density-score orientation and pooled-embedding
  assumptions first. Keep the frozen encoder and pooled requirement; no
  predictor substitution is implied. Density is not guaranteed physical
  correctness. Matrix-free JVP/VJP spectral methods need accuracy/cost checks;
  low-rank or regularized logdet scores must be labeled as surrogates.
  All previously scored videos are now development data for new hypotheses.
  See `inference/experiment_records/20261125_jepa_score_audit.json`.

- Sensitivity objective search (2026-11-25): `runs/5b-pooled-variants-20261125`
  and `runs/5b-motion-directions-20261125` compare 42 declared configurations,
  with a joint exact maximum-|rho| permutation correction. The temporal/static
  JVP sensitivity ratio is a candidate diagnostic, not a validated reward:
  development rho -0.886, adjusted p=0.292, six videos. Raw JVP energy decreased
  on all six freeze-first controls; the ratio decreased on two. Temporal
  data-dependent directions become zero for frozen videos. Do not use these
  as unconstrained standalone physics losses or infer video improvement from
  cross-video correlation. Raw/relative ratio labels are algebraic duplicates.
  Freeze selection before separate-prompt PC scoring; do not reselect candidates
  on the retained three-clip transfer check or prospective exact detailed
  VideoPhy lines 26/37/82 (`runs/5b-variant-validation-20261125`). Evaluate PC,
  SA, visual quality and motion separately; a frozen scene may have high PC.
  Completed validation did not reproduce the inverse association: candidate rho
  +0.5 on the three retained custom clips and +1.0 on the three new VideoPhy
  clips (n=3 each; neither is population evidence). Do not promote the ratio
  based on its six-video development result or reselect on these validation
  scores. Records: `20261125_sensitivity_variants.json` and
  `20261125_candidate_validation.json` in `inference/experiment_records/`.

- Pooled Jacobian audit (2026-11-25): `runs/5b-jvp-audit-20261125` compares
  one-sided/central FD with forward AD on the same six retained MP4s. Epsilon
  0.01 did not approximate local derivatives well. Use the audited JVP as a
  numerical reference; its existing explicit-attention fallback does not modify
  weights/source. This is encoder-input sensitivity, not latent guidance.
  JVP energy still showed no clear inverse PC association (rho +0.257, n=6).
  Do not claim fixing FD validates the physical objective, or extrapolate its
  2.66 GiB encoder-only memory to differentiation through VAE/rollout/energy.
  See `inference/experiment_records/20261125_pooled_jvp_audit.json`. Keep pooled
  aggregation and treat normalized features/structured probes as untested
  hypotheses requiring development and separate held-out validation.

- PC-energy study (2026-11-25): the user requests several newly generated
  CogVideoX-5B videos scored by VideoCon-Physics and our pooled Physical Energy.
  The prospective six-scene batch is `runs/5b-pc-energy-20261125`; retain all
  completed scenes irrespective of PC/energy/visual quality. Use continuous
  VideoCon-Physics scores before thresholding, not human reference labels
  transferred from another video. The evaluator has a separate `T2V_videocon`
  environment. Serialize generation, V-JEPA2 and VideoCon on physical GPU0.
  Average energy probe repetitions per video; they are not independent samples.
  Report small-sample uncertainty and epsilon sensitivity, and do not interpret
  cross-prompt correlation as evidence that guidance causes PC improvement.

- Current priority (2026-11-24): the user explicitly returned to CogVideoX-5B
  for testing before Wan. Use `T2V_cogvideox`, physical GPU 0, pooled guidance
  and one generation seed per prompt. First diagnose objective validity and
  estimator stability on retained 5B videos. Probe repeat seeds are measurement
  repetitions, not additional video generation seeds. Keep the isolated Wan
  environment available, but defer Wan implementation and generation.

- Previous backbone direction (2026-11-19): the user wants to apply our method
  to pretrained Wan2.1-T2V-1.3B after reviewing DreamWorld (arXiv:2603.00466).
  This migration is deferred by the November 24 instruction above. When resumed,
  use original Wan-AI T2V weights, not
  DreamWorld fine-tuned weights, Wan-Fun, or VACE. Keep training-free frozen
  V-JEPA2 pooled sensitivity, physical GPU0 and one seed per prompt.
  See `inference/experiment_records/wan21_transition_20261119.json` for the
  audited checkpoint and migration protocol; it is not an implemented runner.
  The current editable Diffusers installation lacks WanPipeline. Prepare an
  isolated Wan environment rather than upgrading the working CogVideoX stack.
  The separate runtime is `T2V_wan21`; install its pinned dependencies from
  `requirements-wan21.lock`. Never install those into `T2V_cogvideox`.
  Audit flow prediction, sigma indexing, BCTHW latents, channel-wise VAE
  normalization and scheduler continuation before transferring guidance.

- The user's research specification is in
  `/home/jm.lim/.codex/attachments/5ab8c754-c230-454a-bfae-2d70de85e827/Pasted text.txt`.
  Read it when resolving methodology questions. Treat its reported historical
  settings as claims to compare against actual code and run manifests.
- The objective is training-free physics guidance using the input Jacobian
  sensitivity of the frozen V-JEPA2 vision encoder. Predictor omission is
  intentional, not a defect; do not replace this objective with prediction
  error without a new user instruction. Sensitivity as a physical anomaly
  signal is a hypothesis to validate, not an established physical reward.
- On 2026-11-19 the user explicitly excluded `motion_topk` from upcoming
  experiments and requested `pooled` aggregation. Keep the current guidance
  study pooled (mean token responses before squaring); do not substitute
  token top-k, motion top-k, token-wise mean energy, or event-local energy.
  Preserve historical results and defer event variants until separately resumed.
- Guidance schedule audit (2026-11-19): TITAN-Guide Algorithm 1 applies an
  update at each outer denoising step; Appendix 8 specifies 20 steps for its
  AnimateDiff experiments. Our 5B step-45-only pilot is a sparse diagnostic,
  not a reproduction or evidence against full-schedule guidance. Include a
  full-schedule pooled condition in the next schedule study and report actual
  accepted updates separately from scheduled calls. Distinguish outer guidance
  frequency, inner rollout length, and repeated optimization within a step.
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
- On 2026-11-19 the user explicitly requested CogVideoX-5B experiments. Use
  `inference/configs/cogvideox_5b_baseline.json` (pinned revision, BF16) and
  separate 5B run directories and labels. Start with the two exact user-provided
  diving prompts. Screen the baseline outputs before the guidance sweep; the
  5B driver requires a recorded baseline review, not additional user approval.
- The 5B configuration now explicitly selects DPM after the first DDIM baseline
  batch failed visual screening. Preserve that historical batch. DPM rollouts
  must clone the callback's previous clean prediction and main generator state,
  reproduce the untouched continuation, and use common future noise for all
  candidates without advancing the main generator. Constant CFG remains 6.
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

- Remaining fixed pilot lines59/111/133/171/257 have prospective qualitative
  review criteria recorded before their new pilot videos exist:
  `inference/experiment_records/20261127_remaining_pilot_visual_criteria.json`.
  Track swing/support continuity, hammer contact/insertion, stone entry/splash,
  boot contact/can deformation, and ink introduction/spread. Preserve actions;
  distinguish missing events from physical errors and account for occlusion,
  camera motion, wind and fluid advection. No exact force/gravity/diffusion or
  audio judgment from silent clips. This is a manual development-review aid,
  not a changed frozen generation/evaluation protocol or independent labeling.

- CPU review helper: `inference/scripts/prepare_video_review.py --manifest
  <completed-manifest> --output <new-directory> [--baseline <manifest>]`
  verifies the retained video hash/49frames/8fps and renders all49 frames.
  It never reads PC/SA and does not claim the reviewer is blinded or pre-PC.
  Record actual visual observations separately; pixel/motion diagnostics are
  not physics scores. Actual soup VideoREPA/baseline check and rendered sheet
  inspected; see `inference/experiment_records/20261127_review_artifacts_tool.json`.

- On 2026-11-19 the user requested deletion of unnecessary generated videos.
  Rejected screening media, failed 5B DDIM media, and excluded domino/cloth
  media were pruned; see `runs/media_cleanup_20261119.json` and per-batch
  `media_cleanup.json`. Preserve their prompts, configurations, logs and
  metrics as historical records. Earlier instructions to preserve historical
  runs do not require retaining or regenerating this explicitly deleted media.

- The current priority (2026-11-19) is finding visually natural 5B baselines
  with clear physical errors. Use one seed per prompt initially, as explicitly
  requested; do not spend the screening budget on a multi-seed sweep. Separate
  physical violations from prompt noncompliance, visual collapse, and events
  that cannot be judged. Select by visible evidence, not our sensitivity score.
  Retain physically plausible natural outputs as preservation controls.

- On 2026-11-19 the user excluded domino-chain and wet-cloth-wringing scenes
  from further development experiments because baseline videos were visibly
  unnatural. See `inference/configs/scene_exclusions.json`. Preserve completed
  runs as historical diagnostics; do not rerun these scenes or include them in
  the selected development showcase. Screen baseline scene/action quality before
  allocating further guidance sweeps. Record selection reasons and distinguish
  this screened development set from an unfiltered benchmark evaluation.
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
