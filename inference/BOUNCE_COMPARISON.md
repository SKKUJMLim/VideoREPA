# Bouncing-ball guidance comparison

This is Project 2 (physics-aware generation), separate from Project 1
(learning to bridge the sim-to-real gap through video generation).

The exact new development prompt is in
[physics_bounce_v1.txt](prompts/physics_bounce_v1.txt). It replaces the moving-camera
baseball catch for this experiment. A large centered ball, a stationary camera,
and a visible floor make trajectory and contact easier to inspect. This framing
also helps keep the action inside the guidance encoder's center crop. The prompt
has 116 tokens with the local CogVideoX tokenizer (limit: 226).

All four conditions use that same prompt and seed 42, with the existing pinned
CogVideoX-2B checkpoint, 50 denoising steps, 49 frames, 720 x 480 output, 8 fps,
and constant CFG 6. Guidance settings other than the tested variable stay fixed.

| Condition | Method | Strength | Zero-based guidance steps |
| --- | --- | --- | --- |
| Baseline | No guidance | — | — |
| Current | Event guidance | 0.005 | 30, 40 |
| Stronger | Event guidance | 0.020 | 30, 40 |
| More frequent | Event guidance | 0.005 | 20, 25, 30, 35, 40, 45 |

The stronger and more frequent cases each change one variable relative to the
current-guidance case. This is an exploratory single-seed comparison, not a
benchmark or evidence that a particular setting improves physics.

[run_bounce_comparison.py](scripts/run_bounce_comparison.py) waits for Project 1's
80-update continuation and its existing follow-up evaluation pipeline to finish
successfully. It then checks GPU availability before each generation case.
CogVideoX uses physical GPU 1 and the guidance encoder uses physical GPU 0,
matching the prior split-device setup. The script does not stop or reorder
Project 1's training or evaluations. Idle checks cannot reserve GPUs against
unrelated processes that start later.

From the VideoREPA root, preview the commands without starting a GPU process:

```bash
T2V_cogvideox/bin/python inference/scripts/run_bounce_comparison.py --dry-run
```

To activate the queue in an environment with host GPU access:

```bash
T2V_cogvideox/bin/python -u inference/scripts/run_bounce_comparison.py
```

Running the preview does not activate the queue. A real invocation must remain
running in a persistent terminal or managed background process.

Inspect the resulting videos for continuous motion, bounces following floor
contact, decreasing bounce height, stable ball shape, and visible image artifacts.
Check guidance logs for nonzero effective updates and event masks near the
contacts. Greater image differences or lower encoder-sensitivity energy alone do
not establish better physics; suppressed motion is not a successful correction.
