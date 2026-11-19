"""Run the five-condition response pilot on two exact user-provided diving prompts."""
import argparse
import json
from pathlib import Path

import run_guidance_response_pilot as base


def prepare(batch):
    from transformers import AutoTokenizer
    source = base.ROOT / "inference/prompts/physics_diving_user_20261119.txt"
    prompts = source.read_text().splitlines()
    if len(prompts) != 2 or any(not p.strip() for p in prompts):
        raise ValueError("Expected two exact user prompts")
    tokenizer = AutoTokenizer.from_pretrained(base.ROOT / "ckpt/cogvideox-2b/tokenizer", local_files_only=True)
    scenes = []
    for i, (name, prompt) in enumerate(zip(("Diver with sharp splash", "Headfirst dive with minimal splash"), prompts), 1):
        tokens = len(tokenizer(prompt).input_ids)
        if tokens > 226:
            raise ValueError("Prompt exceeds token limit; do not truncate")
        scenes.append(dict(name=name, prompt=prompt, line_1based=i, tokens=tokens,
                           provenance="User-provided exact text, 2026-11-19"))
    # Reuse the validated pilot configurations; replace prompt metadata before launch.
    base.prepare(batch)
    (batch / "prompts.txt").write_bytes(source.read_bytes())
    baseline = json.loads((batch / "baseline_config.json").read_text())
    baseline["prompt_protocol"] = "user_exact_diving_20261119"
    base.write(batch / "baseline_config.json", baseline)
    experiment = json.loads((batch / "experiment.json").read_text())
    experiment.update(scenes=scenes, source=str(source), source_sha256=base.sha(source),
                      prompt_protocol=baseline["prompt_protocol"],
                      evaluation_focus=["Requested dive and splash behavior for each prompt separately.",
                                        "Body continuity, water contact, submersion and splash timing.",
                                        "Change magnitude versus baseline, visual damage, runtime and memory."],
                      prompt_comparison_caveat="Both wording and requested splash behavior differ; this is not an isolated prompt-length experiment.")
    for path in ("inference/scripts/run_diving_response_pilot.py", str(source.relative_to(base.ROOT))):
        experiment["source_hashes"][path] = base.sha(base.ROOT / path)
    experiment["file_hashes"] = {p.name: base.sha(p) for p in batch.iterdir() if p.name != "experiment.json"}
    base.write(batch / "experiment.json", experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.stage == "prepare":
        prepare(batch)
    else:
        base.run(batch)
