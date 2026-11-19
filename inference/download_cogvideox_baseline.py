"""Download the original CogVideoX-2B weights at the baseline's pinned revision."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "inference/configs/cogvideox_2b_baseline.json").read_text())
    target = root / config["model_path"]
    snapshot_download(
        repo_id=config["model_id"],
        revision=config["revision"],
        local_dir=target,
        max_workers=3,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*",
            "transformer/*",
            "vae/*",
            "LICENSE",
        ],
    )
    (target / "baseline_source.json").write_text(
        json.dumps({"repo_id": config["model_id"], "revision": config["revision"]}, indent=2) + "\n"
    )
    print(f"Checkpoint ready: {target}")


if __name__ == "__main__":
    main()
