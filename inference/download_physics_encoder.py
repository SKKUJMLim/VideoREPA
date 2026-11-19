"""Fetch pinned V-JEPA2 source and the official ViT-L training checkpoint."""

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "inference/configs/physics_guidance.json").read_text())
    source = root / config["world_source"]
    if not source.exists():
        subprocess.run(["git", "clone", "https://github.com/facebookresearch/vjepa2.git", str(source)], check=True)
        subprocess.run(["git", "checkout", config["world_revision"]], cwd=source, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if revision != config["world_revision"]:
        raise SystemExit("Existing source differs from the pinned revision; inspect it before changing it")
    checkpoint = root / config["world_checkpoint"]
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(checkpoint.suffix + ".download")
        print("Downloading the official ViT-L checkpoint (~5.1 GB)", flush=True)
        urllib.request.urlretrieve(config["world_checkpoint_url"], temporary)
        temporary.replace(checkpoint)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    metadata = {
        "url": config["world_checkpoint_url"],
        "source_revision": revision,
        "bytes": checkpoint.stat().st_size,
        "sha256": digest.hexdigest(),
    }
    checkpoint.with_suffix(".provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("V-JEPA2 ready:", checkpoint)


if __name__ == "__main__":
    main()
