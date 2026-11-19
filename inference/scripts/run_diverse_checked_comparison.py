"""Queue four non-ball scenes using the same checked-rollout experiment settings."""
import argparse
import json
from pathlib import Path

import run_checked_comparison as base


def prepare(batch):
    source=base.ROOT/"inference/prompts/checked_diverse_detailed_v1.txt"
    provenance=json.loads(source.with_suffix(".json").read_text())
    prompts=source.read_text().splitlines()
    entries=provenance["entries"]
    if base.sha(source)!=provenance["prompt_file_sha256"] or len(prompts)!=4 or prompts!=[e["prompt"] for e in entries]:
        raise ValueError("Detailed prompt provenance mismatch")
    base.prepare(batch)
    (batch/"prompts.txt").write_text("\n".join(prompts)+"\n")
    base.write(batch/"prompt_provenance.json",provenance)
    experiment=json.loads((batch/"experiment.json").read_text())
    experiment.update(prompts=prompts,scene_names=[e["display_name"] for e in entries],
                      prompts_sha256=base.sha(batch/"prompts.txt"),
                      prompt_provenance_sha256=base.sha(batch/"prompt_provenance.json"))
    for name in ("run_diverse_checked_comparison.py","assemble_checked_comparison.py"):
        path="inference/scripts/"+name
        experiment["source_hashes"][path]=base.sha(base.ROOT/path)
    experiment["limitations"].append("Four selected non-ball VideoPhy scenes; not a full benchmark evaluation.")
    base.write(batch/"experiment.json",experiment)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run"))
    parser.add_argument("--batch",type=Path,required=True)
    args=parser.parse_args()
    batch=args.batch.resolve()
    if args.stage=="prepare":
        prepare(batch)
    else:
        base.run(batch)
        from assemble_checked_comparison import main
        main(batch)
