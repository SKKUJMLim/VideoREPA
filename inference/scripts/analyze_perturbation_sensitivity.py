"""JSON serialization adapter for the frozen audit's NumPy integer counts.

Leaves the numerical analysis and frozen measurement source unchanged.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import audit_perturbation_sensitivity as audit
from run_threeway_videophy import save,sha,stamp


def native(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:native(item) for key,item in value.items()}
    if isinstance(value,list):return [native(item) for item in value]
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    audit.save=lambda path,data:save(path,native(data))
    audit.json=SimpleNamespace(dumps=lambda data,**kwargs:json.dumps(native(data),**kwargs))
    save(out/'analysis_serialization_amendment.json',dict(created_at_utc=stamp(),
        original_runner_sha256=sha(audit.__file__),adapter_sha256=sha(__file__),
        reason='Convert NumPy int64/bool scalars to native JSON types; numerical analysis unchanged.'))
    audit.analyze(out)
