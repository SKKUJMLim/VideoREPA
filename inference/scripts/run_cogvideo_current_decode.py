"""Execute the unchanged CogVideo batch implementation in the shared runtime.

Accepts the same arguments as CogVideo/inference/batch_generate_videophy.py.
Use T2V_cogvideo_reference/bin/python for BOTH repositories. JEPA-SCORE and
the older adapted rollout paths are separate methods, not this compatibility
implementation. The batch's probe RNG deliberately continues across prompts.
"""
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT/'inference/reference/cogvideo_current_decode'
VERSIONS = {'torch':'2.8.0+cu128', 'torchvision':'0.23.0+cu128',
    'diffusers':'0.35.2', 'transformers':'4.57.1', 'accelerate':'1.11.0'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_snapshot(source=None):
    manifest = json.loads((REFERENCE/'provenance.json').read_text())
    for name, item in manifest['files'].items():
        if sha(REFERENCE/name) != item['sha256']:
            raise RuntimeError(f'Pinned CogVideo snapshot changed: {name}')
        if source is not None and sha(Path(source)/name) != item['sha256']:
            raise RuntimeError(f'CogVideo source drift: {name}; audit before synchronizing')
    return manifest


def load_reference(source=None):
    """Load a private module pair without colliding with native physics_guidance."""
    folder = Path(source) if source is not None else REFERENCE
    prefix = '_cogvideo_reference_' + hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:12]
    def load(name):
        spec = importlib.util.spec_from_file_location(prefix+'_'+name, folder/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    physics = load('physics_guidance')
    previous = sys.modules.get('physics_guidance')
    sys.modules['physics_guidance'] = physics
    try:
        batch = load('batch_generate_videophy')
    finally:
        if previous is None:sys.modules.pop('physics_guidance',None)
        else:sys.modules['physics_guidance'] = previous
    return physics, batch


def check_new_progress(path, offset):
    if not path.exists():return []
    with path.open() as stream:
        stream.seek(offset)
        rows=[json.loads(line) for line in stream if line.strip()]
    failed=[r['index'] for r in rows if r.get('status')=='failed']
    if failed:raise RuntimeError(f'Original batch reported failed generations: {failed}; see progress.jsonl')
    return rows


def main():
    # Establish physical-device mapping before importing torch/diffusers.
    if os.environ.get('CUDA_VISIBLE_DEVICES','0') != '0':
        raise RuntimeError('This experiment is assigned to physical GPU0 only')
    os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    canonical=ROOT.parent/'CogVideo/inference'
    provenance = verify_snapshot(canonical if canonical.is_dir() else None)
    runtime = {p:importlib.metadata.version(p) for p in VERSIONS}
    if runtime != VERSIONS:
        raise RuntimeError('Use T2V_cogvideo_reference/bin/python for both repositories; '+str(runtime))
    _,batch = load_reference()
    args = batch.parse_args()
    if args.physics_guidance_token_aggregation != 'pooled':
        raise ValueError('The user-selected compatibility experiment uses pooled aggregation')
    if args.physics_guidance_device not in ('cuda','cuda:0','auto'):
        raise ValueError('V-JEPA2 must also use physical GPU0')
    output = Path(args.output_root);output.mkdir(parents=True,exist_ok=True)
    record = dict(status='waiting_for_gpu0', method='cogvideo-current-decode' if args.mode=='current_decode' else 'baseline',
        source=provenance, runtime=runtime, arguments=vars(args), physical_gpu=0,
        physics_enabled=args.mode=='current_decode',
        model_sources={key:json.loads((Path(value)/'baseline_source.json').read_text())
            if (Path(value)/'baseline_source.json').is_file() else {'model_id_or_path':value,'revision':'not pinned by this invocation'}
            for key,value in [('generator',args.model_path),('encoder',args.physics_guidance_model)]},
        prompt_file_sha256=sha(args.prompts_path), wrapper_sha256=sha(__file__),
        energy='Pooled one-sided encoder finite-difference sensitivity squared; not JEPA-SCORE',
        evaluation='Decode current post-step noisy latent directly; no clean estimate or rollout',
        correction='Central latent directional finite differences; RMS normalization; no energy acceptance test',
        offload='sequential', dynamic_cfg=True, encoder='Hugging Face AutoModel, CUDA FP16, skip_predictor=True',
        seed_policy='CPU diffusion generator reseeded per prompt; energy/latent probe RNG continues across batch prompts',
        historical_bitwise_reproduction_verified=False)
    records = output/'compatibility';records.mkdir(exist_ok=True)
    path=records/f'{args.mode}_{time.time_ns()}.json'
    def save():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(path)
    save()
    try:
        with open(ROOT.parent/'.gpu0-research.lock','a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            record['status']='running';save()
            progress=output/'progress.jsonl'
            offset=progress.stat().st_size if progress.exists() else 0
            batch.main()  # Original load, config, callback, generator and export.
            record['new_progress']=check_new_progress(progress,offset)
        record['status']='complete'
    except BaseException as exc:
        record.update(status='failed',error=repr(exc));raise
    finally:save()


if __name__=='__main__':main()
