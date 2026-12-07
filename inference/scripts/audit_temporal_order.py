"""Separate development-only input-order audit. Never reads PC/SA.

CPU prepare freezes exactly the same16 frames in three orders. GPU3 measure
requires the original strength pilot to finish and projected native preflight
to pass. It does not alter or replace the planned matched guidance comparisons.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))
from run_threeway_videophy import read, save, sha, stamp

AUDIT = ROOT/'runs/5b-energy-revision-audit-20261126'
PILOT = ROOT/'runs/5b-jepa-strength-gpu3-20261126'
NATIVE = ROOT/'runs/5b-projected-native-after-pilot-20261127/native'
SOURCES = [
    'inference/scripts/audit_temporal_order.py', 'inference/temporal_order_control.py',
    'inference/physics_guidance.py', 'inference/reference/cogvideo_guidance.py',
    'inference/jepa_spectral_guidance.py', 'inference/projected_jepa_guidance.py',
    'inference/scripts/study_jepa_spectrum.py', 'inference/scripts/audit_projected_logvolume.py',
    'inference/scripts/run_threeway_videophy.py',
]


def prepare(out):
    import imageio.v3 as iio
    import torch
    from PIL import Image, ImageDraw
    from temporal_order_control import ORDERS, reorder
    from jepa_spectral_guidance import tensor_sha
    from reference.cogvideo_guidance import PhysicsGuidanceConfig, VJEPAPhysicsGuidance
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=False)
    projection = read(AUDIT/'projected_logvolume/followup_protocol.json')
    regularizer = read(AUDIT/'followup_proposal_v2.json')['regularizer']
    ref = SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16), crop_size=(256,256),
        device=torch.device('cpu'), dtype=torch.float32,
        image_mean=torch.tensor([.485,.456,.406]).reshape(1,1,3,1,1),
        image_std=torch.tensor([.229,.224,.225]).reshape(1,1,3,1,1))
    # Existing development clips only; selection is by interaction type.
    manifests = [(2, ROOT/'runs/5b-threeway-videophy-20261126/line_0002/cogvideox/manifest.json'),
                 (32, PILOT/'line_0032/baseline/manifest.json'),
                 (26, PILOT/'line_0026/baseline/manifest.json')]
    inputs = [PILOT/'alpha_010.json', AUDIT/'projected_logvolume/followup_protocol.json',
              Path(projection['projection_path']), AUDIT/'followup_proposal_v2.json']
    tasks = []
    sampled = torch.linspace(0,48,16).round().long()
    for line, path in manifests:
        m = read(path); sample, = m['samples']; video = path.parent/sample['file']
        if m['status'] != 'complete' or sha(video) != sample['sha256']:
            raise ValueError('Incomplete or changed source')
        frames = iio.imread(video, plugin='FFMPEG')
        if frames.shape != (49,480,720,3): raise ValueError('Unexpected source dimensions')
        decoded = torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
        x = VJEPAPhysicsGuidance._preprocess(ref, decoded).permute(0,2,1,3,4).contiguous()
        inputs += [path, video]
        for name, order in ORDERS.items():
            folder = out/f'line_{line:04d}_{name}'; folder.mkdir()
            y = reorder(x, name).detach(); tensor = folder/'input.pt'; torch.save(y,tensor)
            sheet = Image.new('RGB',(4*256,4*280),'black'); draw = ImageDraw.Draw(sheet)
            for j, index in enumerate(order):
                ix = int(sampled[index]); col,row = j%4*256,j//4*280
                sheet.paste(Image.fromarray(frames[ix]).resize((256,256)),(col,row))
                draw.text((col+4,row+260),f'input{j}: source frame{ix}',fill='white')
            sheet.save(folder/'order.jpg',quality=92)
            tasks.append(dict(line_1based=line, variant=name, input=str(tensor),
                input_file_sha256=sha(tensor), input_tensor_sha256=tensor_sha(y),
                source_video=str(video), source_video_sha256=sample['sha256'],
                source_frame_order=[int(sampled[i]) for i in order],
                sheet=str(folder/'order.jpg'), sheet_sha256=sha(folder/'order.jpg')))
    protocol = dict(created_at_utc=stamp(), tasks=tasks, physical_gpu=3,
        physics_config=str(PILOT/'alpha_010.json'), projection=projection, regularizer=regularizer,
        source_sha256={f:sha(ROOT/f) for f in SOURCES}, input_sha256={str(p):sha(p) for p in inputs},
        hypothesis='Full/regularized/projected pooled Jacobian volumes may respond to temporal order, beyond per-frame appearance.',
        interpretation='Report each control-minus-original energy separately; no universal desired reversal sign or physical ground-truth labels.',
        input_policy='FP32 CPU inherited normalization/antialiased resize, then exact frame permutation; score these stored tensors as independent input coordinates.',
        scope='Supplementary development diagnostic only, not generation, PC evaluation, new seeds or independent validation.',
        limitations=['CPU preprocessing may differ slightly from earlier GPU terminal scoring; fresh originals are measured with every control.',
            'Reverse wheel motion can be plausible; even reversed pouring/diving is not a certified physics label.',
            'Interleave creates temporal discontinuities; detecting them does not prove understanding physical causality.',
            'No rank/lambda/strength selection or matched-guidance promotion is automated.',
            'No GPU execution until current pilot and queued native preflight finish; existing batches unchanged.'])
    save(out/'protocol.json',protocol)
    for f in SOURCES:
        dst=out/'source_snapshot'/f; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/f,dst)
    save(out/'status.json',dict(state='prepared', completed_inputs=0,total_inputs=len(tasks)))


def admission():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3': raise RuntimeError('Physical GPU3 only')
    with (PILOT/'.batch.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc: raise RuntimeError('Fixed pilot driver still active') from exc
    status=read(PILOT/'status.json')
    if (status['state'],status['completed_videos'],status['completed_scenes']) != ('complete',32,8):
        raise RuntimeError('Require complete32-video/eight-scene strength pilot')
    if read(NATIVE/'summary.json')['state'] != 'passed': raise RuntimeError('Require projected native preflight')


def claim_measurement(out, protocol):
    """A failed/partial measurement is history, never a cache to overwrite."""
    if (out/'runtime.json').exists() or any(
            (Path(t['input']).parent/'result.json').exists() for t in protocol['tasks']):
        raise FileExistsError('Retain prior results; prepare a separate audit directory')
    with (out/'measurement_claim.json').open('x') as stream:
        json.dump(dict(started_at_utc=stamp(), protocol_sha256=sha(out/'protocol.json'),
            policy='Single execution; failed/partial outputs preserved. Retry in a new prepared directory.'),stream,indent=2)
        stream.write('\n')


def measure(out):
    admission()  # Before any CUDA initialization, including gaps between pilot jobs.
    p=read(out/'protocol.json')
    for f,digest in p['source_sha256'].items():
        if sha(ROOT/f)!=digest: raise RuntimeError('Changed source: '+f)
    for f,digest in p['input_sha256'].items():
        if sha(Path(f))!=digest: raise RuntimeError('Changed input: '+f)
    native=read(NATIVE/'protocol.json')
    if native['rank']!=64 or native['projection_sha256']!=p['projection']['projection_sha256']:
        raise RuntimeError('Native projection differs')
    for f,digest in native['source_sha256'].items():
        if sha(ROOT/f)!=digest: raise RuntimeError('Native preflight source changed: '+f)
    with (ROOT.parent/'.gpu3-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        claim_measurement(out,p)
        import torch
        from physics_guidance import VJEPA2Tokens
        from jepa_spectral_guidance import FullPooledSpectrum, tensor_sha
        from projected_jepa_guidance import ProjectedPooledSpectrum
        torch.set_num_threads(4); torch.cuda.set_device(0); torch.cuda.set_per_process_memory_fraction(.75)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        if torch.cuda.mem_get_info()[0]<8*1024**3: raise RuntimeError('Need8GiB free after CUDA init')
        cfg=read(Path(p['physics_config'])); enc=VJEPA2Tokens(ROOT,cfg,torch.device('cuda:0'))
        enc.encoder.use_activation_checkpointing=False
        rows=[]
        save(out/'runtime.json',dict(started_at_utc=stamp(),encoder=enc.provenance,
            checkpoint_sha256=sha(ROOT/cfg['world_checkpoint']),torch=torch.__version__,cuda=torch.version.cuda,
            native_summary_sha256=sha(NATIVE/'summary.json')))
        try:
            for task in p['tasks']:
                folder=Path(task['input']).parent; result=folder/'result.json'
                if sha(Path(task['input']))!=task['input_file_sha256']: raise RuntimeError('Changed tensor file')
                x=torch.load(task['input'],map_location='cpu',weights_only=True)
                if tuple(x.shape)!=(1,3,16,256,256) or x.dtype!=torch.float32 or tensor_sha(x)!=task['input_tensor_sha256']:
                    raise RuntimeError('Invalid input tensor')
                save(out/'status.json',dict(state='running',active=folder.name,completed_inputs=len(rows),total_inputs=9))
                x=x.to('cuda'); rng=torch.get_rng_state().clone(); crng=torch.cuda.get_rng_state().clone()
                torch.cuda.reset_peak_memory_stats()
                full=FullPooledSpectrum(enc,folder/'full')(x,dict(evaluation='Stored temporal-order control'))
                spec=torch.tensor(full['singular_values'],dtype=torch.float64)
                regularized=float(-.5*torch.log(spec.square()+p['regularizer']).sum())
                pr=p['projection']; torch.cuda.reset_peak_memory_stats()
                projected=ProjectedPooledSpectrum(enc,folder/'projected',pr['projection_path'],pr['projection_sha256'],64)(x,dict(evaluation='Stored temporal-order control'))
                if not torch.equal(rng,torch.get_rng_state()) or not torch.equal(crng,torch.cuda.get_rng_state()):
                    raise RuntimeError('Global RNG changed')
                row=dict(**task,exact_energy=full['energy_density'],regularized_energy=regularized,
                    projected_energy=projected['energy_density'],full_seconds=full['seconds'],projected_seconds=projected['seconds'])
                save(result,row); rows.append(row); del x; torch.cuda.empty_cache()
            pairs=[]
            for row in rows:
                if row['variant']=='original': continue
                base=next(r for r in rows if r['line_1based']==row['line_1based'] and r['variant']=='original')
                pairs.append(dict(line_1based=row['line_1based'],variant=row['variant'],
                    **{k:row[k]-base[k] for k in ['exact_energy','regularized_energy','projected_energy']}))
            save(out/'summary.json',dict(state='complete',rows=rows,control_minus_original=pairs,
                interpretation=p['interpretation'],limitations=p['limitations']))
            save(out/'status.json',dict(state='complete',completed_inputs=len(rows),total_inputs=9))
        except BaseException as exc:
            save(out/'status.json',dict(state='failed',completed_inputs=len(rows),error=repr(exc))); raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','measure']); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); globals()[args.action](args.output.resolve())
