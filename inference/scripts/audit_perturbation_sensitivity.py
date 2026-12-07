"""Bounded offline GPU0 audit on existing development videos; no new generation.

Primary: epsilon .01, four shared Gaussian RMS1 probes, seed20261127.
Checks: epsilon .005/.02, independent seed20261128, pooled eight probes,
18 matched baseline/guidance pairs, seven strength triplets, freeze/blur controls.
Never admits reserved validation prompts or chooses settings from PC outcomes.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from run_threeway_videophy import read,save,sha,stamp,verify_protocol,complete_sample

FULL=ROOT/'runs/5b-threeway-videophy-20261126'
PILOT=ROOT/'runs/5b-jepa-strength-gpu0-20261127'
RESERVED={69,73,103,126,150,173,224,341,65,100}
EPS=[.005,.01,.02]
SEEDS=[20261127,20261128]


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    samples={}; pairs=[]; strengths=[]; inputs={}; scenes={}
    for folder in [FULL,PILOT]:
        verify_protocol(folder,read(folder/'experiment.json'))
        inputs[str(folder/'experiment.json')]=sha(folder/'experiment.json')
        for summary in sorted(folder.glob('line_*/summary.json')):
            line=int(summary.parent.name.split('_')[1])
            if line in RESERVED:
                continue
            s=read(summary)
            if s['state']!='complete':continue
            inputs[str(summary)]=sha(summary)
            scene=s['scene']; scenes[line]=scene
            rows={r['variant']:r for r in s['conditions']}
            variants=['cogvideox','physical_guidance'] if folder==FULL else ['baseline','alpha_005','alpha_010','alpha_020']
            for variant in variants:
                label={'cogvideox':'baseline','physical_guidance':'alpha_010'}.get(variant,variant)
                key=f'line_{line:04d}_{label}'
                m,sample,video=complete_sample(summary.parent/variant,scene['prompt'])
                if key in samples:
                    if samples[key]['video_sha256']!=sample['sha256']:
                        raise ValueError('Conflicting repeat for same prompt/condition')
                    continue
                energy=summary.parent/'terminal_energy'/f'{variant}.json'
                e=read(energy)
                if e['video_sha256']!=sample['sha256']:raise ValueError('Energy/video mismatch')
                manifest=summary.parent/variant/'manifest.json'
                for path in [video,manifest,energy]:inputs[str(path)]=sha(path)
                samples[key]=dict(id=key,line=line,condition=label,video=str(video),video_sha256=sample['sha256'],
                    manifest=str(manifest),summary=str(summary),summary_variant=variant,exact_energy=str(energy))
            if folder==PILOT:
                for variant in ['alpha_005','alpha_010','alpha_020']:
                    strengths.append(dict(line=line,variant=variant,baseline=f'line_{line:04d}_baseline',guided=f'line_{line:04d}_{variant}'))
    for line in sorted(scenes):
        pairs.append(dict(line=line,baseline=f'line_{line:04d}_baseline',guided=f'line_{line:04d}_alpha_010'))
    if len(samples)!=50 or len(pairs)!=18 or len(strengths)!=21:
        raise RuntimeError('Expected frozen50 videos/18 prompts/7 strength scenes; inspect changed inputs')
    sources=['inference/scripts/audit_perturbation_sensitivity.py','inference/perturbation_sensitivity.py',
        'inference/scripts/diagnose_5b_pooled.py','inference/physics_guidance.py',
        'inference/reference/cogvideo_guidance.py','inference/tests/test_perturbation_sensitivity.py']
    for path in sources:inputs[str(ROOT/path)]=sha(ROOT/path)
    config=PILOT/'alpha_010.json';inputs[str(config)]=sha(config)
    checkpoint=ROOT/read(config)['world_checkpoint'];inputs[str(checkpoint)]=sha(checkpoint)
    p=dict(created_at_utc=stamp(),physical_gpu=0,scope='One bounded offline sensitivity audit; previous continuous research stays stopped.',
        samples=list(samples.values()),pairs=pairs,strength_pairs=strengths,physics_config=str(config),
        epsilons=EPS,probe_seeds=SEEDS,probes_per_seed=4,primary_epsilon=.01,primary_seed=SEEDS[0],
        formula='sum((pooled_f(x+eps*r)-pooled_f(x))^2)/sum((x+eps*r-x)^2); actual FP32 displacement',
        probes='IID Gaussian, unit RMS, identical seed/probe across all samples, amplitudes and transforms; local RNG only',
        input='FP32 normalized RGB [1,3,16,256,256]; historical full-frame AA resize and ImageNet normalization; additive noise after preprocessing, no clamping',
        controls='Each of18 baselines: first-frame freeze, spatial Gaussian blur kernel19 sigma3; diagnostics of degeneracy, not labeled physical errors',
        primary_hypothesis='Lower sensitivity should predict higher PC; primary association uses paired energy reduction versus paired PC gain.',
        primary_sample_count=18,total_input_variants=86,
        analysis='Report all epsilon/bank settings; no best-PC setting/sign selection. Primary4 and auxiliary8 probes. Existing PC/SA only; no new control PC or new video generation.',
        native_adjoint_lines=[2,32,111],input_sha256=inputs,
        limitations=['Development data only, previously inspected PC, one video seed; not independent validation.',
            'World-model encoder representation sensitivity, not predictor error or JEPA log-volume.',
            'Scorer timing excludes model load/video decode/preprocessing; not complete diffusion generation timing.',
            'Noise is isotropic in normalized RGB coordinates, not RGB pixel coordinates.',
            'Small perturbations can incur rounding/nonlinear error; amplitude/probe checks are required.'])
    save(out/'protocol.json',p)
    save(out/'status.json',dict(state='prepared',completed=0,total=86))
    print(dict(prepared=str(out),videos=50,controls=36,prompts=18),flush=True)


def measure(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    p=read(out/'protocol.json')
    for file,digest in p['input_sha256'].items():
        if sha(file)!=digest:raise RuntimeError('Frozen input changed: '+file)
    with (ROOT.parent/'.gpu0-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (out/'measurement_claim.json').open('x') as f:
            json.dump(dict(started_at_utc=stamp(),pid=os.getpid(),protocol_sha256=sha(out/'protocol.json')),f)
        import imageio.v3 as iio
        import torch
        from physics_guidance import VJEPA2Tokens
        from reference.cogvideo_guidance import PhysicsGuidanceConfig,VJEPAPhysicsGuidance
        from perturbation_sensitivity import fixed_probes,evaluate_probe
        from diagnose_5b_pooled import variants
        from jepa_spectral_guidance import tensor_sha
        torch.set_num_threads(4);torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
        if torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Need8GiB free')
        status=dict(state='loading_encoder',physical_gpu=0,completed=0,total=86,started_at_utc=stamp())
        save(out/'status.json',status);started=time.perf_counter()
        try:
            enc=VJEPA2Tokens(ROOT,read(p['physics_config']),torch.device('cuda:0'))
            enc.encoder.use_activation_checkpointing=False
            feature=lambda x:enc(x).mean((1,2)).flatten()
            ref=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cuda:0'),dtype=torch.float32,
                image_mean=enc.mean.permute(0,2,1,3,4),image_std=enc.std.permute(0,2,1,3,4))
            probes={seed:fixed_probes((1,3,16,256,256),seed,4,'cuda') for seed in SEEDS}
            rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
            save(out/'runtime.json',dict(encoder=enc.provenance,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                protocol_sha256=sha(out/'protocol.json'),tf32=False))
            measured=out/'measurements';measured.mkdir()
            warmed=False;results=[];adjoints=[]
            for sample in p['samples']:
                frames=iio.imread(sample['video'],plugin='FFMPEG')
                if frames.shape!=(49,480,720,3):raise ValueError('Wrong exported video shape')
                decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].to('cuda',torch.float32).div(127.5).sub(1)
                x=VJEPAPhysicsGuidance._preprocess(ref,decoded).permute(0,2,1,3,4).contiguous()
                del frames,decoded
                inputs=variants(x) if sample['condition']=='baseline' else {'original':x}
                for name,z in inputs.items():
                    status.update(state='measuring',sample=sample['id'],transform=name,updated_at_utc=stamp());save(out/'status.json',status)
                    if not warmed:
                        with torch.no_grad():feature(z);feature(z)
                        torch.cuda.synchronize();warmed=True
                    input_sha=tensor_sha(z)
                    exact=read(sample['exact_energy'])
                    if name=='original' and input_sha!=exact['input_sha256']:
                        raise RuntimeError('Normalized input differs from historical exact-Jacobian evaluation')
                    torch.cuda.synchronize();t=time.perf_counter()
                    with torch.no_grad():base=feature(z)
                    torch.cuda.synchronize();base_seconds=time.perf_counter()-t
                    rows=[]
                    for eps in EPS:
                        for seed in SEEDS:
                            torch.cuda.synchronize();t=time.perf_counter()
                            for i,r in enumerate(probes[seed]):
                                value=evaluate_probe(feature,z,base,r,eps)
                                rows.append(dict(epsilon=eps,seed=seed,probe=i,**value))
                            torch.cuda.synchronize();duration=time.perf_counter()-t
                            for row in rows[-4:]:row['bank_seconds']=duration
                    result=dict(id=sample['id'],line=sample['line'],condition=sample['condition'],transform=name,
                        input_sha256=input_sha,video_sha256=sample['video_sha256'],input_dimension=z.numel(),output_dimension=base.numel(),
                        base_forward_seconds=base_seconds,probes=rows,
                        exact_trace_per_input_dimension=(sum(s*s for s in exact['singular_values'])/z.numel() if name=='original' else None),
                        exact_logvolume_seconds=(exact['seconds'] if name=='original' else None),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                    save(measured/f'{sample["id"]}_{name}.json',result);results.append(result)
                    status['completed']+=1;save(out/'status.json',status)
                    print(dict(completed=status['completed'],id=sample['id'],transform=name),flush=True)
                    del base
                if sample['condition']=='baseline' and sample['line'] in p['native_adjoint_lines']:
                    # Compare scalar projections of central finite differences to exact VJPs.
                    g=torch.Generator(device='cuda').manual_seed(9981)
                    v=torch.randn(1024,device='cuda',generator=g);v=v/v.norm()
                    q=x.detach().clone().requires_grad_(True)
                    y=feature(q);grad,=torch.autograd.grad((y*v).sum(),q)
                    exact_values=[float((grad.double()*r.double()).sum()) for r in probes[SEEDS[0]]]
                    del q,y,grad
                    finite={}
                    with torch.no_grad():
                        for eps in EPS:
                            finite[str(eps)]=[float(((feature(x+eps*r).double()-feature(x-eps*r).double())*v.double()).sum()/(2*eps)) for r in probes[SEEDS[0]]]
                    adjoints.append(dict(line=sample['line'],exact_vjp_dot_probe=exact_values,central_fd_dot_output_vector=finite))
                    save(out/'native_adjoint.json',adjoints)
                del x,inputs
            if not torch.equal(rng,torch.get_rng_state()) or not torch.equal(cuda_rng,torch.cuda.get_rng_state()):
                raise RuntimeError('Global RNG changed during measurement')
            if any(q.requires_grad or q.grad is not None for q in enc.parameters()):raise RuntimeError('Encoder not frozen')
            save(out/'measurements.json',results)
            status.update(state='complete',finished_at_utc=stamp(),total_seconds=time.perf_counter()-started,
                global_rng_unchanged=True,encoder_frozen=True)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc),updated_at_utc=stamp());raise
        finally:save(out/'status.json',status)


def analyze(out):
    import numpy as np
    from scipy.stats import pearsonr,spearmanr
    p=read(out/'protocol.json')
    if read(out/'status.json')['state']!='complete':raise RuntimeError('Incomplete measurement')
    rows={(r['id'],r['transform']):r for r in read(out/'measurements.json')}
    def energy(key,eps=.01,seeds=SEEDS[:1],transform='original'):
        return float(np.mean([r['energy'] for r in rows[key,transform]['probes'] if r['epsilon']==eps and r['seed'] in seeds]))
    def corr(x,y):
        return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic))
    scores={}
    for s in p['samples']:
        if sha(s['summary'])!=p['input_sha256'][s['summary']]:raise RuntimeError('Score input changed')
        scores[s['id']]=next(r for r in read(s['summary'])['conditions'] if r['variant']==s['summary_variant'])
    analyses=[];pairrows=[]
    for eps in EPS:
        for seeds in [SEEDS[:1],SEEDS[1:],SEEDS]:
            pairs=[]
            for pair in p['pairs']:
                a,b=pair['baseline'],pair['guided']
                pairs.append(dict(line=pair['line'],energy_baseline=energy(a,eps,seeds),energy_guided=energy(b,eps,seeds),
                    energy_reduction=energy(a,eps,seeds)-energy(b,eps,seeds),delta_pc=scores[b]['pc']-scores[a]['pc'],
                    delta_sa=scores[b]['sa']-scores[a]['sa']))
            e=[r['energy_reduction'] for r in pairs];pc=[r['delta_pc'] for r in pairs]
            controls=[]
            for transform in ['freeze_first','blur_sigma3']:
                ratios=[energy(pair['baseline'],eps,seeds,transform)/energy(pair['baseline'],eps,seeds) for pair in p['pairs']]
                controls.append(dict(transform=transform,count=len(ratios),lower_energy_count=sum(v<1 for v in ratios),
                    median_ratio=float(np.median(ratios)),minimum_ratio=min(ratios),maximum_ratio=max(ratios),ratios_by_line=dict(zip([str(v['line']) for v in p['pairs']],ratios))))
            analyses.append(dict(epsilon=eps,seeds=seeds,n_pairs=18,energy_reduction_vs_pc_gain=corr(e,pc),controls=controls))
            if eps==.01 and seeds==SEEDS[:1]:pairrows=pairs
    keys=[s['id'] for s in p['samples']]
    stability=[]
    for eps in EPS:
        a=[energy(k,eps,SEEDS[:1]) for k in keys];b=[energy(k,eps,SEEDS[1:]) for k in keys]
        da=[energy(r['baseline'],eps,SEEDS[:1])-energy(r['guided'],eps,SEEDS[:1]) for r in p['pairs']]
        db=[energy(r['baseline'],eps,SEEDS[1:])-energy(r['guided'],eps,SEEDS[1:]) for r in p['pairs']]
        stability.append(dict(epsilon=eps,between_banks_energy_ranking=corr(a,b),paired_delta_sign_agreement=sum(np.sign(x)==np.sign(y) for x,y in zip(da,db)),
            pairs=18,median_bank_relative_difference=float(np.median(np.abs(np.array(a)-b)/((np.array(a)+b)/2)))))
    amplitude=[dict(epsilon=eps,versus_primary=corr([energy(k) for k in keys],[energy(k,eps) for k in keys])) for eps in EPS]
    original=[rows[k,'original'] for k in keys]
    timing=[r['base_forward_seconds']+next(v['bank_seconds'] for v in r['probes'] if v['seed']==SEEDS[0] and v['epsilon']==.01) for r in original]
    exact=[r['exact_trace_per_input_dimension'] for r in original]
    estimate=[energy(k) for k in keys]
    adjoints=[]
    for r in read(out/'native_adjoint.json'):
        exact_v=np.array(r['exact_vjp_dot_probe'])
        adjoints.append(dict(line=r['line'],relative_l2_errors={eps:float(np.linalg.norm(np.array(v)-exact_v)/np.linalg.norm(exact_v)) for eps,v in r['central_fd_dot_output_vector'].items()}))
    strength_results=[]
    for v in ['alpha_005','alpha_010','alpha_020']:
        sub=[r for r in p['strength_pairs'] if r['variant']==v]
        strength_results.append(dict(variant=v,n=7,correlation=corr([energy(r['baseline'])-energy(r['guided']) for r in sub],
            [scores[r['guided']]['pc']-scores[r['baseline']]['pc'] for r in sub])))
    summary=dict(created_at_utc=stamp(),protocol_sha256=sha(out/'protocol.json'),state='complete',primary=next(r for r in analyses if r['epsilon']==.01 and r['seeds']==SEEDS[:1]),
        all_prespecified_settings=analyses,probe_stability=stability,amplitude_stability=amplitude,primary_pairs=pairrows,
        primary_strength_subsets=strength_results,native_adjoint=adjoints,
        exact_trace_comparison=dict(correlation=corr(exact,estimate),median_absolute_relative_error=float(np.median(np.abs(np.array(estimate)-exact)/exact))),
        timing=dict(videos=50,mean_k4_score_seconds=float(np.mean(timing)),median_k4_score_seconds=float(np.median(timing)),
            mean_historical_full_logvolume_seconds=float(np.mean([r['exact_logvolume_seconds'] for r in original])),
            note='Scorer-only warm timing; includes five forwards and perturbation arithmetic, excludes model load/decode/preprocess; historical timing is noncontemporaneous and scores different objectives.'),
        limitations=p['limitations'],decision='Offline diagnosis only; no new guidance run or automatic parameter/sign selection.')
    save(out/'summary.json',summary)
    print(json.dumps(dict(primary=summary['primary'],probe_stability=stability,amplitude_stability=amplitude,native_adjoint=adjoints,timing=summary['timing'],exact_trace_comparison=summary['exact_trace_comparison']),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','measure','analyze'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();globals()[args.action](args.output.resolve())
