"""Frozen full342 generation, then332 evaluation; resumable with source/video integrity checks."""
import argparse
import csv
import fcntl
import importlib.metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from run_threeway_videophy import ROOT,PYTHON,read,save,sha,stamp,complete_sample,archive_partial

RESERVED=[65,69,73,100,103,126,150,173,224,341]


def prepare(out):
    assert not (out/'experiment.json').exists()
    assert read(out/'validation/unit_validation.json')['state']=='passed'
    for f,h in read(out/'validation/unit_validation.json')['source_hashes'].items():assert sha(ROOT/f)==h
    for name in ['scorer','scheduler','latent']:
        assert read(out/'validation'/f'{name}_validation.json')['state']=='passed'
    assert read(out/'validation/vae_checkpoint_validation.json')['state']=='passed'
    assert read(out/'validation/vae_checkpoint_validation.json')['source_sha256']==sha(ROOT/'inference/st_jepa_guidance.py')
    for name in ['scorer','latent']:
        for f,h in read(out/'validation'/f'{name}_validation.json')['source_hashes'].items():assert sha(ROOT/f)==h
    old=ROOT/'runs/5b-videophy-pair-gpu3-20261127';scenes=sorted(read(old/'experiment.json')['scenes'],key=lambda s:s['line_1based'])
    assert len(scenes)==342 and {s['line_1based'] for s in scenes}==set(range(1,345))-{135,322}
    config=read(ROOT/'runs/5b-perturbation-frequency-after-dataset-20261127/baseline_config.json')
    config['prompt_protocol']='custom_prompt_exact'
    for k,v in dict(height=480,width=720,num_frames=49,num_inference_steps=50,guidance_scale=6.,use_dynamic_cfg=True,fps=8,seeds=[42],dtype='bfloat16',scheduler='dpm').items():assert config[k]==v,k
    historical=ROOT/'runs/5b-guide5-full-evaluation-20261203/scores_332_threeway.csv'
    rows=list(csv.DictReader(historical.open()));assert len(rows)==996
    eval_lines={int(r['line']) for r in rows};assert eval_lines=={s['line_1based'] for s in scenes}-set(RESERVED)
    files=['inference/st_jepa_score.py','inference/st_jepa_guidance.py','inference/physics_guidance.py',
        'inference/jepa_spectral_guidance.py','inference/tests/test_st_jepa_score.py',
        'inference/scripts/validate_st_jepa_native.py','inference/scripts/run_st_jepa_video.py',
        'inference/scripts/run_st_jepa_full.py','inference/scripts/score_st_jepa_full.py',
        'inference/scripts/evaluate_st_jepa_pc.py','inference/scripts/analyze_st_jepa_full.py',
        'inference/scripts/render_st_jepa_full.py','inference/scripts/run_threeway_videophy.py',
        'inference/scripts/audit_st_jepa_precision.py','inference/scripts/analyze_joint_model_guidance.py',
        'inference/scripts/check_st_vae_inner.py',
        'inference/perturbation_sensitivity.py','inference/scripts/evaluate_videocon_pc.py',
        'runs/5b-perturbation-frequency-after-dataset-20261127/guide5.json',
        'inference/videophy_detailed.txt','inference/videophy.txt',
        'finetune/diffusers/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py',
        'finetune/diffusers/src/diffusers/schedulers/scheduling_dpm_cogvideox.py']
    files += [str(p.relative_to(ROOT)) for p in (ROOT/'ckpt/vjepa2-source/src').rglob('*.py')]
    files += [str(p.relative_to(ROOT)) for p in (ROOT/'finetune/diffusers/src/diffusers/models').rglob('*cogvideo*.py')]
    physics=dict(version='normalized-st-jepa-score-v1',motivation='Physically plausible videos may align with the pretrained spatiotemporal manifold; extract an implicit density proxy without training data. Neither exact density nor full spectrum recovery is claimed.',
        feature='Spatial mean, temporal concatenation divided by sqrt(Tprime); whole-input derivatives',
        energy='-logdet(Q.T Q + epsilon I)/(2K)',k=8,probe_seed=20261203,independent_evaluation_probe_seed=20261204,
        perturbation_rms=.01,delta='.01*sqrt(input_numel)',epsilon=1e-6,probe_norm='unit L2; fixed CPU Gaussian RNG, same across clips/steps/GPUs',
        steps=[25,30,35,40,45],timing='Before native DPM update at given zero-based step',strength=.01,gradient_eta=1e-8,
        encoder_dtype='float32',guidance_vae_dtype='float32 restored to bfloat16 for baseline operations',gram_dtype='float64',
        memory_strategy='Exact custom VJP per causal decoder chunk with native per-resnet recomputation, CPU cache boundaries and unpinned CPU saved activations during branch backward; encoder weights offloaded during VAE backward; shared host-memory lock across GPUs',
        timing_note='VAE backward timer includes shared-memory-lock waiting; peak memory is cumulative process peak',
        gradient='Cholesky solve dE/dQ=-Q A^-1/K; sequential branch recomputation; accumulate input gradient then VAE backward',
        scheduler='Native DPM sample-prediction branch on private config copy; exact corrected clean returned as multistep history',
        spectrum='Eigenvalues, normalized distribution, trace, condition, epsilon ratio; logdet split Klog(s)+logdet(G/s+epsilon/s I); explicit s=0 handling',
        before_after='Every update, even if energy increases; no rejection, line search or magnitude adaptation',
        predictor=False,rollout=False,frame_shuffle=False,reference_video=False,additional_energy=False)
    p=dict(version=physics['version'],created_at_utc=stamp(),scenes=scenes,generation=config,physics=physics,
        reserved_validation_lines=RESERVED,excluded_lines=[135,322],eval_lines=sorted(eval_lines),total_videos=342,evaluation_videos=332,
        source_hashes={f:sha(ROOT/f) for f in files},checkpoint_sha256=sha(ROOT/'ckpt/vjepa2-vitl.pt'),
        runtime_versions={n:importlib.metadata.version(n) for n in ['torch','diffusers','transformers','accelerate','numpy','decord','imageio']},
        source_dataset=str(old),historical_scores=str(historical),historical_scores_sha256=sha(historical),historical_rows=rows,
        analysis_protocol=dict(pc_revision='2b908dfc044350a1441efc785235c0dc110f14e1'),
        validation={n:read(out/'validation'/f'{n}_validation.json') for n in ['unit','scorer','scheduler','latent','vae_checkpoint']},
        physical_gpus=[0,3],minimum_free_gpu_mib=23500,intphys_gate=False,performance_pilot=False,automatic_method_changes=False,
        final_energy='All4 methods on332 nonreserved prompts: ST seeds20261203/20261204, global log-volume seed20261203, original perturbation sensitivity seed20261127; no holdout scoring.',
        evaluation='PC/SA new method plus repeated baseline controls; reuse historical3methods. Prompt paired bootstrap; no VideoPhy AUROC; scorer ablation does not identify causal component contribution.',
        qualitative='332 fourway playable comparisons plus7-frame sheets; actual motion review must be documented separately, never inferred from scores.')
    save(out/'experiment.json',p)
    for f in files:
        dst=out/'source_snapshot'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    save(out/'status.json',dict(state='prepared',total_videos=342,completed_videos=0))


def verify(out):
    p=read(out/'experiment.json')
    for f,h in p['source_hashes'].items():assert sha(ROOT/f)==h,f
    assert sha(p['historical_scores'])==p['historical_scores_sha256']
    return p


def validate(out,scene,p):
    result=complete_sample(out/f'line_{scene["line_1based"]:04d}'/'st_jepa',scene['prompt'])
    if result:
        m,s,v=result;assert m['protocol_sha256']==sha(out/'experiment.json') and m['config']==p['generation'] and m['physics']==p['physics']
        assert m['method']=='st-jepa-score-normalized-v1' and s['num_frames']==49 and s['guidance_steps']==5
        trace=read(v.parent/'guidance_summary.json');assert trace['native_corrected_history_verified']
        assert [r['step_index'] for r in trace['updates']]==[25,30,35,40,45]
    return result


def worker(out,shard):
    gpu=[0,3][shard];assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    p=verify(out);scenes=p['scenes'][shard::2];status=dict(state='running',completed=0,total=len(scenes),physical_gpu=gpu)
    statusfile=out/f'generation_gpu{gpu}.json'
    with (ROOT.parent/f'.gpu{gpu}-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            for scene in scenes:
                p=verify(out);line=scene['line_1based'];folder=out/f'line_{line:04d}';folder.mkdir(exist_ok=True)
                status.update(active_line=line,updated_at_utc=stamp());save(statusfile,status)
                if validate(out,scene,p) is None:
                    while True:
                        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        if free>=23500:break
                        status.update(state='waiting_for_gpu_memory',free_mib=free);save(statusfile,status);time.sleep(20)
                    status.update(state='running');save(statusfile,status)
                    archive_partial(folder/'st_jepa')
                    with (folder/'generation.log').open('a') as log:
                        subprocess.run([str(PYTHON),'-u',str(ROOT/'inference/scripts/run_st_jepa_video.py'),'--batch',str(out),'--line',str(line)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                assert validate(out,scene,p)
                status['completed']+=1;save(statusfile,status)
            status.update(state='complete',finished_at_utc=stamp())
        except BaseException as e:status.update(state='failed',error=repr(e));raise
        finally:save(statusfile,status)


def launch_pair(out,script,action=None):
    workers=[];streams=[]
    try:
        for shard,gpu in enumerate([0,3]):
            log=(out/f'{Path(script).stem}_gpu{gpu}.log').open('a');streams.append(log)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            cmd=[str(PYTHON),'-u',str(ROOT/'inference/scripts'/script)]
            if action:cmd.append(action)
            cmd+=['--output',str(out),'--shard',str(shard)]
            workers.append(subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        while any(w.poll() is None for w in workers):
            if any(w.poll() not in [None,0] for w in workers):raise RuntimeError('Owned worker failed; inspect stage logs')
            if script=='run_st_jepa_full.py':
                states=[read(out/f'generation_gpu{g}.json') for g in [0,3] if (out/f'generation_gpu{g}.json').exists()]
                save(out/'status.json',dict(state='running',phase='generation',total_videos=342,completed_videos=sum(s['completed'] for s in states),workers=states,updated_at_utc=stamp()))
            time.sleep(5)
        assert all(w.returncode==0 for w in workers)
    except BaseException:
        for w in workers:
            if w.poll() is None:os.killpg(w.pid,signal.SIGTERM);w.wait()
        raise
    finally:
        for log in streams:log.close()


def run(out):
    with (out/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify(out);save(out/'status.json',dict(state='running',phase='generation',total_videos=342))
            launch_pair(out,'run_st_jepa_full.py','worker')
            save(out/'status.json',dict(state='running',phase='terminal_energy',completed_videos=342,total_videos=342))
            launch_pair(out,'score_st_jepa_full.py')
            save(out/'status.json',dict(state='running',phase='pc_sa',completed_videos=342))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',OMP_NUM_THREADS='4')
            with (out/'pc_sa.log').open('a') as log:
                subprocess.run([str(ROOT/'T2V_videocon/bin/python'),'-u',str(ROOT/'inference/scripts/evaluate_st_jepa_pc.py'),'--output',str(out)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([str(PYTHON),str(ROOT/'inference/scripts/analyze_st_jepa_full.py'),'--output',str(out)],check=True,cwd=ROOT)
            save(out/'status.json',dict(state='running',phase='qualitative_artifacts',completed_videos=342))
            subprocess.run([str(PYTHON),str(ROOT/'inference/scripts/render_st_jepa_full.py'),'--output',str(out)],check=True,cwd=ROOT)
            save(out/'status.json',dict(state='quantitative_complete_motion_review_pending',completed_videos=342,evaluated_prompts=332,finished_at_utc=stamp()))
        except BaseException as e:save(out/'status.json',dict(state='failed',error=repr(e),updated_at_utc=stamp()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','worker']);p.add_argument('--output',type=Path,required=True);p.add_argument('--shard',type=int,choices=[0,1]);a=p.parse_args()
    if a.action=='worker':worker(a.output.resolve(),a.shard)
    else:globals()[a.action](a.output.resolve())
