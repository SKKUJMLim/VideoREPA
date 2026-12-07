"""Explicit perturbation-sensitivity wrapper; never labels it as JEPA-SCORE."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from perturbation_clean_guidance import PerturbationCleanGuidance
from run_threeway_videophy import sha


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','3'):raise RuntimeError('Authorized GPU0/3 only')
    jepa_spectral_guidance.JEPASpectralGuidance=PerturbationCleanGuidance
    original_write=baseline.write_json
    def write(path,m):
        if 'physics' in m:
            m['method']='perturbation-clean';m['physical_gpu']=int(os.environ['CUDA_VISIBLE_DEVICES'])
            m['perturbation_sources']={f:sha(ROOT/f) for f in ['inference/perturbation_clean_guidance.py',
                'inference/perturbation_sensitivity.py','inference/scripts/run_perturbation_guidance_video.py']}
            physics=m['physics'];physics.pop('spectral_source_sha256',None)
            physics.update(energy='mean_k ||pooled_f(x+eps*r_k)-pooled_f(x)||^2 / ||eps*r_k||^2, actual FP32 input displacement',
                method_family='Finite perturbation sensitivity; not JEPA log-volume',encoder_derivatives='None; frozen FP32 forward-only encoder',
                latent_update='Both signs of CFG-residual proposal at fixed relative latent RMS; retain nominal unless relative energy margin passed',
                rollout_scheduler=None,rollout_state=None,rollout_steps=0,
                adaptation='Native DPM, DynamicCFG and full-frame normalized preprocessing',
                evaluation_timestep='Next-timestep clean prediction except last callback, which directly decodes final latent',
                verification='Next main clean prediction must match selected estimate exactly; terminal callback verifies returned selected latent',
                initial_zero_snr='Use normalized v-CFG residual as continuous normalized epsilon-residual direction at alpha=0; explicitly logged',
                final_energy_guaranteed_decrease=False,acceptance_is_physics_validation=False)
        original_write(path,m)
    baseline.write_json=write
    baseline.main()
