"""Separate entrypoint for a fixed projected pooled Jacobian energy."""
import hashlib
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from projected_jepa_guidance import ProjectedCleanJEPAGuidance


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0', '3'):
        raise RuntimeError('Use exactly one authorized GPU: CUDA_VISIBLE_DEVICES=0 or3')
    jepa_spectral_guidance.JEPASpectralGuidance = ProjectedCleanJEPAGuidance
    native_write = baseline.write_json

    def write(path, manifest):
        if 'physics' in manifest:
            physics = manifest['physics']; config = physics['config']
            manifest['method'] = 'jepa-fixed-projected-clean'
            manifest['physical_gpu'] = int(os.environ['CUDA_VISIBLE_DEVICES'])
            manifest['projected_sources'] = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [
                'inference/projected_jepa_guidance.py', 'inference/clean_jepa_guidance.py',
                'inference/scripts/run_projected_jepa_video.py', 'inference/scripts/audit_projected_logvolume.py']}
            physics.update(method_family='Fixed projected pooled Jacobian log-volume',
                energy='-sum(log sigma(D_x[W.T pooled_encoder(x)])); singular floor1e-6',
                projection_rank=config['projection_rank'], projection_path=config['projection_path'],
                projection_sha256=config['projection_sha256'], full_score_estimate=False,
                minimum_mean_log_gain=config['minimum_mean_log_gain'],
                acceptance='(E_nominal-E_candidate)/rank > minimum_mean_log_gain; legacy relative threshold unused',
                latent_update='Select noisy latent by lower next-step clean-estimate projected energy',
                rollout_scheduler=None, rollout_state=None, rollout_steps=0,
                evaluation_timestep='Post-step callback; clean estimate at timesteps[index+1]',
                verification='Selected clean prediction must exactly match next main DPM clean prediction',
                latent_gradient='Not computed; derivative-free candidate comparison',
                adaptation='Native next-timestep CFG; full-frame resize; frozen FP32 pooled encoder',
                use_dynamic_cfg=manifest['config']['use_dynamic_cfg'], final_energy_guaranteed_decrease=False,
                runtime_saving_claim=False, physics_improvement_established=False)
        native_write(path, manifest)

    baseline.write_json = write
    baseline.main()
