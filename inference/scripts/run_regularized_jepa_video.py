"""Explicit separate entrypoint for exact-fixed-gain and regularized guidance."""
import hashlib
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from regularized_jepa_guidance import RegularizedCleanJEPAGuidance


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0', '3'):
        raise RuntimeError('Use exactly one authorized physical GPU: CUDA_VISIBLE_DEVICES=0 or3')
    jepa_spectral_guidance.JEPASpectralGuidance = RegularizedCleanJEPAGuidance
    native_write = baseline.write_json

    def write(path, manifest):
        if 'physics' in manifest:
            physics = manifest['physics']; config = physics['config']
            regularizer = config['spectral_regularizer']
            manifest['method'] = 'jepa-clean-fixed-gain' if regularizer == 0 else 'jepa-regularized-clean'
            manifest['physical_gpu'] = int(os.environ['CUDA_VISIBLE_DEVICES'])
            manifest['regularized_sources'] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in [
                'inference/regularized_jepa_guidance.py', 'inference/clean_jepa_guidance.py',
                'inference/scripts/run_regularized_jepa_video.py', 'inference/scripts/audit_spectral_regularization.py']}
            physics.update(method_family='Regularized spectral surrogate, or exact energy with fixed mean-log-gain control',
                energy='-0.5 * sum(log(sigma_i^2 + lambda)); complete non-null spectrum, lambda0 recovers exact energy',
                spectral_regularizer=regularizer, minimum_mean_log_gain=config['minimum_mean_log_gain'],
                acceptance='(E_nominal-E_candidate)/1023 > minimum_mean_log_gain; legacy minimum_relative_energy_decrease is unused',
                latent_update='Select current noisy latent by lower next-step clean-estimate energy; preserve native DPM history and RNG',
                rollout_scheduler=None, rollout_state=None, rollout_steps=0,
                evaluation_timestep='Callback is post-step; estimate clean at timesteps[index+1]',
                verification='Selected clean prediction must exactly match next main DPM clean prediction',
                latent_gradient='Not computed; derivative-free candidate comparison',
                adaptation='Native next-timestep CFG; full-frame resize; frozen FP32 encoder',
                use_dynamic_cfg=manifest['config']['use_dynamic_cfg'], final_energy_guaranteed_decrease=False,
                original_jepa_score_record='exact_spectral_energy/', objective_record='spectral_energy/',
                runtime_saving_claim=False, physics_improvement_established=False)
        native_write(path, manifest)

    baseline.write_json = write
    baseline.main()
