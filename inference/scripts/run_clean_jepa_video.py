"""Run the clean-estimate variant through the unchanged baseline runner."""
import hashlib
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from clean_jepa_guidance import CleanJEPAGuidance

if __name__ == '__main__':
    jepa_spectral_guidance.JEPASpectralGuidance = CleanJEPAGuidance
    native_write = baseline.write_json
    def write(path, manifest):
        if 'physics' in manifest and manifest.get('method') in ('jepa-spectral', 'jepa-clean'):
            manifest['method'] = 'jepa-clean'
            manifest['clean_wrapper_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            manifest['physics'].update(
                method_family='Full pooled JEPA-SCORE; bidirectional noisy-latent proposals evaluated via one-call clean estimates',
                clean_source_sha256=hashlib.sha256((ROOT/'inference/clean_jepa_guidance.py').read_bytes()).hexdigest(),
                latent_update='Select current noisy latent by lower clean-estimate energy; continue original DPM history and RNG',
                rollout_scheduler=None, rollout_state=None, rollout_steps=0,
                evaluation_timestep='Callback is post-step; estimate clean at timesteps[index+1]',
                verification='Selected clean prediction must exactly match next main DPM clean prediction',
                latent_gradient='Not computed; derivative-free candidate comparison',
                adaptation='Native next-timestep CFG (dynamic or constant); full-frame resize; frozen FP32 encoder',
                use_dynamic_cfg=manifest['config']['use_dynamic_cfg'],
                dynamic_cfg_schedule='Installed CogVideoX pipeline formula using training timestep, not loop index',
                final_energy_guaranteed_decrease=False)
        native_write(path, manifest)
    baseline.write_json = write
    baseline.main()
