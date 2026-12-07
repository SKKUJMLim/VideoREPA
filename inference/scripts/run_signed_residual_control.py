"""Separate signed-residual control entrypoint; no physical energy calls."""
import hashlib
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from signed_residual_control import SignedResidualControl


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','3'):
        raise RuntimeError('Use exactly one authorized GPU0 or3')
    jepa_spectral_guidance.JEPASpectralGuidance=SignedResidualControl
    native_write=baseline.write_json
    def write(path,manifest):
        if 'physics' in manifest:
            physics=manifest['physics'];config=physics['config']
            manifest['method']='fixed-signed-residual-control'
            manifest['physical_gpu']=int(os.environ['CUDA_VISIBLE_DEVICES'])
            manifest['control_sources']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [
                'inference/signed_residual_control.py','inference/scripts/run_signed_residual_control.py','inference/clean_jepa_guidance.py']}
            physics.update(method_family='Predetermined signed residual control, without physical energy',
                energy=None,encoder_derivatives='None; frozen encoder loaded by shared harness but never called',
                fixed_proposal_sign=config['fixed_proposal_sign'],
                latent_update='Fixed signed normalized epsilon-CFG-residual noisy-latent correction at every scheduled point',
                acceptance='No energy or PC selection',latent_gradient='Not computed',
                rollout_scheduler=None,rollout_state=None,rollout_steps=0,
                auxiliary_denoiser_calls_per_update=1,
                verification='One clean estimate to check exact next-native-DPM prediction; no candidate comparison',
                use_dynamic_cfg=manifest['config']['use_dynamic_cfg'],
                cfg_scale_equivalence_claim=False,physics_improvement_established=False)
        native_write(path,manifest)
    baseline.write_json=write
    baseline.main()
