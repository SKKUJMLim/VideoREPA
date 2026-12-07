"""Inject a recorded optimizer variant into the unchanged generation runner."""
import hashlib
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
import cogvideox_baseline as baseline
import jepa_spectral_guidance
from refined_jepa_guidance import RefinedJEPAGuidance

if __name__=='__main__':
    jepa_spectral_guidance.JEPASpectralGuidance=RefinedJEPAGuidance
    native_write=baseline.write_json
    def write(path,manifest):
        if 'physics' in manifest and manifest.get('method') in ('jepa-spectral','jepa-spectral-refined'):
            manifest['method']='jepa-spectral-refined'
            manifest['refinement_wrapper_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            manifest['physics'].update(
                method_family='Full JEPA spectral energy with historical quadratic step proposals and backtracking',
                refinement_source_sha256=hashlib.sha256((ROOT/'inference/refined_jepa_guidance.py').read_bytes()).hexdigest(),
                latent_update='Try the proposed small signed CFG-residual step, halve on rejection; accept only actual full-energy decrease',
                latent_gradient='Not computed; derivative-free safeguarded refinement')
        native_write(path,manifest)
    baseline.write_json=write
    baseline.main()
