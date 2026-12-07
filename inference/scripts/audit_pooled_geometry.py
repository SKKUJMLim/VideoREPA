"""CPU-only geometry diagnostic for the pooled representation used by guidance.

This is not a Gaussianity test or a new physical reward. Six videos cannot
identify a 1024-dimensional density. Fixed affine reparameterizations of the
same full-rank image subspace should change exact log-volume by a constant.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from physics_guidance import VJEPA2Tokens
from reference.cogvideo_guidance import PhysicsGuidanceConfig,VJEPAPhysicsGuidance
from diagnose_5b_pooled import variants
from study_jepa_spectrum import null_complement
from run_threeway_videophy import read,save,sha,stamp


def main(out):
    import imageio.v3 as iio
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only audit; hide all CUDA devices')
    torch.set_num_threads(4);out.mkdir(parents=True,exist_ok=False)
    cfg=read(ROOT/'runs/5b-threeway-videophy-20261126/physics_config.json')
    source=ROOT/'runs/5b-jepa-spectrum-20261125'
    records=[read(source/f'scene_{i:02d}_original.json') for i in range(1,7)]
    save(out/'protocol.json',dict(created_at_utc=stamp(),device='cpu',source_sha256=sha(__file__),
        original_spectra={str(source/f'scene_{i:02d}_original.json'):sha(source/f'scene_{i:02d}_original.json') for i in range(1,7)},
        config=cfg,scope='Representation geometry and fixed output-affine reparameterization audit; no PC fitting, no new generation, no Gaussianity claim'))
    encoder=VJEPA2Tokens(ROOT,cfg,torch.device('cpu'));encoder.encoder.use_activation_checkpointing=False
    ref=SimpleNamespace(config=PhysicsGuidanceConfig(num_frames=16),crop_size=(256,256),device=torch.device('cpu'),dtype=torch.float32,
        image_mean=encoder.mean.permute(0,2,1,3,4),image_std=encoder.std.permute(0,2,1,3,4))
    gamma=encoder.encoder.norm.weight.detach().double();beta=encoder.encoder.norm.bias.detach().double()
    if float(gamma.abs().min())<=0:raise ValueError('Noninvertible LayerNorm affine weight')
    d=len(gamma); normal=gamma.reciprocal();normal/=normal.norm();q=null_complement(torch.ones_like(normal))
    predicted_offset=float(-gamma.abs().log().sum()+.5*np.log(d)-gamma.reciprocal().norm().log())
    rows=[];features={};affine=[]
    with torch.inference_mode():
        for record in records:
            video=Path(record['video']);assert sha(video)==record['video_sha256']
            frames=iio.imread(video,plugin='FFMPEG');assert frames.shape==(49,480,720,3)
            decoded=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].float()/127.5-1
            normalized=VJEPAPhysicsGuidance._preprocess(ref,decoded).permute(0,2,1,3,4).contiguous()
            selected=variants(normalized) if record['scene'] in [1,6] else {'original':normalized}
            for variant,x in selected.items():
                started=time.perf_counter();tokens=encoder(x).double();pooled=tokens.mean((1,2)).flatten()
                deaffine=(tokens-beta)/gamma;mean=deaffine.mean((1,2)).flatten()
                token_norms=deaffine.norm(dim=-1)
                row=dict(scene=record['scene'],source_line=record['source_line'],variant=variant,video=str(video),video_sha256=record['video_sha256'],
                    pooled_norm=float(pooled.norm()),deaffine_pooled_norm=float(mean.norm()),
                    mean_deaffine_token_norm=float(token_norms.mean()),std_deaffine_token_norm=float(token_norms.std()),
                    pooled_to_token_norm_ratio=float(mean.norm()/token_norms.mean()),
                    pooled_zero_sum_relative_residual=float(mean.sum().abs()/(mean.norm()*np.sqrt(d))),
                    encoder_seconds=time.perf_counter()-started)
                rows.append(row);features[f'scene_{record["scene"]:02d}_{variant}']=pooled.numpy()
                save(out/'partial.json',dict(rows=rows));print(json.dumps(row),flush=True)
                gram_path=source/f'scene_{record["scene"]:02d}_{variant}_gram.npz'
                with np.load(gram_path) as stored:g=torch.from_numpy(stored['gram'].copy())
                changed=g/gamma[:,None]/gamma[None,:];restricted=q.T@changed@q;restricted=(restricted+restricted.T)/2
                values=torch.linalg.eigvalsh(restricted)
                if float(values[0])<=0:raise FloatingPointError('Unresolved de-affined Gram')
                raw=read(source/f'scene_{record["scene"]:02d}_{variant}.json')
                offset=float(.5*values.log().sum())-raw['score_nonnull']
                affine.append(dict(scene=record['scene'],variant=variant,measured_offset=offset,predicted_offset=predicted_offset,error=offset-predicted_offset))
                del tokens,deaffine,pooled,mean,g,changed,restricted,values
    original_rows=[r for r in rows if r['variant']=='original']
    radii=np.array([r['deaffine_pooled_norm'] for r in original_rows])
    np.savez_compressed(out/'pooled_embeddings.npz',**features)
    save(out/'summary.json',dict(state='complete',rows=rows,output_affine_checks=affine,
        max_affine_identity_error=max(abs(r['error']) for r in affine),
        original_pooled_radius_min=float(radii.min()),original_pooled_radius_max=float(radii.max()),
        original_pooled_radius_cv=float(radii.std()/radii.mean()),
        interpretation=['Token LayerNorm normalization does not force their pooled mean to have the same radius.',
            'These six videos do not establish or refute an appropriately centered/whitened high-dimensional Gaussian distribution.',
            'A fixed invertible output-affine transform preserves full-spectrum candidate ranking when the Jacobian image subspace has fixed full rank; it adds a constant log-volume offset.',
            'Regularized energy is coordinate-dependent unless its reference metric transforms as well.',
            'No physical improvement, new PC result, or cheap-Jacobian method is demonstrated by this audit.']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
