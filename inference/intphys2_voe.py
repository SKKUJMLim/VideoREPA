"""Frozen V-JEPA2-L sensitivity and masked prediction evaluation adapters."""
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inference/scripts'))
from run_threeway_videophy import read,sha
from physics_guidance import VJEPA2Tokens
from perturbation_sensitivity import fixed_probes,evaluate_probe
from jepa_spectral_guidance import tensor_sha


def temporal_masks(context_frames,frames=16,side=256,device='cpu',batch=1):
    assert 0<context_frames<frames and context_frames%2==0 and side%16==0
    spatial=(side//16)**2;boundary=context_frames//2*spatial;count=frames//2*spatial
    return (torch.arange(boundary,device=device)[None].expand(batch,-1),
            torch.arange(boundary,count,device=device)[None].expand(batch,-1))


def normalize_frames(frames,device):
    """Full-frame AA256 resize and ImageNet normalization, matched to guidance."""
    x=torch.from_numpy(frames.copy()).permute(0,3,1,2).to(device,torch.float32)/127.5-1
    x=x.add(1).div(2).clamp(0,1)
    x=F.interpolate(x,size=(256,256),mode='bilinear',align_corners=False,antialias=True)
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return ((x-mean)/std).permute(1,0,2,3)[None].contiguous()


class Models:
    def __init__(self,device,predict=False):
        self.device=device
        config=read(ROOT/'runs/5b-perturbation-frequency-after-dataset-20261127/guide5.json')
        self.tokens=VJEPA2Tokens(ROOT,config,device);self.target=self.tokens.encoder
        self.target.use_activation_checkpointing=False
        self.probes=None
        if predict:
            from src.models.vision_transformer import vit_large
            from src.models.predictor import vit_predictor
            self.encoder=vit_large(img_size=(256,256),num_frames=64,tubelet_size=2,use_sdpa=True,use_SiLU=False,wide_SiLU=True,uniform_power=False,use_rope=True)
            self.predictor=vit_predictor(img_size=(256,256),patch_size=16,num_frames=64,tubelet_size=2,embed_dim=1024,predictor_embed_dim=384,depth=12,num_heads=12,use_mask_tokens=True,num_mask_tokens=10,use_rope=True,uniform_power=False,use_sdpa=True,use_silu=False,wide_silu=True)
            state=torch.load(ROOT/config['world_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
            self.loads={}
            for key,model in [('encoder',self.encoder),('predictor',self.predictor)]:
                weights={k.removeprefix('module.').removeprefix('backbone.'):v for k,v in state[key].items()}
                removed=[]
                for k in ['pos_embed','predictor_pos_embed']:
                    if k in weights and k not in model.state_dict():removed.append(k);del weights[k]
                model.load_state_dict(weights,strict=True);model.eval().requires_grad_(False).to(device,torch.float32)
                self.loads[key]=dict(strict=True,removed_unused_rope_positional_keys=removed,keys=len(weights))

    @torch.inference_mode()
    def sensitivity(self,x):
        if self.probes is None:self.probes=fixed_probes(tuple(x.shape),20261127,4,x.device)
        f=lambda v:self.tokens(v).mean((1,2)).flatten()
        base=f(x);values=[evaluate_probe(f,x,base,r,.01) for r in self.probes]
        return dict(energy=sum(v['energy'] for v in values)/4,probe_energies=[v['energy'] for v in values],input_sha256=tensor_sha(x))

    @torch.inference_mode()
    def prediction(self,x,context=8,bf16=True,return_parts=False):
        mx,my=temporal_masks(context,frames=x.shape[2],side=x.shape[-1],device=x.device,batch=x.shape[0])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
            # Only visible tokens enter online encoder attention. Target pixels
            # never enter predictor; target features are solely used for loss.
            ctxt=self.encoder(x,masks=mx)
            pred=self.predictor(ctxt,masks_x=mx,masks_y=my,mask_index=0)
            h=self.target(x)
            target=torch.gather(h,1,my[:,:,None].expand(-1,-1,h.shape[-1]))
            target=F.layer_norm(target,(target.shape[-1],))
        assert pred.shape==target.shape and pred.shape[1]==(16-context)//2*256
        loss=(pred.float()-target.float()).abs().mean((1,2))
        if return_parts:return dict(loss=loss,context=ctxt,prediction=pred,target=target)
        return loss
