"""Technical-only memory implementation check: native per-resnet checkpoints inside exact chunk VJP."""
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inference'))
from validate_st_jepa_native import load_pipeline
from st_jepa_guidance import decode_checkpointed_caches
from run_threeway_videophy import save
import torch

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
pipe=load_pipeline();pipe.vae.to(dtype=torch.float32)
rng=torch.Generator(device='cuda').manual_seed(20261203)
x=torch.randn((1,5,16,8,8),device='cuda',generator=rng,requires_grad=True)
with torch.autograd.graph.save_on_cpu(pin_memory=False):
    y=decode_checkpointed_caches(pipe,x)
    weight=torch.randn(y.shape,device='cuda',generator=rng)
    a,=torch.autograd.grad(y,x,grad_outputs=weight)
pipe.vae.enable_gradient_checkpointing()
pipe.vae.decoder.gradient_checkpointing=False
z=x.detach().clone().requires_grad_(True)
with torch.autograd.graph.save_on_cpu(pin_memory=False):
    yy=decode_checkpointed_caches(pipe,z)
    b,=torch.autograd.grad(yy,z,grad_outputs=weight)
error=float((a.double()-b.double()).norm()/a.double().norm())
assert torch.equal(y,yy) and error<1e-5,error
save(ROOT/'runs/5b-st-jepa-score-full-20261203/validation/vae_inner_checkpoint_unit.json',
     dict(state='passed',output_exact=True,gradient_relative_error=error,shape=list(x.shape),
          note='Only technical memory implementation; no energy, update, or generation changes.'))
