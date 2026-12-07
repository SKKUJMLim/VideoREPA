"""Check clean-estimate indexing, native DPM arithmetic, and no-rollout updates."""
import sys
import os
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from diffusers import CogVideoXDPMScheduler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clean_jepa_guidance import CleanJEPAGuidance


class TinyTransformer(torch.nn.Module):
    config = SimpleNamespace(use_rotary_positional_embeddings=False)
    def __init__(self):
        super().__init__()
        self.calls = []
    def forward(self, hidden_states, encoder_hidden_states, timestep, **kw):
        self.calls.append(int(timestep[0]))
        cond = encoder_hidden_states.reshape(-1,1,1,1,1)
        return ((hidden_states*.02 + cond*.03 + timestep[0]*.0001).to(hidden_states.dtype),)


class CleanGuidanceTests(unittest.TestCase):
    def make(self, folder, audit=False, dynamic=False):
        scheduler = CogVideoXDPMScheduler(prediction_type='v_prediction', clip_sample=False,
            timestep_spacing='trailing', rescale_betas_zero_snr=True)
        scheduler.set_timesteps(8)
        pipe = SimpleNamespace(scheduler=scheduler, transformer=TinyTransformer(),
            vae_scale_factor_spatial=8, _execution_device=torch.device('cpu'), decode_latents=lambda x:x)
        encoder = SimpleNamespace(mean=torch.zeros(1,3,1,1,1),std=torch.ones(1,3,1,1,1))
        guide = CleanJEPAGuidance(pipe,encoder,dict(strength=.03,world_frames=4,difference_epsilon=.01,
            difference_probes=1,guidance_steps=[3,5],decode_scale=1.,crop_size=4,clean_audit_only=audit),
            folder,dict(use_dynamic_cfg=dynamic,guidance_scale=3.,num_inference_steps=8))
        guide.start_sample(0,42)
        guide._preprocess = lambda x:x
        guide.scorer = lambda x,meta:dict(energy_density=float(x.square().mean())-10,
            score_nonnull=10-float(x.square().mean()),call=0,seconds=0)
        return guide,pipe

    def test_clean_is_native_next_step_prediction_without_advancing_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p = self.make(folder)
            z = torch.linspace(.1,.8,8).reshape(1,2,1,2,2).to(torch.bfloat16)
            prompt = torch.tensor([[.2],[.8]],dtype=torch.bfloat16)
            rng = torch.random.get_rng_state().clone();old=z.clone()
            clean = g._estimate_clean(z,3,prompt)
            self.assertEqual(p.transformer.calls,[int(p.scheduler.timesteps[4])])
            self.assertTrue(torch.equal(z,old));self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            t=p.scheduler.timesteps[4]
            u,c=p.transformer(hidden_states=torch.cat([z,z]),encoder_hidden_states=prompt,timestep=t.expand(2))[0].float().chunk(2)
            native=p.scheduler.step(u+3*(c-u),None,t,p.scheduler.timesteps[3],z,generator=torch.Generator().manual_seed(1),return_dict=False)[1]
            self.assertTrue(torch.equal(clean,native))

    @unittest.skipUnless(os.environ.get('RUN_CLEAN_CUDA_TEST')=='1', 'Explicit GPU0 opt-in')
    def test_cuda_bfloat16_keeps_native_cpu_scalar_arithmetic(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p=self.make(folder)
            # Production CogVideoX configuration has FP64 CPU alpha scalars.
            p.scheduler.alphas_cumprod=p.scheduler.alphas_cumprod.double()
            p.scheduler.set_timesteps(8,device='cuda:0')
            z=torch.linspace(.1,2.4,96,device='cuda:0').reshape(1,2,3,4,4).to(torch.bfloat16)
            prompt=torch.tensor([[.2],[.8]],device='cuda:0',dtype=torch.bfloat16)
            clean=g._estimate_clean(z,3,prompt);t=p.scheduler.timesteps[4]
            u,c=p.transformer(hidden_states=torch.cat([z,z]),encoder_hidden_states=prompt,timestep=t.expand(2))[0].float().chunk(2)
            native=p.scheduler.step(u+3*(c-u),None,t,p.scheduler.timesteps[3],z,generator=torch.Generator(device='cuda:0').manual_seed(1),return_dict=False)[1]
            self.assertTrue(torch.equal(clean,native))

    def simulate(self,g,p,dtype=torch.bfloat16,device='cpu'):
        rng=torch.Generator().manual_seed(42)
        z=torch.randn((1,2,1,2,2),generator=rng).to(device=device,dtype=dtype)
        prompt=torch.tensor([[.2],[.8]],dtype=dtype,device=device);old=None
        for i,t in enumerate(p.scheduler.timesteps):
            u,c=p.transformer(hidden_states=torch.cat([z,z]),encoder_hidden_states=prompt,timestep=t.expand(2))[0].float().chunk(2)
            # Literal native pipeline schedule, independently of guide._cfg_at.
            scale=1+3*((1-math.cos(math.pi*((8-t.item())/8)**5.0))/2) if g.use_dynamic_cfg else 3
            z,old=p.scheduler.step(u+scale*(c-u),old,t,p.scheduler.timesteps[i-1] if i else None,z,generator=rng,return_dict=False)
            z=z.to(prompt.dtype);state=rng.get_state().clone();old_copy=old.clone()
            z=g(p,i,t,dict(latents=z,prompt_embeds=prompt))['latents']
            self.assertTrue(torch.equal(state,rng.get_state()));self.assertTrue(torch.equal(old,old_copy))
        return z

    @unittest.skipUnless(os.environ.get('RUN_CLEAN_CUDA_TEST')=='1', 'Explicit GPU0 opt-in')
    def test_dynamic_fp16_cuda_main_parity_and_no_update_baseline_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            for audit in (False,True):
                g,p=self.make(folder,audit=audit,dynamic=True)
                p.scheduler.alphas_cumprod=p.scheduler.alphas_cumprod.double()
                p.scheduler.set_timesteps(8,device='cuda:0')
                p._guidance_scale=2.345
                a=self.simulate(g,p,dtype=torch.float16,device='cuda:0')
                checks=[r for r in g.records if r['kind']=='next_prediction_verification']
                self.assertEqual(len(checks),2)
                self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
                self.assertEqual(p._guidance_scale,2.345)
                with self.assertRaisesRegex(ValueError,'Legacy rollout'):
                    g._rollout_to_final(None,0,None,None)
                if audit:
                    h,q=self.make(folder,audit=True,dynamic=True);h.steps=set()
                    q.scheduler.alphas_cumprod=q.scheduler.alphas_cumprod.double()
                    q.scheduler.set_timesteps(8,device='cuda:0')
                    b=self.simulate(h,q,dtype=torch.float16,device='cuda:0')
                    self.assertTrue(torch.equal(a,b))

    def test_legacy_rollout_still_rejects_dynamic_cfg(self):
        from cogvideo_rollout_guidance import CogVideoRolloutGuidance
        with tempfile.TemporaryDirectory() as folder:
            _,p=self.make(folder)
            with self.assertRaisesRegex(ValueError,'constant CFG'):
                CogVideoRolloutGuidance(p,None,{},folder,dict(use_dynamic_cfg=True))

    def test_explicit_5b_fp16_profile_and_default_bf16(self):
        from cogvideox_baseline import checkpoint_profile
        self.assertEqual(checkpoint_profile(dict(model_id='zai-org/CogVideoX-5b',dtype='float16')),('5b','float16'))
        self.assertEqual(checkpoint_profile(dict(model_id='zai-org/CogVideoX-5b')),('5b','bfloat16'))

    def test_candidates_do_not_roll_out_or_mutate_history_and_match_main_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p=self.make(folder)
            g._rollout_to_final=lambda *a:self.fail('Unexpected rollout')
            self.simulate(g,p)
            self.assertEqual(len(p.transformer.calls),8+2*3)
            checks=[r for r in g.records if r['kind']=='next_prediction_verification']
            self.assertEqual(len(checks),2);self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
            self.assertTrue(all(r['energy_after']<=r['energy_before'] for r in g.records if r['kind']=='update'))

    def test_auxiliary_forward_only_audit_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            g,p=self.make(folder,audit=True);a=self.simulate(g,p)
            h,q=self.make(folder,audit=True);h.steps=set();b=self.simulate(h,q)
            self.assertTrue(torch.equal(a,b));self.assertIsNone(g.pending)

if __name__=='__main__':unittest.main()
