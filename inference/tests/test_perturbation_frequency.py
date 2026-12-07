"""Real small native DPM loops and queue admission, without GPU use."""
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
from diffusers import CogVideoXDPMScheduler
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from perturbation_clean_guidance import PerturbationCleanGuidance,select_positive_descent
from queue_perturbation_frequency import readiness,batch_lock_available
from test_clean_jepa_guidance import TinyTransformer


class FrequencyTests(unittest.TestCase):
    def simulate(self,folder,steps,audit=False):
        n=50;scheduler=CogVideoXDPMScheduler(prediction_type='v_prediction',clip_sample=False,timestep_spacing='trailing',rescale_betas_zero_snr=True)
        scheduler.set_timesteps(n)
        pipe=SimpleNamespace(scheduler=scheduler,transformer=TinyTransformer(),vae_scale_factor_spatial=8,
            _execution_device=torch.device('cpu'),decode_latents=lambda x:x)
        encoder=SimpleNamespace(mean=torch.zeros(1,3,1,1,1),std=torch.ones(1,3,1,1,1),encoder=SimpleNamespace(use_activation_checkpointing=True))
        cfg=dict(strength=.01,world_frames=4,difference_epsilon=.01,difference_probes=4,guidance_steps=steps,
            decode_scale=1.,crop_size=4,clean_audit_only=audit,perturbation_minimum_relative_decrease=.01,
            perturbation_epsilon=.01,perturbation_probes=4,perturbation_seed=20261127)
        guide=PerturbationCleanGuidance(pipe,encoder,cfg,folder,dict(use_dynamic_cfg=True,guidance_scale=3.,num_inference_steps=n))
        guide._preprocess=lambda x:x
        guide.scorer=lambda x,meta:dict(energy_density=1+float(x.float().square().mean()),score_nonnull=-1-float(x.float().square().mean()),call=0,seconds=0)
        guide.start_sample(0,42)
        generator=torch.Generator().manual_seed(42);z=torch.randn((1,2,1,2,2),generator=generator).to(torch.bfloat16)
        prompt=torch.tensor([[.2],[.8]],dtype=torch.bfloat16);old=None
        for i,t in enumerate(scheduler.timesteps):
            u,c=pipe.transformer(hidden_states=torch.cat([z,z]),encoder_hidden_states=prompt,timestep=t.expand(2))[0].float().chunk(2)
            scale=1+3*((1-math.cos(math.pi*((n-t.item())/n)**5.0))/2)
            z,old=scheduler.step(u+scale*(c-u),old,t,scheduler.timesteps[i-1] if i else None,z,generator=generator,return_dict=False)
            z=z.to(prompt.dtype);rng=generator.get_state().clone();history=old.clone();calls=len(pipe.transformer.calls)
            z=guide(pipe,i,t,dict(latents=z,prompt_embeds=prompt))['latents']
            self.assertTrue(torch.equal(rng,generator.get_state()));self.assertTrue(torch.equal(history,old))
            if i==49:self.assertEqual(calls,len(pipe.transformer.calls))
        self.assertIsNone(guide.pending)
        return guide,z

    def test_all50_including_terminal_and_exact_next_clean_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            g,_=self.simulate(folder,list(range(50)))
            updates=[r for r in g.records if r['kind']=='update'];checks=[r for r in g.records if r['kind']=='next_prediction_verification']
            self.assertEqual([r['step_index'] for r in updates],list(range(50)))
            self.assertEqual(len(checks),49);self.assertTrue(all(r['exact_clean_prediction_match'] for r in checks))
            self.assertTrue(updates[-1]['terminal_return_verified']);self.assertEqual(updates[-1]['auxiliary_denoiser_calls'],0)
            self.assertTrue(updates[0]['zero_alpha_direction_limit'])

    def test_five_schedule_and_all50_no_update_parity(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b,tempfile.TemporaryDirectory() as c:
            five=[25,30,35,40,45];g,_=self.simulate(a,five)
            self.assertEqual([r['step_index'] for r in g.records if r['kind']=='update'],five)
            _,x=self.simulate(b,five,audit=True);_,y=self.simulate(c,list(range(50)),audit=True)
            self.assertTrue(torch.equal(x,y))

    def test_scale_invariant_positive_threshold_and_nominal_retention(self):
        for scale in [1.,1e-6,1e6]:
            self.assertIsNone(select_positive_descent(scale,[dict(energy=.995*scale)],.01))
            self.assertEqual(select_positive_descent(scale,[dict(sign=-1,energy=.98*scale)],.01)['sign'],-1)
        with self.assertRaises(ValueError):select_positive_descent(1.,[dict(energy=float('nan'))],.01)

    def test_queue_requires_success_inactive_driver_and_free_lock(self):
        done=dict(state='complete',completed_videos=684,completed_pairs=342,child_pid=None)
        self.assertTrue(readiness(done,False,True))
        self.assertFalse(readiness(done,True,True));self.assertFalse(readiness(done,False,False))
        self.assertFalse(readiness(dict(state='running'),True,False))
        for bad in [dict(state='failed'),dict(state='stopped_by_user'),dict(state='running'),dict(done,completed_videos=683),dict(done,child_pid=123)]:
            with self.assertRaises(RuntimeError):readiness(bad,False,True)

    def test_real_batch_lock_is_not_treated_as_available(self):
        import fcntl
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'.batch.lock'
            with p.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertFalse(batch_lock_available(p))
            self.assertTrue(batch_lock_available(p))


if __name__=='__main__':unittest.main()
