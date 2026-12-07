"""Compatibility checks against the selected CogVideo working tree."""
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_cogvideo_current_decode import load_reference, verify_snapshot, check_new_progress
SOURCE=Path('/home/jm.lim/CogVideo/inference')


class Tokens(torch.nn.Module):
    def __init__(self):
        super().__init__();self.inputs=[]
    def forward(self,pixel_values_videos,skip_predictor):
        assert skip_predictor is True
        self.inputs.append(pixel_values_videos.clone())
        x=pixel_values_videos.flatten(2).mean(-1)
        return SimpleNamespace(last_hidden_state=torch.stack([x,x.square(),x.sin()],-1))


class CompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original,cls.old_batch=load_reference(SOURCE)
        cls.reference,cls.new_batch=load_reference()

    def args(self,batch):
        with patch.object(sys,'argv',['batch','--prompts_path','prompts.txt','--mode','current_decode']):
            return batch.parse_args()

    def test_source_is_exact_including_existing_worktree_changes(self):
        verify_snapshot(SOURCE)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('physics_guidance.py','batch_generate_videophy.py'):
                (Path(tmp)/name).write_bytes((SOURCE/name).read_bytes())
            (Path(tmp)/'physics_guidance.py').write_text('# drift\n')
            with self.assertRaisesRegex(RuntimeError,'source drift'):verify_snapshot(tmp)

    def test_compatibility_import_does_not_replace_native_physics_module(self):
        sentinel=SimpleNamespace(native_videorepa=True)
        with patch.dict(sys.modules,{'physics_guidance':sentinel}):
            physics,batch=load_reference()
            self.assertIs(sys.modules['physics_guidance'],sentinel)
            self.assertIs(batch.VJEPAPhysicsGuidance,physics.VJEPAPhysicsGuidance)

    def test_failed_batch_items_are_not_reported_as_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'progress.jsonl'
            p.write_text('{"status":"failed","index":0}\n');offset=p.stat().st_size
            with p.open('a') as f:f.write('{"status":"completed","index":1}\n')
            self.assertEqual(len(check_new_progress(p,offset)),1)
            with p.open('a') as f:f.write('{"status":"failed","index":2}\n')
            with self.assertRaisesRegex(RuntimeError,'failed generations'):
                check_new_progress(p,offset)

    def test_batch_defaults_and_guide_factory_match(self):
        a,b=self.args(self.old_batch),self.args(self.new_batch)
        self.assertEqual(vars(a),vars(b))
        configs=[]
        for batch,args in ((self.old_batch,a),(self.new_batch,b)):
            with patch.object(batch,'VJEPAPhysicsGuidance',side_effect=lambda pipe,c:dataclasses.asdict(c)):
                configs.append(batch.build_physics_guidance(args,None,42))
        self.assertEqual(configs[0],configs[1])
        c=configs[0]
        self.assertEqual((c['scale'],c['start_step'],c['end_step'],c['interval']),(.01,0,49,1))
        self.assertFalse(c['rollout_to_final']);self.assertEqual(c['token_aggregation'],'pooled')
        self.assertEqual((c['latent_num_directions'],c['energy_num_directions']),(1,1))

    def make(self,module):
        g=module.VJEPAPhysicsGuidance.__new__(module.VJEPAPhysicsGuidance)
        g.config=module.PhysicsGuidanceConfig(scale=.01,start_step=0,end_step=49,interval=1,
            num_frames=4,rollout_to_final=False,seed=42)
        g.device=torch.device('cpu');g.dtype=torch.float32;g.crop_size=(8,8)
        g.image_mean=torch.tensor([.485,.456,.406]).view(1,1,3,1,1)
        g.image_std=torch.tensor([.229,.224,.225]).view(1,1,3,1,1)
        g.pipeline=SimpleNamespace(decode_latents=lambda z:z.tanh())
        g.model=Tokens();g.generator=torch.Generator().manual_seed(42)
        g.latent_generator=torch.Generator().manual_seed(43)
        return g

    def test_preprocessing_tokens_energy_probes_and_update_are_exact(self):
        a,b=self.make(self.original),self.make(self.reference)
        z=torch.randn(1,3,7,10,12,generator=torch.Generator().manual_seed(77))
        x,y=a._preprocess(z),b._preprocess(z)
        self.assertTrue(torch.equal(x,y));self.assertEqual(tuple(x.shape),(1,4,3,8,8))
        self.assertTrue(torch.equal(a._tokens(x),b._tokens(y)))
        ea,pa,_=a._video_energy(z);eb,pb,_=b._video_energy(z)
        self.assertTrue(torch.equal(ea,eb));self.assertTrue(torch.equal(pa[0],pb[0]))
        rng=torch.random.get_rng_state().clone()
        for step in (0,1,25,49):
            xa=a(None,step,torch.tensor(999-step),dict(latents=z.clone(),prompt_embeds=None,negative_prompt_embeds=None))['latents']
            xb=b(None,step,torch.tensor(999-step),dict(latents=z.clone(),prompt_embeds=None,negative_prompt_embeds=None))['latents']
            self.assertTrue(torch.equal(xa,xb));self.assertFalse(torch.equal(xa,z))
            self.assertTrue(torch.equal(a.generator.get_state(),b.generator.get_state()))
            self.assertTrue(torch.equal(a.latent_generator.get_state(),b.latent_generator.get_state()))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertEqual(len(a.model.inputs),len(b.model.inputs))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.model.inputs,b.model.inputs)))

    def test_current_decode_never_calls_denoiser_or_rollout(self):
        g=self.make(self.reference)
        g._rollout_to_final=lambda *a,**k:self.fail('Unexpected rollout')
        g.pipeline.transformer=lambda *a,**k:self.fail('Unexpected clean prediction')
        z=torch.ones(1,3,7,10,12)
        g(None,0,torch.tensor(999),dict(latents=z,prompt_embeds=None,negative_prompt_embeds=None))

    def test_no_guidance_outside_schedule(self):
        g=self.make(self.reference)
        g._objective=lambda *a,**k:self.fail('Outside schedule')
        kwargs=dict(latents=torch.ones(1))
        self.assertIs(g(None,50,torch.tensor(0),kwargs),kwargs)


if __name__=='__main__':unittest.main()
