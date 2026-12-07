"""Prevent expensive follow-up jobs from mixing methods or bypassing pilot gates."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_energy_followup_gpu3 as followup


class FollowupTests(unittest.TestCase):
    def test_incomplete_and_live_pilot_cannot_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            followup.save(root/'status.json',dict(state='running',completed_videos=6,completed_scenes=1))
            with self.assertRaisesRegex(RuntimeError,'finish all32'):
                followup.check_admission(root,root/'absent',root/'absent')
            followup.save(root/'status.json',dict(state='complete',completed_videos=32,completed_scenes=8))
            with (root/'.batch.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'still live'):
                    followup.check_admission(root,root/'absent',root/'absent')

    def test_configurations_share_strength_but_keep_distinct_objectives(self):
        base={'strength':.01,'guidance_steps':[1],'minimum_relative_energy_decrease':.001}
        projection=dict(projection_rank=64,projection_path='/fixed/basis.npy',projection_sha256='hash')
        configs=followup.physics_configs(base,.005,8.20617960568988,projection)
        self.assertEqual(base['guidance_steps'],[1])
        for config in configs.values():
            self.assertEqual(config['strength'],.005)
            self.assertEqual(config['guidance_steps'],[25,30,35,40,45])
            self.assertEqual(config['minimum_mean_log_gain'],.001)
            self.assertFalse(config['clean_audit_only'])
        self.assertEqual(configs['exact_fixed']['spectral_regularizer'],0.)
        self.assertEqual(configs['regularized']['spectral_regularizer'],8.20617960568988)
        self.assertEqual(configs['projected64']['projection_rank'],64)
        self.assertEqual(configs['positive_control']['fixed_proposal_sign'],1)
        self.assertEqual(configs['negative_control']['fixed_proposal_sign'],-1)

    def test_completed_manifest_rejects_wrong_method_and_physics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'line_0032'/'projected64';folder.mkdir(parents=True)
            expected={'strength':.005,'guidance_steps':followup.STEPS,'projection_rank':64}
            followup.save(root/'projected64.json',expected)
            shared={k:1 for k in followup.MATCHED}
            protocol=dict(matched_generation=shared,strength=.005)
            manifest=dict(config=shared,cuda_visible_devices='3',offload='model',method='jepa-fixed-projected-clean',physics={'config':dict(expected)})
            with patch.object(followup,'complete_sample',return_value=(manifest,{},folder/'v.mp4')):
                self.assertIsNotNone(followup.validate_condition(folder,{'prompt':'x'},'projected64',protocol))
                manifest['method']='jepa-clean'
                with self.assertRaisesRegex(ValueError,'method label'):
                    followup.validate_condition(folder,{'prompt':'x'},'projected64',protocol)
                manifest['method']='jepa-fixed-projected-clean';manifest['physics']['config']['projection_rank']=128
                with self.assertRaisesRegex(ValueError,'objective configuration'):
                    followup.validate_condition(folder,{'prompt':'x'},'projected64',protocol)

    def test_signed_control_requires_all_native_checks_and_no_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);followup.save(root/'manifest.json',{'samples':[{'guidance_log':'trace.jsonl'}]})
            rows=[]
            for step in followup.STEPS:
                rows.extend([dict(kind='control_update',step_index=step,fixed_sign=1,energy_evaluations=0,main_history_unchanged=True),
                    dict(kind='next_prediction_verification',step_index=step+1,exact_clean_prediction_match=True)])
            def write(): (root/'trace.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            write();self.assertEqual(len(followup.validate_trace(root,'positive_control')),5)
            rows[-1]['exact_clean_prediction_match']=False;write()
            with self.assertRaises(ValueError):followup.validate_trace(root,'positive_control')
            rows[-1]['exact_clean_prediction_match']=True;rows[0]['energy_evaluations']=1;write()
            with self.assertRaises(ValueError):followup.validate_trace(root,'positive_control')
            rows[0]['energy_evaluations']=0;write()
            with self.assertRaises(ValueError):followup.validate_trace(root,'negative_control')


if __name__=='__main__':unittest.main()
