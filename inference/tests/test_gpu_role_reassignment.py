"""Admission checks prevent GPU provenance drift and mismatched result reuse."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_threeway_videophy import sha
from run_videophy_pair_gpu3 import validate, MATCHED
from run_jepa_strength_gpu0 import validate_condition, STEPS


class ReuseAdmission(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        (self.folder/'video.mp4').write_bytes(b'fixture video bytes')
        self.scene={'prompt':'fixture prompt'}
        self.config={key:key for key in MATCHED}
        self.protocol={'matched_generation':self.config,'lora':{'sha256':'weights'}}
        self.m={'status':'complete','method':'original_cogvideox_5b',
            'offload':'model','allow_tf32':False,'cuda_visible_devices':'0',
            'config':self.config,'samples':[{'file':'video.mp4','prompt':'fixture prompt',
                'seed':42,'sha256':sha(self.folder/'video.mp4')}]}
        self.write()

    def write(self):
        (self.folder/'manifest.json').write_text(json.dumps(self.m))

    def record(self):
        (self.folder/'reused_from.json').write_text(json.dumps(dict(
            manifest_sha256=sha(self.folder/'manifest.json'),
            video_sha256=self.m['samples'][0]['sha256'],original_physical_gpu=self.m['cuda_visible_devices'])))

    def test_historical_gpu_requires_record_and_detects_manifest_edit(self):
        with self.assertRaises(ValueError):
            validate(self.folder,self.scene,'cogvideox',self.protocol)
        self.record()
        self.assertIsNotNone(validate(self.folder,self.scene,'cogvideox',self.protocol))
        self.m['extra']='untracked change'; self.write()
        with self.assertRaises(ValueError):
            validate(self.folder,self.scene,'cogvideox',self.protocol)

    def test_native_gpu3_and_wrong_checkpoint(self):
        self.m['cuda_visible_devices']='3'; self.write()
        self.assertIsNotNone(validate(self.folder,self.scene,'cogvideox',self.protocol))
        self.m['config']=dict(self.config,revision='wrong revision'); self.write()
        with self.assertRaises(ValueError):
            validate(self.folder,self.scene,'cogvideox',self.protocol)

    def test_wrong_lora_rejected_even_with_valid_artifact_hash(self):
        self.m.update(method='videorepa_5b',cuda_visible_devices='3',
            videorepa={'sha256':'other weights','fusion_scale':.5}); self.write()
        with self.assertRaises(ValueError):
            validate(self.folder,self.scene,'videorepa',self.protocol)

    def test_gpu0_pilot_reuse_preserves_strength_guard(self):
        self.m.update(method='jepa-clean',cuda_visible_devices='3',physics={'config':{
            'strength':.01,'guidance_steps':STEPS,'minimum_relative_energy_decrease':.001}})
        self.write()
        with self.assertRaises(RuntimeError):
            validate_condition(self.folder,self.scene,'alpha_010',self.protocol)
        self.record()
        self.assertIsNotNone(validate_condition(self.folder,self.scene,'alpha_010',self.protocol))
        self.m['physics']['config']['strength']=.02; self.write(); self.record()
        with self.assertRaises(RuntimeError):
            validate_condition(self.folder,self.scene,'alpha_010',self.protocol)


if __name__=='__main__':
    unittest.main()
