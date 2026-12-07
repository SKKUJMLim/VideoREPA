import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_temporal_order import claim_measurement


class TemporalRunGuardTests(unittest.TestCase):
    def test_second_or_partial_run_preserves_original_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory); (out/'protocol.json').write_text('{}')
            p=dict(tasks=[dict(input=str(out/'input.pt'))])
            claim_measurement(out,p)
            original=(out/'measurement_claim.json').read_bytes()
            with self.assertRaises(FileExistsError): claim_measurement(out,p)
            self.assertEqual((out/'measurement_claim.json').read_bytes(),original)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory); (out/'protocol.json').write_text('{}')
            p=dict(tasks=[dict(input=str(out/'input.pt'))])
            for name in ['runtime.json','result.json']:
                artifact=out/name; artifact.write_text('retained')
                with self.assertRaises(FileExistsError): claim_measurement(out,p)
                self.assertEqual(artifact.read_text(),'retained')
                self.assertFalse((out/'measurement_claim.json').exists())
                artifact.unlink()


if __name__=='__main__': unittest.main()
