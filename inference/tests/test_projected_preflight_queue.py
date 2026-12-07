import os
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from queue_projected_preflight import readiness,process_identity


class QueueTests(unittest.TestCase):
    def test_never_launch_during_live_pilot_even_with_complete_status(self):
        self.assertFalse(readiness(dict(state='complete',completed_videos=32,completed_scenes=8),True))
        self.assertFalse(readiness(dict(state='running',completed_videos=4,completed_scenes=1),True))

    def test_stopped_pilot_requires_actual_complete_counts(self):
        for state in [dict(state='running'),dict(state='failed'),dict(state='complete',completed_videos=31,completed_scenes=8)]:
            with self.assertRaises(RuntimeError):readiness(state,False)
        self.assertTrue(readiness(dict(state='complete',completed_videos=32,completed_scenes=8),False))

    def test_pid_identity_includes_kernel_start_and_boot(self):
        identity=process_identity(os.getpid())
        self.assertEqual(identity['pid'],os.getpid())
        self.assertTrue(identity['start_ticks'].isdigit())
        self.assertEqual(identity,process_identity(os.getpid()))
        self.assertIsNone(process_identity(999999999))


if __name__=='__main__':unittest.main()
