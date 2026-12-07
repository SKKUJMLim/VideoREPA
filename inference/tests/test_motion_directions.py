import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from study_motion_directions import directions


class MotionDirectionsTests(unittest.TestCase):
    def test_frozen_clip_has_zero_temporal_directions(self):
        x=torch.randn(1,3,1,16,16).expand(-1,-1,8,-1,-1).contiguous()
        d=directions(x)
        for name in ['time_velocity','time_curvature']:
            self.assertEqual(d[name][1],0.)
            self.assertEqual(float(d[name][0].abs().max()),0.)
        self.assertGreater(d['space_x'][1],0.)

    def test_linear_time_ramp_has_no_curvature(self):
        x=torch.arange(8.).reshape(1,1,8,1,1).expand(1,3,8,16,16).contiguous()
        d=directions(x)
        self.assertEqual(d['time_curvature'][1],0.)
        torch.testing.assert_close(d['time_velocity'][0],torch.ones_like(x))


if __name__=='__main__':unittest.main()
