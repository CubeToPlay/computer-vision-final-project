"""Run with python -m unittest test_grade_choreography from pose_eval."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from grade_choreography import WINDOW, align, angular_score, heading_correction


class ChoreographyTests(unittest.TestCase):
    def test_heading_wrap_and_first_frame_outlier(self):
        teacher = Rotation.from_euler("y", [0, 179, -179, 179, -179], degrees=True).as_matrix()
        yaw = heading_correction(teacher, np.broadcast_to(np.eye(3), teacher.shape))
        self.assertAlmostEqual(abs(yaw), np.pi, delta=np.radians(2))

    def test_identical_and_short_clips(self):
        for n in (1, 2, 5, 30):
            pose = np.zeros((n, 21, 3))
            np.testing.assert_array_equal(align(pose, pose), np.arange(n))

    def test_alignment_bounds(self):
        pose = np.random.default_rng(42).normal(size=(80, 21, 3)) * 0.2
        student = pose[np.maximum(np.arange(len(pose)) - 2, 0)]
        match = align(pose, student)
        self.assertEqual(match[0], 0)
        self.assertEqual(match[-1], len(pose) - 1)
        self.assertTrue(np.all(np.abs(match - np.arange(len(match))) <= WINDOW))
        self.assertTrue(np.all(np.isin(np.diff(match), [0, 1, 2])))
        self.assertGreater(np.mean(match == np.arange(len(match)) + 2), 0.75)

    def test_smooth_scores_and_wrist_tolerance(self):
        values = angular_score(np.repeat(np.arange(181)[:, None], 21, axis=1))
        self.assertTrue(np.all(np.diff(values, axis=0) <= 0))
        self.assertTrue(np.all(values[:11] == 100))
        self.assertTrue(np.all(values[25, -2:] == 50))
        self.assertTrue(np.all(values[35, :-2] == 50))
