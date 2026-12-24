"""Synthetic-joint tests for per-hit mechanics.  python pipeline/test_mechanics.py"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mechanics as M


def standing_side_on(T=16, facing_x=1.0):
    """Athletic stance, camera x = toward the net, y down, z away. Player is side-on."""
    K = np.zeros((T, 70, 3), np.float64)
    z0 = 4.0
    # left side farther from camera (+z), right side nearer, facing +x
    joints = {
        0: [0.06, -0.72, z0],
        5: [0.00, -0.50, z0 + 0.18],
        6: [0.00, -0.50, z0 - 0.18],
        9: [0.00, -0.04, z0 + 0.12],
        10: [0.00, -0.04, z0 - 0.12],
        11: [0.08, 0.40, z0 + 0.12],
        12: [0.16, 0.40, z0 - 0.12],
        13: [-0.14, 0.86, z0 + 0.14],
        14: [0.06, 0.86, z0 - 0.14],
        15: [-0.02, 0.90, z0 + 0.14],
        16: [-0.04, 0.90, z0 + 0.18],
        17: [-0.22, 0.90, z0 + 0.14],
        18: [0.18, 0.90, z0 - 0.14],
        19: [0.16, 0.90, z0 - 0.18],
        20: [-0.02, 0.90, z0 - 0.14],
        69: [0.02, -0.56, z0],
    }
    for i in range(21, 41):  # right hand, in front of the body
        joints[i] = [0.38, 0.02, z0 - 0.16]
    for i in range(42, 62):
        joints[i] = [0.10, 0.05, z0 + 0.16]
    joints[41] = [0.28, 0.00, z0 - 0.16]
    joints[62] = [0.08, 0.04, z0 + 0.16]
    body = np.stack([joints.get(i, [0.0, 0.0, z0]) for i in range(70)])
    if facing_x < 0:
        body[:, 0] *= -1
    for t in range(T):
        K[t] = body
    return K


def shift(K, dxyz):
    out = K.copy()
    dxyz = np.asarray(dxyz, np.float64)
    for t in range(len(out)):
        out[t] = out[t] + dxyz * t
    return out


class MechanicsTests(unittest.TestCase):
    def test_stable_contact_in_front(self):
        K = standing_side_on()
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["feet_label"], "feet set")
        self.assertLess(rec["feet_speed_mps"], 0.35)
        self.assertEqual(rec["head_label"], "head still")
        self.assertEqual(rec["knee_label"], "knees bent")
        self.assertGreater(rec["knee_flexion_deg"], 15)
        self.assertEqual(rec["weight_confidence"], "ok")
        self.assertGreater(rec["weight_front_share"], 0.35)
        self.assertLess(rec["weight_front_share"], 0.65)
        self.assertIn("weight centered", rec["weight_label"])
        self.assertTrue(rec["com_inside_base"])
        self.assertEqual(rec["base_label"], "COM inside base")
        self.assertEqual(rec["move_label"], "flat")
        self.assertEqual(rec["contact_zone_label"], "in front")
        self.assertGreater(rec["contact_in_front_cm"], 8)
        self.assertEqual(rec["camera_view"], "side-on")
        self.assertEqual(rec["contact_zone_confidence"], "ok")
        self.assertEqual(rec["move_confidence"], "ok")
        # Lateral distance is across the body, which is depth on a side-on camera.
        self.assertEqual(rec["contact_lateral_confidence"], "low")

    def test_feet_moving_and_falling_back(self):
        K = standing_side_on()
        # Walk backward, away from the net, and keep the feet sliding.
        K = shift(K, [-0.025, 0.0, 0.0])
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["feet_label"], "feet moving")
        self.assertGreater(rec["feet_speed_mps"], 0.35)
        self.assertEqual(rec["move_label"], "falling back")
        self.assertLess(rec["com_forward_mps"], -0.25)

    def test_moving_forward(self):
        K = shift(standing_side_on(), [0.02, 0.0, 0.0])
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["move_label"], "moving forward")
        self.assertGreater(rec["com_forward_mps"], 0.25)

    def test_contact_behind(self):
        K = standing_side_on()
        K[:, 21:41, 0] = -0.28
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["contact_zone_label"], "behind")
        self.assertLess(rec["contact_in_front_cm"], -5)

    def test_head_moving(self):
        K = standing_side_on()
        for t in range(len(K)):
            K[t, 0, 0] += 0.012 * t
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["head_label"], "head moving")
        self.assertGreater(rec["head_displacement_cm"], 4)

    def test_front_camera_marks_depth_metrics_low(self):
        K = standing_side_on()
        # Rotate the side-on body so the chest faces the camera (-z).
        # Swap x and z: old forward +x becomes +z? We want forward along -z (toward camera).
        R = K.copy()
        R[..., 0], R[..., 2] = K[..., 2] - 4.0, 4.0 - (K[..., 0])
        rec = M.measure_hit(R, frame=10, fps=30.0, hand="right")
        self.assertEqual(rec["camera_view"], "front or back")
        self.assertEqual(rec["move_confidence"], "low")
        self.assertEqual(rec["contact_zone_confidence"], "low")
        self.assertEqual(rec["weight_confidence"], "low")
        self.assertEqual(rec["contact_lateral_confidence"], "ok")

    def test_caption_skips_low_confidence(self):
        K = standing_side_on()
        rec = M.measure_hit(K, frame=10, fps=30.0, hand="right")
        bits = M.caption_bits(rec)
        self.assertIn("feet set", bits)
        self.assertIn("in front", bits)
        rec["contact_zone_confidence"] = "low"
        rec["contact_zone_label"] = "in front"
        self.assertNotIn("in front", M.caption_bits(rec))

    def test_attach_writes_hit_row(self):
        rec = M.measure_hit(standing_side_on(), 10, 30.0, "right")
        self.assertIn("feet_speed_mps", rec)
        self.assertIn("com_forward_mps", rec)
        self.assertIn("contact_height_label", rec)
        # Fixture-shaped row a coach would read in shots.json
        row = dict(event="hit", player="Blue", hand="right", **rec)
        self.assertEqual(row["feet_label"], "feet set")

    def test_attach_from_shot_npz(self):
        K = standing_side_on()
        with tempfile.TemporaryDirectory() as d:
            np.savez(os.path.join(d, "shot.npz"),
                     pred_keypoints_3d=K[None].astype(np.float32),
                     pred_keypoints_2d=np.zeros((1, len(K), 70, 2), np.float32),
                     pred_cam_t=np.zeros((1, len(K), 3), np.float32),
                     focal_length=np.array([1200.0], np.float32),
                     WH=np.array([1280, 720]))
            events = [dict(event="hit", frame=10, player="Blue", hand="right")]
            M.attach_to_events(d, events, fps=30.0, speeds_are_real=True)
            self.assertEqual(events[0]["feet_label"], "feet set")
            self.assertEqual(events[0]["contact_zone_label"], "in front")
            self.assertTrue(events[0]["mechanics_speeds_are_real"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
