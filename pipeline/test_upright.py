"""Up from upright edges: made-up scenes with a known camera tilt."""
import unittest
import numpy as np
import upright


def scene(pitch_deg, roll_deg=0.0, f=1500.0, W=1920, H=1080, n=40, seed=0):
    """Segments in the picture of n upright posts seen by a camera pitched down by pitch_deg and rolled by roll_deg."""
    r = np.random.RandomState(seed); a, b = np.radians(pitch_deg), np.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    R = Rz @ Rx; out = []
    for _ in range(n):
        base = np.array([r.uniform(-6, 6), 1.5, r.uniform(8, 20)]); top = base + [0, -r.uniform(1.5, 3), 0]      # world: y down
        p = [(R @ q) for q in (base, top)]; out.append([f * p[0][0] / p[0][2] + W / 2, f * p[0][1] / p[0][2] + H / 2, f * p[1][0] / p[1][2] + W / 2, f * p[1][1] / p[1][2] + H / 2])
    return np.array(out), f, W, H


class Up(unittest.TestCase):
    def pitch_roll(self, up):
        return np.degrees(np.arctan2(-up[2], -up[1])), np.degrees(np.arcsin(up[0]))

    def test_a_level_camera_reads_level(self):
        s, f, W, H = scene(0); up, k, n = upright.up_from_segments(s, f, W, H); p, r = self.pitch_roll(up)
        self.assertAlmostEqual(p, 0, delta=0.3); self.assertAlmostEqual(r, 0, delta=0.3)

    def test_a_camera_looking_down_reads_its_tilt(self):
        for tilt in (5, 12, 25):
            s, f, W, H = scene(tilt); up, k, n = upright.up_from_segments(s, f, W, H); p, r = self.pitch_roll(up)
            self.assertAlmostEqual(abs(p), tilt, delta=0.5)

    def test_a_rolled_camera_reads_its_roll(self):
        s, f, W, H = scene(8, 6); up, k, n = upright.up_from_segments(s, f, W, H); p, r = self.pitch_roll(up)
        self.assertAlmostEqual(abs(r), 6, delta=0.6)

    def test_stray_lines_do_not_pull_the_answer(self):
        s, f, W, H = scene(10); r_ = np.random.RandomState(3)
        junk = np.c_[r_.uniform(0, W, 15), r_.uniform(0, H, 15), r_.uniform(0, W, 15), r_.uniform(0, H, 15)]
        up, k, n = upright.up_from_segments(np.concatenate([s, junk]), f, W, H); p, r = self.pitch_roll(up)
        self.assertAlmostEqual(abs(p), 10, delta=1.0); self.assertGreaterEqual(k, 38)

    def test_too_few_edges_give_no_answer(self):
        s, f, W, H = scene(10, n=4); self.assertIsNone(upright.up_from_segments(s, f, W, H)[0])

    def test_only_a_steady_well_supported_answer_counts_as_strong(self):
        self.assertTrue(upright.strong(dict(inliers=400, spread_deg=0.5))); self.assertFalse(upright.strong(dict(inliers=400, spread_deg=7.6)))
        self.assertFalse(upright.strong(dict(inliers=30, spread_deg=0.5))); self.assertFalse(upright.strong(None))


if __name__ == "__main__":
    unittest.main()
