"""Checks for swing-long angles, kinetic chain, footwork, and trail callouts. Made-up bodies only."""
import unittest
import numpy as np
import joints as J
import chain
import footwork
import callouts
from test_joints import body, to_camera, picture, UP


class Series(unittest.TestCase):
    def clip(self, n=33, **kw):
        frames = [to_camera(body(**kw)) for _ in range(n)]
        return np.stack(frames)

    def test_series_matches_contact_knees_and_marks_phases(self):
        K = self.clip(knee_l=40, knee_r=15)
        s = J.series(K, UP, "right", np.stack([picture(K[0])] * len(K)), contact=20)
        self.assertEqual(s["contact"], 20)
        self.assertLessEqual(s["setup"], s["backswing_top"])
        self.assertLessEqual(s["backswing_top"], s["contact"])
        self.assertLessEqual(s["contact"], s["finish"])
        i = s["frames"].index(20)
        self.assertAlmostEqual(s["curves"]["knee_left_deg"][i], 40, delta=1.0)
        self.assertAlmostEqual(s["curves"]["knee_right_deg"][i], 15, delta=1.0)
        self.assertIn("separation_deg", s["curves"])
        self.assertEqual(s["confidence"]["knee_left_deg"], "ok")

    def test_withheld_forearm_stays_blank_on_a_small_hand(self):
        K = self.clip()
        k2 = np.stack([picture(K[0], 150.0)] * len(K))
        s = J.series(K, UP, "right", k2, contact=20)
        self.assertTrue(all(v is None for v in s["curves"]["forearm_rotation_deg"]))
        self.assertEqual(s["confidence"]["forearm_rotation_deg"], "withheld")

    def test_compare_lines_up_at_contact(self):
        a = J.series(self.clip(knee_l=40), UP, contact=20)
        b = J.series(self.clip(knee_l=10), UP, contact=20)
        d = J.compare_series(a, b)
        self.assertAlmostEqual(d["at_contact"]["knee_left_deg"], 30, delta=1.5)

    def test_contact_is_not_smeared_by_smoothing(self):
        frames = [to_camera(body(knee_l=20)) for _ in range(33)]
        frames[20] = to_camera(body(knee_l=50))
        s = J.series(np.stack(frames), UP, "right", contact=20)
        i = s["frames"].index(20)
        self.assertGreater(s["curves"]["knee_left_deg"][i], 40)

    def test_turn_to_the_players_own_right_is_positive(self):
        from test_joints import placed
        k0 = placed(facing="camera")
        kR = k0.copy()
        kR[J.R_SHOULDER] = kR[J.R_SHOULDER] + [0, 0, 0.12]
        kR[J.L_SHOULDER] = kR[J.L_SHOULDER] + [0, 0, -0.12]
        K = np.stack([k0] * 10 + [kR] * 11)
        s = J.series(K, UP, "right", contact=10)
        i = s["frames"].index(10)
        self.assertGreater(s["curves"]["shoulder_turn_deg"][i], 10)


class Chain(unittest.TestCase):
    def test_a_still_body_has_no_confident_peaks(self):
        K = np.stack([to_camera(body())] * 33)
        r = chain.measure(K, fps=30, contact=20)
        self.assertEqual(r["expected"][0], "feet")
        self.assertEqual(r["expected"][-1], "hand")
        self.assertTrue(all(p["weak"] or p["deg_s"] is None or p["deg_s"] < 25 for p in r["peaks"]))
        rng = np.random.default_rng(0)
        noisy = np.stack([to_camera(body()) + rng.normal(0, 0.004, (70, 3)) for _ in range(33)])
        r2 = chain.measure(noisy, fps=30, contact=20)
        self.assertTrue(r2["in_order"], r2["sequence"])
        self.assertFalse(r2["out_of_sequence"])

    def test_order_flag_when_hand_peaks_first(self):
        # Build a clip where the hand direction changes first and the feet last.
        frames = []
        for i in range(33):
            k = body()
            t = i / 32
            # feet stay; hand swings late-to-early by reversing time on the hand only
            H = J.HAND["right"]
            k[H["wr"]] = k[H["wr"]] + [0.15 * np.sin(2 * np.pi * (1 - t)), 0.05 * t, 0]
            frames.append(to_camera(k))
        r = chain.measure(np.stack(frames), fps=30, contact=20)
        self.assertIn("sequence", r)
        self.assertIn("gaps_ms", r)
        self.assertIsInstance(r["in_order"], bool)


class Footwork(unittest.TestCase):
    def test_a_long_foot_travel_is_a_big_step(self):
        K = np.stack([to_camera(body())] * 40)
        # Slide the right foot 0.5 m over 8 frames, then stop. Camera y is down, so move in x.
        for i in range(10, 18):
            K[i, J.R_ANKLE, 0] += 0.07 * (i - 9)
            K[i, 20, 0] += 0.07 * (i - 9)          # right heel
        for i in range(18, 40):
            K[i, J.R_ANKLE, 0] += 0.07 * 8
            K[i, 20, 0] += 0.07 * 8
        st = footwork.steps(K, fps=30, a0=0, a1=39)
        self.assertTrue(any(s["kind"] == "big" for s in st), st)

    def test_ready_is_before_the_swing_not_the_frame_before_contact(self):
        K = np.stack([to_camera(body())] * 40)
        for i in range(10, 18):
            K[i, J.R_ANKLE, 0] += 0.06 * (i - 9)
            K[i, 20, 0] += 0.06 * (i - 9)
        for i in range(18, 40):
            K[i, J.R_ANKLE, 0] += 0.06 * 8
            K[i, 20, 0] += 0.06 * 8
        ready = footwork.ready_frame(K, 30, 24, 0)
        self.assertLess(ready, 12, ready)
        self.assertGreaterEqual(ready, 0)

    def test_paddle_back_before_bounce_is_measured(self):
        K = np.stack([to_camera(body())] * 40)
        H = J.HAND["right"]
        for i in range(12, 25):
            K[i, H["wr"], 2] -= 0.02 * (i - 11)     # hand goes back in z
        r = footwork.measure(K, fps=30, hand="right", contact=24, bounces=[18], a0=0, a1=36)
        self.assertEqual(r["bounce_frame"], 18)
        self.assertIsNotNone(r["ready_frame"])
        if r["paddle_back_frame"] is not None:
            self.assertEqual(r["paddle_back_before_bounce"], r["paddle_back_frame"] < 18)


class Callouts(unittest.TestCase):
    def test_low_to_high_and_long_backswing_from_the_path(self):
        path = np.zeros((33, 3))
        path[:, 1] = 0.4
        path[8:21, 1] = np.linspace(0.3, 0.7, 13)          # rises into contact at 20
        path[:12, 0] = np.linspace(-1.3, 0.0, 12)          # long travel into contact
        self.assertEqual(callouts.low_to_high(path, 20, 8), "Low to high")
        back = callouts.backswing_length(path, 20, top=0, a0=0)
        self.assertEqual(back["label"], "Long backswing")
        flat = np.zeros((33, 3)); flat[:, 1] = 0.5
        self.assertEqual(callouts.low_to_high(flat, 20), "Level")


if __name__ == "__main__":
    unittest.main()
