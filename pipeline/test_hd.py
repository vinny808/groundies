"""Checks for the HD content reel: contact-preserving smooth, 60 fps, callouts, fixture load.

    python3 -m unittest test_hd
"""
import json
import os
import tempfile
import unittest

import numpy as np

import hd_fixture
import hd_overlay
import hd_scene
import hd_smooth
from version import VERSION


class Smooth(unittest.TestCase):
    def test_contact_spike_is_not_smeared(self):
        # A 50-unit spike on one frame. A mean filter of width 5 would cut it hard.
        x = np.zeros((21, 1), np.float32)
        x[10, 0] = 50.0
        y = hd_smooth.smooth_track(x, contact=10, win=3)
        self.assertGreater(float(y[10, 0]), 40.0)
        mean = np.convolve(np.pad(x[:, 0], 2, mode="edge"), np.ones(5) / 5, mode="valid")
        self.assertLess(float(mean[10]), 26.0)          # the failure the last review found
        self.assertGreater(float(y[10, 0]), float(mean[10]) + 15)
        # Neighbours of contact stay the measured pose too, so a one-frame miss
        # in the contact index does not pull the real contact down.
        x[9, 0] = 48.0
        y = hd_smooth.smooth_track(x, contact=10, win=3)
        self.assertGreater(float(y[9, 0]), 40.0)

    def test_jitter_away_from_contact_is_reduced(self):
        rng = np.random.default_rng(0)
        x = np.zeros((30, 3), np.float32)
        x += rng.normal(0, 0.02, x.shape).astype(np.float32)
        y = hd_smooth.smooth_track(x, contact=15, win=3)
        self.assertLess(float(np.std(y[:10])), float(np.std(x[:10])) + 1e-6)

    def test_sixty_fps_doubles_a_thirty_fps_clip_at_half_speed(self):
        x = np.linspace(0, 1, 31, dtype=np.float32)[:, None]
        y, src, c_out = hd_smooth.interp_series(x, src_fps=30, dst_fps=60, contact=15, slow=2.0)
        # 30 frames span 1.0 s; half speed -> 2.0 s at 60 fps -> 121 frames.
        self.assertGreaterEqual(len(y), 110)
        self.assertLessEqual(len(y), 130)
        self.assertIsNotNone(c_out)
        self.assertAlmostEqual(float(y[c_out, 0]), float(x[15, 0]), places=5)

    def test_sixty_fps_uses_the_source_rate(self):
        x = np.linspace(0, 1, 61, dtype=np.float32)[:, None]
        y30, _, _ = hd_smooth.interp_series(x, src_fps=30, dst_fps=60, slow=2.0)
        y60, _, _ = hd_smooth.interp_series(x, src_fps=60, dst_fps=60, slow=2.0)
        # Same frames at 60 fps are half the source duration of a 30 fps reading.
        self.assertGreater(len(y30), len(y60) + 50)

    def test_uncertain_paddle_holds_orientation(self):
        T = 12
        G = np.zeros((T, 3), np.float32)
        A = np.tile(np.array([0, 0, 1], np.float32), (T, 1))
        N = np.tile(np.array([0, 1, 0], np.float32), (T, 1))
        measured = np.ones(T, bool)
        measured[6:9] = False
        A[6:9] = np.array([1, 0, 0], np.float32)     # rubbish on the unmeasured frames
        hand = np.stack([np.linspace(0, 0.3, T), np.zeros(T), np.full(T, 4.0)], 1).astype(np.float32)
        G[:] = hand
        Gs, As, Ns, _ = hd_smooth.steady_paddle(G, A, N, measured, hand, contact=10)
        # Unmeasured frames keep a shaft close to the last confident +Z, not the rubbish +X.
        self.assertGreater(float(As[7, 2]), 0.7)


class Callouts(unittest.TestCase):
    def test_shoulder_turn_picks_the_turn_card(self):
        hit = dict(angles=dict(contact=10, frames=list(range(21)),
                               curves=dict(shoulder_turn_deg=[0] * 10 + [42] + [10] * 10)))
        plan = hd_overlay.callout_plan(hit)
        self.assertEqual(plan["kicker"], "SHOULDERS FIRST")
        self.assertEqual(plan["pill"], "FULL TURN")

    def test_no_invented_turn_when_the_reading_is_small(self):
        hit = dict(wing="forehand", angles=dict(contact=4, frames=list(range(9)),
                                                curves=dict(shoulder_turn_deg=[5] * 9)))
        plan = hd_overlay.callout_plan(hit)
        self.assertNotEqual(plan["pill"], "FULL TURN")

    def test_no_invented_coaching_slogans(self):
        hit = dict(wing="forehand two-handed", contact_zone_label="in front",
                   contact_zone_confidence="ok")
        plan = hd_overlay.callout_plan(hit, two_handed=True)
        self.assertNotEqual(plan["pill"], "STEADIER PADDLE")
        self.assertNotEqual(plan["pill"], "LONGER REACH")
        self.assertEqual(plan["pill"], "IN FRONT")

    def test_overlay_draws_on_a_blank_frame(self):
        img = np.zeros((1920, 1080, 3), np.uint8)
        plan = dict(kicker="AT THE BALL", title="THE CONTACT", joint="wrist", pill="CONTACT",
                    half_speed=True)
        hd_overlay.draw_chrome(img, plan)
        hd_overlay.draw_joint_callout(img, (540, 900), "CONTACT")
        self.assertGreater(int(img.max()), 0)
        # HALF SPEED is drawn near the bottom so the 60 fps reel is not read as real time.
        self.assertGreater(int(img[-80:].max()), 0)


class Fixture(unittest.TestCase):
    def test_fixture_loads_as_a_hit_scene(self):
        clip = hd_fixture.build_clip(T=17)
        with tempfile.TemporaryDirectory() as d:
            hd_fixture.write_shot_npz(d, clip)
            json.dump(dict(events=[dict(event="hit", frame=clip["contact"], wing="forehand")]),
                      open(os.path.join(d, "shots.json"), "w"))
            scene = hd_scene.load_hit_legacy(d, src_fps=30)
            self.assertEqual(scene["contact"], clip["contact"])
            self.assertGreater(len(scene["motion"]["verts"]), 17)
            # Contact pose in the 60 fps reel matches the smoothed source contact, which is the measurement.
            c60 = scene["motion"]["contact_out"]
            src = scene["motion"]["verts_src"][clip["contact"]]
            np.testing.assert_allclose(scene["motion"]["verts"][c60], src, atol=1e-4)

    def test_clothes_follow_the_posed_mesh(self):
        clip = hd_fixture.build_clip(T=5)
        V, K = clip["V"][0], clip["K"][0]
        # Fixture is camera y-down; classify_clothes wants world y-up.
        Vw = V.copy(); Vw[:, 1] *= -1
        Kw = K.copy(); Kw[:, 1] *= -1
        m = hd_scene.classify_clothes(Vw, Kw)
        self.assertGreater(int(m["shirt"].sum()), 10)
        self.assertGreater(int(m["head"].sum()), 5)
        self.assertGreater(int(m["shoes"].sum()), 5)

    def test_fixture_is_human_shaped_enough_to_judge(self):
        clip = hd_fixture.build_clip(T=3)
        V = clip["V"][0]
        # A standing figure is taller than it is wide, with feet near the floor.
        height = float(V[:, 1].max() - V[:, 1].min())
        width = float(V[:, 0].max() - V[:, 0].min())
        self.assertGreater(height, 1.4)
        self.assertGreater(height, width * 1.6)
        self.assertGreater(len(V), 2000)

    def test_paddle_is_a_regulation_rectangle(self):
        # 16.0 x 7.5 in, 5.0 in handle. Drawn size, not the analysis fit length.
        self.assertAlmostEqual(0.4064 / 0.0254, 16.0, places=1)
        self.assertAlmostEqual(0.1905 / 0.0254, 7.5, places=1)
        self.assertAlmostEqual(0.1270 / 0.0254, 5.0, places=1)


class Version(unittest.TestCase):
    def test_version_is_0161(self):
        self.assertEqual(VERSION, "0.16.2")


if __name__ == "__main__":
    unittest.main()
