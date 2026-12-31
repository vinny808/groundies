"""Studio reel: the parts that can be checked without Blender or a GPU."""
import os, unittest
import numpy as np
import studio, studio_post, fitbody


class Motion(unittest.TestCase):
    def test_in_between_frames_pass_through_the_measured_ones(self):
        X = np.random.RandomState(0).rand(6, 4, 3).astype(np.float32)
        Y = studio.catmull(X, np.arange(6, dtype=np.float32))
        self.assertTrue(np.allclose(X, Y, atol=1e-5))

    def test_a_straight_line_stays_straight_between_frames(self):
        X = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((5, 2, 3), np.float32)
        self.assertAlmostEqual(float(studio.catmull(X, np.array([2.5], np.float32))[0, 0, 0]), 2.5, places=4)

    def test_smoothing_leaves_the_contact_frame_alone(self):
        V = np.random.RandomState(1).rand(9, 5, 3).astype(np.float32)
        S = studio.smooth_time(V, 4)
        self.assertTrue(np.allclose(S[4], V[4])); self.assertFalse(np.allclose(S[1], V[1]))

    def test_scene_to_blender_is_not_a_mirror(self):
        M = studio.bl(np.eye(3))                             # rows: where x, y and z go
        self.assertLess(np.linalg.det(M), 0)                 # the scene file is left-handed, Blender right-handed: handedness must flip


class Paddle(unittest.TestCase):
    def setUp(self):
        r = np.random.RandomState(2); self.joint = np.r_[np.full(30, 45), np.full(30, 80), np.full(40, 0)]
        base = r.rand(100, 3).astype(np.float32); self.V = np.stack([base + [0.1 * i, 0, 0] for i in range(5)])

    def test_an_unseen_paddle_is_carried_with_the_hand_not_dropped(self):
        g = self.V[2][:30].mean(0); pose = [[float(v) for v in g], [0, 1, 0], [0, 0, 1]]
        P, carried = studio.paddle_poses(dict(paddle_pose=[None, None, pose, None, None]), self.V, self.joint)
        self.assertEqual(carried, [0, 1, 3, 4])
        self.assertTrue(np.allclose(P[4][0] - P[2][0], [0.2, 0, 0], atol=1e-4))      # it moved exactly as the hand did
        self.assertTrue(np.allclose(P[4][1], [0, 1, 0], atol=1e-4))

    def test_no_fitted_frame_means_no_paddle(self):
        P, carried = studio.paddle_poses(dict(paddle_pose=[None] * 5), self.V, self.joint)
        self.assertIsNone(P)

    def test_a_turning_hand_turns_the_paddle(self):
        c, s = np.cos(0.5), np.sin(0.5); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        V = np.stack([self.V[0], self.V[0] @ R.T])
        P, _ = studio.paddle_poses(dict(paddle_pose=[[[0, 0, 0], [1, 0, 0], [0, 0, 1]], None]), V, self.joint)
        self.assertTrue(np.allclose(P[1][1], R @ [1, 0, 0], atol=1e-4))


class Ball(unittest.TestCase):
    def test_short_gaps_in_the_ball_track_are_joined_and_long_ones_left(self):
        b = [[0, 0, 0], None, [2, 0, 0], None, None, None, None, None, [9, 0, 0], None]
        f = studio.fill_gaps(b)
        self.assertEqual(f[1], [1.0, 0.0, 0.0]); self.assertIsNone(f[4]); self.assertIsNone(f[9])

    def test_forty_holes_none_touching(self):
        c = studio.hole_centres(); self.assertEqual(c.shape, (40, 3)); self.assertTrue(np.allclose(np.linalg.norm(c, axis=1), 1))
        d = np.linalg.norm(c[:, None] - c[None], axis=2) + np.eye(40) * 9
        self.assertGreater(d.min() * studio.BALL_R, 2 * studio.BALL_R * 0.135 * 1.2)       # centres further apart than two hole widths


class Kit(unittest.TestCase):
    def test_garments_file_matches_the_body_model(self):
        g = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_garments.npz"))
        for k in ("shirt", "shorts", "shoe", "sock", "sole", "joint"):
            self.assertEqual(len(g[k]), 18439)
        shirt, shorts, shoe = g["shirt"] > 127, g["shorts"] > 127, g["shoe"] > 127
        self.assertLess(int((shirt & shorts).sum()), 400)                   # only the untucked hem of the shirt laps the waistband
        self.assertFalse((shoe & shorts).any()); self.assertFalse((shoe & shirt).any())
        self.assertGreater(shirt.sum(), 1500); self.assertGreater(shorts.sum(), 500); self.assertGreater(shoe.sum(), 800)
        hands = (g["joint"] >= 41) & (g["joint"] < 65) | (g["joint"] >= 77) & (g["joint"] < 101)
        self.assertFalse((hands & (shirt | shorts | shoe)).any())           # hands and the head stay bare
        self.assertFalse(((g["joint"] >= 113) & shirt).any())

    def test_the_fit_build_is_one_fixed_setting(self):
        s = fitbody.fit_shape(); self.assertEqual(s.shape, (45,)); self.assertEqual(int((s != 0).sum()), len(fitbody.FIT_SHAPE))


class Words(unittest.TestCase):
    def test_an_untrusted_face_angle_is_not_shown(self):
        self.assertIsNone(studio_post.face_chip(dict(face_deg=12, face_confidence="low", face_word="open")))
        self.assertIsNone(studio_post.face_chip(dict(face_deg=None, face_confidence="good", face_word="open")))
        self.assertEqual(studio_post.face_chip(dict(face_deg=-12.4, face_confidence="good", face_word="closed")), "12\u00b0 closed")

    def test_withheld_arm_readings_are_left_off(self):
        e = dict(wrist_extension_deg=17, arm_withheld="hitting hand not clear", knee_right_deg=30, knee_confidence="ok", hand="right")
        self.assertEqual([a for a, _ in studio_post.readouts(e)], ["Right knee"])
        e = dict(wrist_extension_deg=17, wrist_forearm_rough=True)
        self.assertEqual(studio_post.readouts(e), [])

    def test_no_ball_speed_is_never_made_up(self):
        self.assertEqual(studio_post.readouts(dict(speed_mph=None, peak_hand_speed_mph=14, hand_speed_is_real=False)), [])
        self.assertEqual(studio_post.readouts(dict(speed_mph=41.6))[0], ("Ball speed", "42 mph"))

    def test_a_slow_hand_speed_is_not_shown_as_a_swing_speed(self):
        self.assertEqual(studio_post.readouts(dict(peak_hand_speed_mph=6, hand_speed_is_real=True)), [])
        self.assertEqual(studio_post.readouts(dict(peak_hand_speed_mph=19.6, hand_speed_is_real=True))[0], ("Peak hand speed", "20 mph"))

    def test_a_swing_without_a_shot_name_gets_a_plain_title(self):
        self.assertEqual(studio_post.title_for(dict(shot="swing", wing="forehand")), "Forehand swing")
        self.assertEqual(studio_post.title_for(None), "The swing")


if __name__ == "__main__":
    unittest.main()
