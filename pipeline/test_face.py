"""Checks for the paddle face reading at a hit (shotlib.face_reading). Run: python3 -m unittest test_face -v
Camera space: x right, y down, z away from the camera. Neutral is the face standing straight up and down;
open means the face that struck the ball tilts up to the sky, closed means down to the ground."""
import unittest
import numpy as np
import shotlib as SL

UP = np.array([0.0, -1.0, 0.0])


def scene(tilt_deg, hand_v, T=20, seen=True, turn_deg=0.0, hand_agrees=True):
    """A paddle held with its handle pointing along x (sideways), 3 m in front of the camera. Its camera-side face is
    tilted up by tilt_deg, then the whole paddle is turned turn_deg about the vertical. hand_v: hand velocity, m/frame."""
    t = np.radians(tilt_deg); y = np.radians(turn_deg)
    A = np.array([np.cos(y), 0.0, np.sin(y)])
    N = np.array([0.0, -np.sin(t), -np.cos(t)])                       # towards the camera, tilted up
    N = np.array([N[0] * np.cos(y) - N[2] * np.sin(y), N[1], N[0] * np.sin(y) + N[2] * np.cos(y)])
    N = SL.unit(N - A * (N @ A))
    R = dict(A=np.tile(A, (T, 1)), N=np.tile(N, (T, 1)), G=np.tile([0.0, 0.0, 3.0], (T, 1)),
             vh=np.tile(np.asarray(hand_v, float), (T, 1)), measured=np.full(T, seen))
    if hand_agrees:
        R["nhand"] = R["N"].copy()                                   # the hand's pose backs the fitted turn
    return R


class FaceReading(unittest.TestCase):
    def test_camera_side_strikes_open(self):
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30)
        self.assertEqual((r["face_confidence"], r["face_word"]), ("likely", "open"))
        self.assertAlmostEqual(r["face_deg"], 20, delta=2)
        self.assertTrue(r["face_towards_camera"])

    def test_far_side_strikes_so_same_picture_is_closed(self):
        r = SL.face_reading(scene(20, [0, 0, 0.1]), UP, 10, fps=30)
        self.assertEqual((r["face_confidence"], r["face_word"]), ("likely", "closed"))
        self.assertAlmostEqual(r["face_deg"], -20, delta=2)
        self.assertFalse(r["face_towards_camera"])

    def test_upright_is_square(self):
        self.assertEqual(SL.face_reading(scene(0, [0, 0, -0.1]), UP, 10, fps=30)["face_word"], "square")

    def test_slow_hand_and_no_ball_gives_no_reading(self):
        r = SL.face_reading(scene(20, [0, 0, -0.01]), UP, 10, fps=30)           # 0.3 m/s
        self.assertEqual(r["face_confidence"], "unsure"); self.assertIsNone(r["face_deg"]); self.assertIsNone(r["face_word"])

    def test_slow_hand_uses_the_ball(self):
        r = SL.face_reading(scene(20, [0, 0, -0.01], turn_deg=40), UP, 10, fps=30, dv=[0, -30])
        self.assertNotEqual(r["face_ball_leaves"], 0.0)

    def test_hand_and_ball_disagree_gives_no_reading(self):
        s = scene(30, [0, 0, -0.1])
        n = s["N"][10]; vv = SL.unit(s["G"][10] + s["A"][10] * 0.2); ni = (n - vv * (n @ vv))[:2]
        r = SL.face_reading(s, UP, 10, fps=30, dv=-ni * 50)                     # ball leaves from the other side
        self.assertEqual(r["face_confidence"], "unsure")

    def test_edge_first_gives_no_reading(self):
        self.assertEqual(SL.face_reading(scene(20, [0.1, 0, 0]), UP, 10, fps=30)["face_confidence"], "unsure")

    def test_outline_lost_gives_no_reading(self):
        self.assertEqual(SL.face_reading(scene(20, [0, 0, -0.1], seen=False), UP, 10, fps=30)["face_confidence"], "unsure")

    def test_nothing_settles_the_turn_gives_no_reading(self):
        """Handle sideways: tilted up or down by the same amount gives the same outline. Without the hand's pose or
        the ball to settle it, open and closed are both possible, so neither is reported."""
        r = SL.face_reading(scene(20, [0, 0, -0.1], hand_agrees=False), UP, 10, fps=30)
        self.assertEqual(r["face_confidence"], "unsure"); self.assertIsNone(r["face_deg"])

    def test_hand_pose_alone_gives_likely(self):
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30)
        self.assertEqual((r["face_confidence"], r["face_word"], r["face_turn_settled_by"]), ("likely", "open", ["hand"]))

    def test_small_tilt_is_good_either_way(self):
        r = SL.face_reading(scene(8, [0, 0, -0.1], hand_agrees=False), UP, 10, fps=30)
        self.assertEqual(r["face_confidence"], "good")


if __name__ == "__main__":
    unittest.main()
