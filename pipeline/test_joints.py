"""Checks for joint angles (joints.py) on made-up skeletons with known angles. Space: x right, y up, z toward the viewer."""
import unittest
import numpy as np
import joints as J

UP = np.array([0.0, 1.0, 0.0])


def rot(axis, deg):
    a = np.radians(deg); x, y, z = J.unit(np.asarray(axis, float)); c, s = np.cos(a), np.sin(a)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def body(knee_l=0.0, knee_r=0.0, lean=0.0, elbow=90.0, ext=0.0, dev=0.0, pron=0.0, hand="right"):
    """A player facing the viewer (+z). Their right is the viewer's left (-x). Angles as joints.py defines them."""
    k = np.zeros((70, 3)); s = -1.0 if hand == "right" else 1.0
    k[J.L_HIP] = [0.15, 1.0, 0]; k[J.R_HIP] = [-0.15, 1.0, 0]
    for hip, kn, an, ang in ((J.L_HIP, J.L_KNEE, J.L_ANKLE, knee_l), (J.R_HIP, J.R_KNEE, J.R_ANKLE, knee_r)):
        k[kn] = k[hip] + [0, -0.45, 0.0]; k[an] = k[kn] + rot([1, 0, 0], -ang) @ np.array([0, -0.45, 0.0])
    mid = np.array([0.0, 1.0, 0.0]); R = rot([0, 0, 1], lean)          # +lean about +z tips the trunk toward -x: the player's right
    k[J.L_SHOULDER] = mid + R @ np.array([0.2, 0.5, 0]); k[J.R_SHOULDER] = mid + R @ np.array([-0.2, 0.5, 0])
    H = J.HAND[hand]; sh = k[H["sh"]]; el = sh + [0, -0.3, 0]; k[H["el"]] = el
    f = rot([1, 0, 0], -elbow) @ np.array([0, -1.0, 0])                 # elbow bent forward by `elbow`
    wr = el + f * 0.27; k[H["wr"]] = wr
    u = J.unit(el - sh); r0 = J.unit(-(u - f * (u @ f)))                # neutral thumb side
    r = rot(f, -pron * (1.0 if hand == "right" else -1.0)) @ r0         # pronation: + turns the palm down
    d = np.cross(f, r) * (1.0 if hand == "right" else -1.0)       # back of the hand, worked out here from anatomy, not copied from joints.py
    h = J.unit(np.cos(np.radians(ext)) * np.cos(np.radians(dev)) * f + np.sin(np.radians(ext)) * d + np.sin(np.radians(dev)) * r)
    knuck = wr + h * 0.09; k[H["idx"]] = knuck + r * 0.04; k[H["pky"]] = knuck - r * 0.04; k[H["mid"]] = knuck
    return k


class Angles(unittest.TestCase):
    def one(self, **kw):
        k = body(**kw); return J.at_contact(np.stack([k, k, k]), 1, UP, kw.get("hand", "right"))

    def test_knees(self):
        r = self.one(knee_l=40, knee_r=15)
        self.assertAlmostEqual(r["knee_left_deg"], 40, delta=0.5); self.assertAlmostEqual(r["knee_right_deg"], 15, delta=0.5)
        self.assertAlmostEqual(r["knee_deepest_deg"], 40, delta=0.5)

    def test_side_bend_has_a_side_and_ignores_leaning_forward(self):
        self.assertAlmostEqual(self.one(lean=20)["side_bend_deg"], 20, delta=0.5); self.assertIn("to the right", self.one(lean=20)["side_bend"])
        self.assertAlmostEqual(self.one(lean=-12)["side_bend_deg"], -12, delta=0.5); self.assertIn("to the left", self.one(lean=-12)["side_bend"])
        k = body(); fwd = rot([1, 0, 0], 30)
        for j in (J.L_SHOULDER, J.R_SHOULDER):
            k[j] = np.array([0, 1.0, 0]) + fwd @ (k[j] - [0, 1.0, 0])
        self.assertAlmostEqual(J.side_bend(k, UP), 0, delta=0.5)

    def test_wrist_extension_and_flexion(self):
        for hand in ("right", "left"):
            self.assertAlmostEqual(self.one(ext=30, hand=hand)["wrist_extension_deg"], 30, delta=0.5)
            r = self.one(ext=-25, hand=hand); self.assertAlmostEqual(r["wrist_extension_deg"], -25, delta=0.5); self.assertIn("flexed", r["wrist"])

    def test_extension_is_toward_the_back_of_the_hand(self):
        """Palm down on a table in front of the player: lifting the knuckles is extension."""
        k = body(elbow=90, pron=90, ext=30); H = J.HAND["right"]
        self.assertGreater(0.5 * (k[H["idx"]] + k[H["pky"]])[1], k[H["wr"]][1])

    def test_handshake_position_right_hand_back_of_hand_faces_the_players_right(self):
        """Right arm, elbow at the side bent 90 deg, thumb up. The player faces +z, so their right is -x. Tilting the
        knuckles toward -x is extension; toward +x (the palm side) is flexion."""
        k = body(elbow=90); H = J.HAND["right"]; wr = k[H["wr"]]
        for dx, word in ((-0.05, "extended"), (0.05, "flexed")):
            q = k.copy()
            for j in (H["idx"], H["pky"], H["mid"]):
                q[j] = q[j] + [dx, 0, 0]
            self.assertIn(word, J.at_contact(np.stack([q, q, q]), 1, UP, "right")["wrist"])

    def test_wrist_deviation(self):
        self.assertAlmostEqual(self.one(dev=15)["wrist_deviation_deg"], 15, delta=0.5)

    def test_pronation_and_supination_both_hands(self):
        for hand in ("right", "left"):
            self.assertAlmostEqual(self.one(pron=60, hand=hand)["forearm_rotation_deg"], 60, delta=0.5)
            r = self.one(pron=-45, hand=hand); self.assertAlmostEqual(r["forearm_rotation_deg"], -45, delta=0.5); self.assertIn("supinated", r["forearm"])

    def test_pronated_means_palm_down(self):
        """Elbow at the side bent 90 deg, fully pronated: the back of the hand faces up."""
        for hand in ("right", "left"):
            k = body(elbow=90, pron=90, hand=hand); H = J.HAND[hand]
            f = J.unit(k[H["wr"]] - k[H["el"]]); across = k[H["idx"]] - k[H["pky"]]; r = J.unit(across - f * (across @ f))
            back = np.cross(f, r) * (1.0 if hand == "right" else -1.0)
            self.assertGreater(back[1], 0.95)

    def test_straight_arm_gives_no_forearm_rotation(self):
        r = self.one(elbow=10, pron=40); self.assertIsNone(r["forearm_rotation_deg"]); self.assertIn("too straight", r["forearm"])

    def test_small_hand_is_marked_rough(self):
        """Rough when the hand is small in the picture, however it is turned: judged from the body's scale."""
        k = body(); K = np.stack([k, k, k])
        for px_per_m, rough in ((150.0, True), (400.0, False)):
            k2 = np.repeat((k[:, :2] * px_per_m)[None], 3, 0)
            r = J.at_contact(K, 1, UP, "right", k2)
            self.assertEqual(r["wrist_forearm_rough"], rough); self.assertAlmostEqual(r["hand_px"], 0.19 * px_per_m, delta=1.0)

    def test_one_jittery_frame_does_not_move_the_answer(self):
        a, b = body(knee_l=30), body(knee_l=75)
        self.assertAlmostEqual(J.at_contact(np.stack([a, b, a]), 1, UP)["knee_left_deg"], 30, delta=0.5)


if __name__ == "__main__":
    unittest.main()
