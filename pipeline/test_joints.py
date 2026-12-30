"""Checks for joint angles (joints.py).

Angles: made-up skeletons with known angles, built by body() in a space with x right, y up, z toward the viewer, then
turned into the camera's space (x right, y down, z away: to_camera) before they are measured, because that is the space
the real keypoints are in. body() uses the same anatomical rules as joints.py, so these show the arithmetic is
consistent, not that the rules are right.

CameraSpace: arms and bodies placed by hand, joint by joint, in the camera's space from a plain description (which way
the thumb points in the picture), with no cross products and nothing taken from joints.py. These are the checks of the
rules themselves. Real hands were checked the same way with hand_anatomy_ok (see RealData, which runs only when a
shot.npz is pointed to: no real person's data is kept in this repository)."""
import os
import unittest
from unittest import mock
import numpy as np
import joints as J

UP = np.array([0.0, -1.0, 0.0])                  # camera space: y is down


def to_camera(k):
    """The same scene as the camera has it: half a turn about x, so y points down and z away from the camera."""
    return k * np.array([1.0, -1.0, -1.0])


def picture(k, px_per_m=400.0):
    return k[:, :2] * px_per_m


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
        k = to_camera(body(**kw)); return J.at_contact(np.stack([k, k, k]), 1, UP, kw.get("hand", "right"), np.stack([picture(k)] * 3))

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
        self.assertAlmostEqual(J.side_bend(to_camera(k), UP), 0, delta=0.5)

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
            q = to_camera(q); self.assertIn(word, J.at_contact(np.stack([q, q, q]), 1, UP, "right", np.stack([picture(q)] * 3))["wrist"])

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
        k = to_camera(body()); K = np.stack([k, k, k])
        for px_per_m, rough in ((150.0, True), (400.0, False)):
            k2 = np.repeat(picture(k, px_per_m)[None], 3, 0)
            r = J.at_contact(K, 1, UP, "right", k2)
            self.assertEqual(r["wrist_forearm_rough"], rough); self.assertAlmostEqual(r["hand_px"], 0.19 * px_per_m, delta=1.0)

    def test_one_jittery_frame_does_not_move_the_answer(self):
        a, b = to_camera(body(knee_l=30)), to_camera(body(knee_l=75))
        self.assertAlmostEqual(J.at_contact(np.stack([a, b, a]), 1, UP)["knee_left_deg"], 30, delta=0.5)


def placed(hand="right", thumb=(0.0, -1.0, 0.0), knuckles=(0.0, 0.0, -1.0), facing="camera"):
    """A standing player in the CAMERA's space (x right in the picture, y DOWN, z away from the camera), every joint
    written out by hand. Facing the camera their right side is on the picture's left (-x); facing away it is on the
    picture's right. The paddle arm hangs at the side with the elbow bent 90 degrees and the forearm pointing the way
    they face. thumb: the way the index knuckle lies from the little-finger knuckle. knuckles: the way the knuckles lie
    from the wrist."""
    k = np.zeros((70, 3)); fwd = -1.0 if facing == "camera" else 1.0          # facing the camera is toward -z
    rx = -1.0 if facing == "camera" else 1.0                                   # the player's right in the picture
    k[J.R_SHOULDER] = [0.2 * rx, -1.5, 5.0]; k[J.L_SHOULDER] = [-0.2 * rx, -1.5, 5.0]
    k[J.R_HIP] = [0.15 * rx, -1.0, 5.0]; k[J.L_HIP] = [-0.15 * rx, -1.0, 5.0]
    k[J.R_KNEE] = [0.15 * rx, -0.55, 5.0]; k[J.L_KNEE] = [-0.15 * rx, -0.55, 5.0]
    k[J.R_ANKLE] = [0.15 * rx, -0.1, 5.0]; k[J.L_ANKLE] = [-0.15 * rx, -0.1, 5.0]
    H = J.HAND[hand]; sx = rx if hand == "right" else -rx
    k[H["sh"]] = [0.2 * sx, -1.5, 5.0]; k[H["el"]] = [0.2 * sx, -1.2, 5.0]; wr = np.array([0.2 * sx, -1.2, 5.0 + 0.27 * fwd]); k[H["wr"]] = wr
    mid = wr + 0.09 * np.asarray(knuckles, float); t = 0.04 * np.asarray(thumb, float)
    k[H["mid"]] = mid; k[H["idx"]] = mid + t; k[H["pky"]] = mid - t
    return k


class CameraSpace(unittest.TestCase):
    """The rules themselves, on bodies placed by hand in the camera's space (y down). Nothing here is built with
    joints.py or with a cross product, so a wrong sign or a swapped left and right in joints.py cannot hide."""
    def read(self, k, hand="right", **kw):
        """The numbers straight from the geometry, and the words the table would show. (Seen from behind, a forearm
        pointing away from the camera hides its own hand, so the words there are "hidden": only the numbers are read.)"""
        r = J.at_contact(np.stack([k, k, k]), 1, UP, hand, np.stack([picture(k)] * 3), **kw)
        if r["arm_withheld"]:
            r = dict(r, **J.arm(k, hand), wrist="", forearm="")
        return r

    def words(self, r, wrist=None, forearm=None):
        if r["wrist"] or r["forearm"]:
            if wrist: self.assertIn(wrist, r["wrist"])
            if forearm: self.assertIn(forearm, r["forearm"])
            return 1
        return 0

    def test_thumb_up_is_neutral_for_either_hand_facing_either_way(self):
        for hand in ("right", "left"):
            for facing in ("camera", "away"):
                r = self.read(placed(hand, facing=facing, knuckles=(0, 0, -1 if facing == "camera" else 1)), hand)
                self.assertAlmostEqual(r["forearm_rotation_deg"], 0, delta=1); self.assertAlmostEqual(r["wrist_extension_deg"], 0, delta=1)
                self.assertAlmostEqual(r["elbow_bend_deg"], 90, delta=1)

    def test_palm_down_is_pronated_palm_up_is_supinated(self):
        """Palm down, a right hand's thumb points to the player's left and a left hand's to their right; palm up, the
        other way. Facing the camera the player's left is the picture's right (+x); facing away it is the picture's left."""
        said = 0
        for hand in ("right", "left"):
            for facing in ("camera", "away"):
                players_left = 1.0 if facing == "camera" else -1.0
                inward = players_left if hand == "right" else -players_left        # toward the middle of the body
                kn = (0, 0, -1 if facing == "camera" else 1)
                down = self.read(placed(hand, thumb=(inward, 0, 0), knuckles=kn, facing=facing), hand)
                up = self.read(placed(hand, thumb=(-inward, 0, 0), knuckles=kn, facing=facing), hand)
                self.assertAlmostEqual(down["forearm_rotation_deg"], 90, delta=1, msg=f"{hand} {facing}"); said += self.words(down, forearm="pronated")
                self.assertAlmostEqual(up["forearm_rotation_deg"], -90, delta=1, msg=f"{hand} {facing}"); said += self.words(up, forearm="supinated")
        self.assertEqual(said, 4)                                                   # both hands, facing the camera: the words were shown and checked

    def test_knuckles_toward_the_back_of_the_hand_is_extension(self):
        """Thumb up, the back of a right hand faces the player's right and of a left hand their left. Knuckles tipped
        that way are bent back (extension); tipped toward the palm, flexed."""
        said = 0
        for hand in ("right", "left"):
            for facing in ("camera", "away"):
                players_right = -1.0 if facing == "camera" else 1.0
                outward = players_right if hand == "right" else -players_right
                z = -1.0 if facing == "camera" else 1.0
                ext = self.read(placed(hand, knuckles=(0.5 * outward, 0, 0.866 * z), facing=facing), hand)
                flx = self.read(placed(hand, knuckles=(-0.5 * outward, 0, 0.866 * z), facing=facing), hand)
                self.assertAlmostEqual(ext["wrist_extension_deg"], 30, delta=1, msg=f"{hand} {facing}"); said += self.words(ext, wrist="extended")
                self.assertAlmostEqual(flx["wrist_extension_deg"], -30, delta=1, msg=f"{hand} {facing}"); said += self.words(flx, wrist="flexed")
        self.assertEqual(said, 4)

    def test_knuckles_toward_the_thumb_is_radial_deviation(self):
        r = self.read(placed("right", knuckles=(0, -0.342, -0.940)))               # thumb is up (-y): knuckles tipped up
        self.assertAlmostEqual(r["wrist_deviation_deg"], 20, delta=1)

    def test_left_and_right_knee_are_the_players_own(self):
        """Facing the camera, the player's left leg is on the picture's right. Its shin is folded back 60 degrees."""
        k = placed()
        self.assertGreater(k[J.L_KNEE][0], k[J.R_KNEE][0])                          # left leg on the picture's right
        k[J.L_ANKLE] = k[J.L_KNEE] + 0.45 * np.array([0, 0.5, 0.866])              # down and away from the camera
        r = self.read(k)
        self.assertAlmostEqual(r["knee_left_deg"], 60, delta=1); self.assertAlmostEqual(r["knee_right_deg"], 0, delta=1)

    def test_side_bend_is_toward_the_players_own_side(self):
        """Shoulders moved toward the picture's left: the player's right when they face the camera, their left when
        their back is to it."""
        for facing, word in (("camera", "right"), ("away", "left")):
            k = placed(facing=facing)
            for j in (J.L_SHOULDER, J.R_SHOULDER):
                k[j] = k[j] + [-0.5 * np.tan(np.radians(20)), 0, 0]
            r = self.read(k)
            self.assertAlmostEqual(abs(r["side_bend_deg"]), 20, delta=1); self.assertIn("to the " + word, r["side_bend"])

    def test_leaning_toward_the_camera_is_not_side_bend(self):
        k = placed()
        for j in (J.L_SHOULDER, J.R_SHOULDER):
            k[j] = k[j] + [0, 0, -0.3]
        self.assertEqual(self.read(k)["side_bend"], "upright")


class SayLess(unittest.TestCase):
    """When a number cannot be trusted the table says why, and the number is not given."""
    def read(self, k, up=UP, hand="right", px=400.0, **kw):
        return J.at_contact(np.stack([k, k, k]), 1, np.asarray(up, float), hand, np.stack([picture(k, px)] * 3), **kw)

    def test_a_floor_tilted_sideways_in_the_picture_is_not_believed(self):
        """A level camera cannot see "up" leaning 30 degrees to one side. (Seen on real clips: 31 and 50 degrees.)"""
        r = self.read(placed(), up=[np.sin(np.radians(30)), -np.cos(np.radians(30)), 0])
        self.assertIsNone(r["side_bend_deg"]); self.assertIn("floor", r["side_bend"]); self.assertAlmostEqual(r["up_sideways_tilt_deg"], 30, delta=0.5)
        self.assertIsNotNone(r["knee_left_deg"])                                    # the knees do not need the floor

    def test_a_small_sideways_tilt_is_taken_out_not_counted_as_side_bend(self):
        r = self.read(placed(), up=[np.sin(np.radians(8)), -np.cos(np.radians(8)), 0])
        self.assertAlmostEqual(r["side_bend_deg"], 0, delta=0.5); self.assertEqual(r["side_bend"], "upright")

    def test_a_camera_looking_down_still_gives_side_bend(self):
        p = np.radians(25); r = self.read(placed(), up=[0, -np.cos(p), -np.sin(p)])
        self.assertIsNotNone(r["side_bend_deg"])

    def test_forearm_rotation_is_withheld_on_a_small_hand_but_the_wrist_is_kept(self):
        k = placed(thumb=(1, 0, 0))                                                # palm down
        small, big = self.read(k, px=150.0), self.read(k, px=400.0)
        self.assertIsNone(small["forearm_rotation_deg"]); self.assertIn("too small", small["forearm"]); self.assertEqual(small["wrist"], "neutral")
        self.assertAlmostEqual(big["forearm_rotation_deg"], 90, delta=1)

    def test_a_coin_toss_between_the_hands_withholds_the_arm(self):
        for share in (0.46, 0.5, float("nan")):
            r = self.read(placed(), hand_share=share)
            self.assertEqual((r["wrist"], r["forearm"]), ("hitting hand not clear",) * 2)
            self.assertTrue(all(r[key] is None for key in ("elbow_bend_deg", "wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg")))
            self.assertIsNotNone(r["knee_right_deg"])
        for share in (0.06, 1.0, None):
            self.assertIsNone(self.read(placed(), hand_share=share)["arm_withheld"])

    def test_a_hand_behind_the_body_is_not_read(self):
        """Back to the camera with the paddle hand in front of the stomach: the camera cannot see it."""
        k = placed(facing="away"); H = J.HAND["right"]
        move = np.array([-0.2, 0, 0.1])                                            # in over the trunk, and beyond it
        for j in (H["wr"], H["idx"], H["pky"], H["mid"]):
            k[j] = k[j] + move
        r = self.read(k)
        self.assertEqual(r["wrist"], "hand hidden by the body"); self.assertIsNone(r["wrist_extension_deg"]); self.assertIsNotNone(r["elbow_bend_deg"])
        k = placed(facing="camera")                                                # the same hand in front of the body, toward the camera
        for j in (H["wr"], H["idx"], H["pky"], H["mid"]):
            k[j] = k[j] + [0.2, 0, 0]
        self.assertIsNone(self.read(k)["arm_withheld"])
        k = placed(facing="away")                                                  # held out to the side: in plain view
        for j in (H["el"], H["wr"], H["idx"], H["pky"], H["mid"]):
            k[j] = k[j] + [0.25, 0, 0]
        self.assertIsNone(self.read(k)["arm_withheld"])


class Anatomy(unittest.TestCase):
    """hand_anatomy_ok is the check run on real hands. Here: it passes a hand whose fingers curl to the palm, and
    fails when left and right are swapped or the knuckles are numbered the wrong way round."""
    def hand(self, hand="right"):
        k = placed(hand); H = J.HAND[hand]; w0 = H["wr"] - 20
        palm = np.array([1.0, 0, 0]) if hand == "right" else np.array([-1.0, 0, 0])     # facing the camera, thumb up: a right palm faces the picture's right
        for t in (4, 8, 12, 16):                                                   # each finger: knuckle at w0+t+3, tip at w0+t
            base = k[H["mid"]] + [0, 0.012 * (t - 10) / 4, 0]
            k[w0 + t + 3] = base; k[w0 + t] = base + [0, 0, -0.03] + 0.05 * palm
        k[H["idx"]] = k[w0 + 7]; k[H["pky"]] = k[w0 + 19]
        k[w0 + 3] = k[H["wr"]] + [0, -0.03, -0.02]; k[w0] = k[w0 + 3] + [0, -0.02, -0.04] + 0.02 * palm      # thumb: from the upper (thumb) side
        return k

    def test_numbering_matches_the_module(self):
        for hand in ("right", "left"):
            H = J.HAND[hand]; w0 = H["wr"] - 20
            self.assertEqual((w0 + 7, w0 + 11, w0 + 19), (H["idx"], H["mid"], H["pky"]))

    def test_a_proper_hand_passes_and_a_mirrored_or_misnumbered_one_fails(self):
        for hand in ("right", "left"):
            k = self.hand(hand); self.assertEqual(J.hand_anatomy_ok(k, hand), (True, True))
            m = k * np.array([-1.0, 1, 1])                                         # a mirror image is the other hand
            self.assertFalse(J.hand_anatomy_ok(m, hand)[0])
        with mock.patch.dict(J.HAND["right"], idx=J.HAND["right"]["pky"], pky=J.HAND["right"]["idx"]):
            self.assertEqual(J.hand_anatomy_ok(self.hand("right"), "right"), (False, False))


@unittest.skipUnless(os.environ.get("GROUNDIES_REAL_NPZ"), "set GROUNDIES_REAL_NPZ to one or more shot.npz files (separated by ':') to check real hands")
class RealData(unittest.TestCase):
    """Real keypoints, never kept here. On the four clips this was first run on (706 frames, both hands) every hand passed."""
    def test_real_hands_agree_with_the_modules_left_right_and_palm_side(self):
        for path in os.environ["GROUNDIES_REAL_NPZ"].split(":"):
            Z = np.load(path); K = Z["pred_keypoints_3d"].astype(float) + Z["pred_cam_t"].astype(float)[:, :, None, :]
            for hand in ("right", "left"):
                ok = np.array([J.hand_anatomy_ok(k, hand) for k in K.reshape(-1, 70, 3)])
                self.assertGreater(ok[:, 0].mean(), 0.95, f"{path} {hand}: fingers on the back of the hand"); self.assertGreater(ok[:, 1].mean(), 0.95, f"{path} {hand}: thumb on the wrong side")

    def test_real_knees_and_elbows_are_possible_angles(self):
        for path in os.environ["GROUNDIES_REAL_NPZ"].split(":"):
            Z = np.load(path); K = Z["pred_keypoints_3d"].astype(float).reshape(-1, 70, 3)
            for k in K[::5]:
                for a, b, c in ((J.L_HIP, J.L_KNEE, J.L_ANKLE), (J.R_HIP, J.R_KNEE, J.R_ANKLE), (J.L_SHOULDER, J.L_ELBOW, 62), (J.R_SHOULDER, J.R_ELBOW, 41)):
                    self.assertLess(J.bend(k[a], k[b], k[c]), 165)


if __name__ == "__main__":
    unittest.main()
