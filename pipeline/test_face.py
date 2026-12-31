"""Checks for the paddle face reading at a hit (shotlib.face_reading, contact_frame, and fit_paddle's outline check).
Run: python3 -m unittest test_face -v
Camera space: x right, y down, z away from the camera. Neutral is the face standing straight up and down;
open means the face that struck the ball tilts up to the sky, closed means down to the ground.

Two kinds of check. `scene` hands face_reading a made-up fit directly, to pin down each rule. `drawn` goes the whole way:
a paddle of known angle is drawn into outlines, fitted by fit_paddle, and read, so the signs are checked end to end
without reusing face_reading's own arithmetic. Neither is a real paddle filmed at a known angle; that is still to do."""
import unittest
import numpy as np
import cv2
import shotlib as SL

UP = np.array([0.0, -1.0, 0.0])


def scene(tilt_deg, hand_v, T=20, seen=True, turn_deg=0.0, flip_stored_normal=False):
    """A paddle held with its handle pointing along x (sideways), 3 m in front of the camera. Its camera-side face is
    tilted up by tilt_deg, then the whole paddle is turned turn_deg about the vertical. hand_v: hand velocity, m/frame.
    Seen like this, tilted up and tilted down by the same amount give the same outline."""
    t = np.radians(tilt_deg); y = np.radians(turn_deg)
    A = np.array([np.cos(y), 0.0, np.sin(y)])
    N = np.array([0.0, -np.sin(t), -np.cos(t)])                       # towards the camera, tilted up
    N = np.array([N[0] * np.cos(y) - N[2] * np.sin(y), N[1], N[0] * np.sin(y) + N[2] * np.cos(y)])
    N = SL.unit(N - A * (N @ A))
    if flip_stored_normal:
        N = -N                                                       # the fit may store either face's normal
    return dict(A=np.tile(A, (T, 1)), N=np.tile(N, (T, 1)), G=np.tile([0.0, 0.0, 3.0], (T, 1)),
                vh=np.tile(np.asarray(hand_v, float), (T, 1)), measured=np.full(T, seen), nhand=np.tile(N, (T, 1)))


BALL_UP, BALL_DOWN = [0, -30], [0, 30]                               # the ball's change of velocity in the picture (y is down)


class FaceReading(unittest.TestCase):
    def test_camera_side_strikes_open(self):
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30, dv=BALL_UP)
        self.assertEqual((r["face_confidence"], r["face_word"]), ("likely", "open"))
        self.assertAlmostEqual(r["face_deg"], 20, delta=2)
        self.assertTrue(r["face_towards_camera"])

    def test_far_side_strikes_so_same_picture_is_closed(self):
        r = SL.face_reading(scene(20, [0, 0, 0.1]), UP, 10, fps=30, dv=BALL_DOWN)
        self.assertEqual((r["face_confidence"], r["face_word"]), ("likely", "closed"))
        self.assertAlmostEqual(r["face_deg"], -20, delta=2)
        self.assertFalse(r["face_towards_camera"])

    def test_which_normal_the_fit_stored_does_not_matter(self):
        a = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30, dv=BALL_UP)
        b = SL.face_reading(scene(20, [0, 0, -0.1], flip_stored_normal=True), UP, 10, fps=30, dv=BALL_UP)
        self.assertEqual((a["face_deg"], a["face_word"], a["face_towards_camera"]), (b["face_deg"], b["face_word"], b["face_towards_camera"]))
        self.assertTrue(b["face_towards_camera"])

    def test_upright_is_square(self):
        self.assertEqual(SL.face_reading(scene(0, [0, 0, -0.1]), UP, 10, fps=30)["face_word"], "square")

    def test_slow_hand_and_no_ball_gives_no_reading(self):
        r = SL.face_reading(scene(20, [0, 0, -0.01]), UP, 10, fps=30)           # 0.3 m/s
        self.assertEqual(r["face_confidence"], "unsure"); self.assertIsNone(r["face_deg"]); self.assertIsNone(r["face_word"])

    def test_slow_hand_ball_alone_names_the_side_but_only_as_about(self):
        """The ball left upwards in the picture, so whichever way the paddle is turned the face it left from tilts up."""
        r = SL.face_reading(scene(20, [0, 0, -0.01]), UP, 10, fps=30, dv=BALL_UP)
        self.assertEqual((r["face_confidence"], r["face_word"]), ("likely", "open"))
        self.assertAlmostEqual(r["face_deg"], 20, delta=2)
        self.assertEqual(r["face_leads_swing"], 0.0)

    def test_hand_and_ball_disagree_gives_no_reading(self):
        s = scene(30, [0, 0, -0.1], turn_deg=40)
        n = s["N"][10]; vv = SL.unit(s["G"][10] + s["A"][10] * 0.2); ni = (n - vv * (n @ vv))[:2]
        n2 = n - 2 * (n @ SL.unit(np.cross(s["A"][10], vv))) * SL.unit(np.cross(s["A"][10], vv)); ni2 = (n2 - vv * (n2 @ vv))[:2]
        dv = -(SL.unit(ni) + SL.unit(ni2)) * 50                                  # away from the leading face for both turns
        r = SL.face_reading(s, UP, 10, fps=30, dv=dv)
        self.assertEqual(r["face_confidence"], "unsure")

    def test_edge_first_gives_no_reading(self):
        self.assertEqual(SL.face_reading(scene(20, [0.1, 0, 0]), UP, 10, fps=30)["face_confidence"], "unsure")

    def test_outline_lost_gives_no_reading(self):
        self.assertEqual(SL.face_reading(scene(20, [0, 0, -0.1], seen=False), UP, 10, fps=30, dv=BALL_UP)["face_confidence"], "unsure")

    def test_outline_not_the_paddle_gives_no_reading(self):
        s = scene(20, [0, 0, -0.1]); s["ok"] = np.zeros(20, bool)
        r = SL.face_reading(s, UP, 10, fps=30, dv=BALL_UP)
        self.assertEqual((r["face_confidence"], r["face_outline_ok"], r["face_deg"]), ("unsure", False, None))
        s["ok"][10] = True                                                        # one good frame on its own is not enough
        self.assertEqual(SL.face_reading(s, UP, 10, fps=30, dv=BALL_UP)["face_confidence"], "unsure")
        s["ok"][11] = True
        self.assertEqual(SL.face_reading(s, UP, 10, fps=30, dv=BALL_UP)["face_confidence"], "likely")

    def test_tilted_up_or_down_looks_the_same_so_hand_alone_gives_no_reading(self):
        """Handle sideways: tilted up or down by the same amount gives the same outline. The hand's pose was already
        used to pick the fitted turn, so it does not count as a second opinion. Versions up to the first 0.7.0 said
        'about 20 deg open' here."""
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30)
        self.assertEqual(r["face_confidence"], "unsure"); self.assertIsNone(r["face_deg"])

    def test_small_tilt_either_side_of_upright_is_about_square(self):
        r = SL.face_reading(scene(8, [0, 0, -0.1]), UP, 10, fps=30)             # +8 or -8: not told apart, both near upright
        self.assertEqual((r["face_confidence"], r["face_word"], r["face_text"]), ("likely", "square", "face about square"))

    def test_good_needs_hand_and_ball(self):
        s = scene(25, [0, 0.03, -0.1], turn_deg=0)
        s["A"][:] = SL.unit(np.array([0.2, -0.9, 0.3])); n = SL.unit(np.array([0.9, 0.3, -0.3])); n = SL.unit(n - s["A"][0] * (n @ s["A"][0]))
        s["N"][:] = n; s["nhand"][:] = n; s["vh"][:] = n * 0.1                   # nearly edge-on to the camera: the two turns are close
        vv = SL.unit(s["G"][10] + s["A"][10] * 0.2); dv = (n - vv * (n @ vv))[:2] * 50
        both = SL.face_reading(s, UP, 10, fps=30, dv=dv); hand_only = SL.face_reading(s, UP, 10, fps=30)
        self.assertLessEqual(abs(both["face_deg"] - both["face_other_reading_deg"]), 20)
        self.assertEqual((both["face_confidence"], hand_only["face_confidence"]), ("good", "likely"))

    def test_side_that_hangs_on_the_hands_depth_speed_is_not_named(self):
        """Hand moving mostly down the picture and a little towards the camera: which face leads flips if the depth
        speed is halved, and depth is what a single camera knows least. No ball, so no reading."""
        v = np.array([0, 0.1, -0.07]); s = scene(20, v); n = s["N"][10]
        self.assertGreaterEqual(abs(n @ SL.unit(v)), SL.SIDE_MIN)                # taken at face value the hand would have named a side
        self.assertLess((n @ SL.unit(v * [1, 1, 0.5])) * (n @ SL.unit(v)), 0)
        r = SL.face_reading(s, UP, 10, fps=30)
        self.assertEqual((r["face_confidence"], r["face_leads_swing"]), ("unsure", 0.0))

    def test_two_estimates_of_up_must_agree(self):
        tip = lambda deg: np.array([0.0, -np.cos(np.radians(deg)), -np.sin(np.radians(deg))])
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30, dv=BALL_UP, up_alt=tip(6))
        self.assertEqual(r["face_confidence"], "likely"); self.assertAlmostEqual(r["face_up_spread_deg"], 6, delta=0.5)
        self.assertAlmostEqual(abs(r["face_deg"] - 20), 3, delta=1.1)             # read against the middle of the two
        r = SL.face_reading(scene(20, [0, 0, -0.1]), UP, 10, fps=30, dv=BALL_UP, up_alt=tip(25))
        self.assertEqual(r["face_confidence"], "unsure"); self.assertIsNone(r["face_deg"])

    def test_up_does_not_matter_when_the_face_points_across_the_picture(self):
        s = scene(0, [0.1, 0, 0]); s["A"][:] = [0, -1, 0]; s["N"][:] = [1, 0, 0]; s["nhand"][:] = [1, 0, 0]
        r = SL.face_reading(s, UP, 10, fps=30, dv=[30, 0], up_alt=np.array([0.0, -np.cos(0.5), -np.sin(0.5)]))
        self.assertEqual((r["face_word"], r["face_up_spread_deg"]), ("square", 0.0))


class ContactFrame(unittest.TestCase):
    def path(self, bend=10, T=20):
        b = np.array([[100 + 12.0 * min(i, bend) - 9.0 * max(0, i - bend), 200 + 2.0 * i] for i in range(T)])
        return b

    def test_moves_to_the_sharp_bend(self):
        self.assertEqual(SL.contact_frame(self.path(10), 13), 10)

    def test_stays_when_already_on_it_or_no_ball(self):
        self.assertEqual(SL.contact_frame(self.path(10), 10), 10)
        self.assertEqual(SL.contact_frame(np.full((20, 2), np.nan), 13), 13)
        straight = np.array([[100 + 5.0 * i, 200.0] for i in range(20)])
        self.assertEqual(SL.contact_frame(straight, 13), 13)

    def test_bridges_a_missing_frame(self):
        b = self.path(10); b[11] = np.nan
        self.assertEqual(SL.contact_frame(b, 13), 10)


def drawn(tilt_deg, yaw_deg, mirror=False, depth=4.0, T=31, f=1400.0, W=1280, H=720, speed=0.06):
    """Body keypoints and paddle outlines for a paddle whose striking face is tilted up by tilt_deg and turned yaw_deg
    about the vertical, swung level the way that face points. mirror: the same seen from the other side, so the
    striking face is the far one for one of the pair. Returns what fit_paddle takes, and the striking normal."""
    t = np.radians(tilt_deg); y = np.radians(yaw_deg)
    N = np.array([np.cos(t), -np.sin(t), 0.0]); A = np.array([-np.sin(t), -np.cos(t), 0.0])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]); N = Ry @ N; A = Ry @ A
    if mirror:
        N = N * [1, 1, -1.0]; A = A * [1, 1, -1.0]
    v = SL.unit(N * [1, 0, 1.0]) * speed
    K = np.zeros((T, 70, 3)); masks = np.zeros((T, H // 2, W // 2), bool); h = SL.HANDS["right"]
    for i in range(T):
        G = np.array([0.0, 0.0, depth]) + v * (i - T // 2)
        K[i] = G + [0, 0.3, 0]; K[i, SL.HANDS["left"]["fingers"]] = G + [-0.6, 0.3, 0]
        K[i, h["fingers"]] = G; K[i, h["idx"]] = G + A * 0.04; K[i, h["pky"]] = G - A * 0.04
        K[i, h["mid"]] = G + A * 0.013; K[i, h["ring"]] = G - A * 0.013; K[i, h["wr"]] = G - np.cross(N, A) * 0.08
        pm = np.zeros((H // 2, W // 2), np.uint8)
        for poly in SL.paddle_geometry(G, A, N):
            cv2.fillPoly(pm, [np.round(np.stack([f * poly[:, 0] / poly[:, 2] + W / 2, f * poly[:, 1] / poly[:, 2] + H / 2], 1) / 2).astype(np.int32)], 1)
        masks[i] = pm.astype(bool)
    return K, masks, f, W, H, N


def read(K, masks, f, W, H, N, fh=15):
    dv = N[:2] * 40                                                    # the ball leaves along the striking face's normal
    R = SL.fit_paddle(K, masks, f, W, H, pins={q: dv for q in range(fh - 2, fh + 3)})
    return R, SL.face_reading(R, UP, fh, 30, dv)


class DrawnPaddle(unittest.TestCase):
    def test_known_angles_come_back_close_up(self):
        for tilt in (-30, -10, 0, 15, 35):
            for yaw in (-60, -30, 20, 50):
                for mirror in (False, True):
                    R, r = read(*drawn(tilt, yaw, mirror))
                    self.assertIn(r["face_confidence"], ("good", "likely"), (tilt, yaw, mirror, r["face_why"]))
                    self.assertTrue(r["face_outline_ok"])
                    self.assertLessEqual(abs(r["face_deg"] - tilt), 8, (tilt, yaw, mirror))
                    self.assertEqual(r["face_towards_camera"], bool(N_towards_camera(R, r, drawn(tilt, yaw, mirror)[5])))

    def test_known_angles_at_the_size_of_a_far_court_paddle(self):
        """About 40 pixels long, as in the broadcast clips. Most are read, none is called better than 'about', and none
        is more than 15 degrees out."""
        got = 0
        for tilt in (-30, -10, 0, 15, 35):
            for yaw in (-60, -30, 20, 50):
                for mirror in (False, True):
                    R, r = read(*drawn(tilt, yaw, mirror, depth=14.0))
                    self.assertNotEqual(r["face_confidence"], "good")
                    if r["face_deg"] is not None:
                        got += 1; self.assertLessEqual(abs(r["face_deg"] - tilt), 15, (tilt, yaw, mirror))
        self.assertGreaterEqual(got, 30)

    def test_outline_on_the_hand_instead_of_the_paddle_gives_no_reading(self):
        K, masks, f, W, H, N = drawn(15, 20)
        for i in range(13, 18):
            G = K[i, SL.HANDS["right"]["fingers"]].mean(0); pm = np.zeros(masks.shape[1:], np.uint8)
            cv2.circle(pm, (int((f * G[0] / G[2] + W / 2) / 2), int((f * G[1] / G[2] + H / 2) / 2)), 9, 1, -1); masks[i] = pm.astype(bool)
        R, r = read(K, masks, f, W, H, N)
        self.assertEqual((r["face_confidence"], r["face_outline_ok"], r["face_deg"]), ("unsure", False, None))

    def test_outline_gone_at_contact_gives_no_reading(self):
        K, masks, f, W, H, N = drawn(15, 20); masks[13:18] = False
        R, r = read(K, masks, f, W, H, N)
        self.assertEqual((r["face_confidence"], r["face_deg"]), ("unsure", None))


def N_towards_camera(R, r, N):
    """Whether the drawn striking face is the one towards the camera."""
    return float(N @ SL.unit(R["G"][15])) < 0


if __name__ == "__main__":
    unittest.main()


class EdgeOn(unittest.TestCase):
    """A paddle seen edge-on from the side: the bar's lean from upright is the face's tilt."""
    def bar(self, lean_deg, T=6, at=3, length=90, width=18):
        import cv2
        m = np.zeros((T, 300, 400), np.uint8); a = np.radians(lean_deg); ax = np.array([np.sin(a), -np.cos(a)]); nr = np.array([ax[1], -ax[0]])
        c = np.array([200.0, 150.0]); pts = np.array([c + ax * length / 2 + nr * width / 2, c + ax * length / 2 - nr * width / 2, c - ax * length / 2 - nr * width / 2, c - ax * length / 2 + nr * width / 2])
        for i in range(T): cv2.fillPoly(m[i], [np.round(pts).astype(np.int32)], 1)
        return m.astype(bool)

    def test_upright_bar_is_square(self):
        r = SL.edge_reading(self.bar(0), 3, np.array([-30.0, 0.0])); self.assertEqual(r["face_word"], "square"); self.assertLessEqual(abs(r["face_deg"]), 1)

    def test_top_leaning_to_the_target_is_closed(self):
        r = SL.edge_reading(self.bar(-12), 3, np.array([-30.0, -2.0]))          # ball sent left; top of the paddle leans left
        self.assertEqual(r["face_word"], "closed"); self.assertAlmostEqual(abs(r["face_deg"]), 12, delta=1.5)

    def test_top_leaning_back_from_the_target_is_open(self):
        r = SL.edge_reading(self.bar(12), 3, np.array([-30.0, -2.0]))
        self.assertEqual(r["face_word"], "open"); self.assertAlmostEqual(abs(r["face_deg"]), 12, delta=1.5)

    def test_the_same_lean_reads_the_other_way_for_a_ball_sent_right(self):
        r = SL.edge_reading(self.bar(12), 3, np.array([30.0, 0.0])); self.assertEqual(r["face_word"], "closed")

    def test_a_broad_outline_is_not_read_this_way(self):
        self.assertIsNone(SL.edge_reading(self.bar(5, width=70), 3, np.array([-30.0, 0.0])))

    def test_a_ball_pushed_mostly_up_or_down_gives_no_reading(self):
        self.assertIsNone(SL.edge_reading(self.bar(5), 3, np.array([-5.0, -30.0]))); self.assertIsNone(SL.edge_reading(self.bar(5), 3, None))

    def test_a_bar_lying_along_the_shot_is_not_a_face(self):
        self.assertIsNone(SL.edge_reading(self.bar(85), 3, np.array([-30.0, 0.0])))


class WideRange(unittest.TestCase):
    def test_the_limit_on_a_stated_range(self):
        self.assertLessEqual(SL.RANGE_MAX, 30); self.assertGreaterEqual(SL.RANGE_MAX, 15)
