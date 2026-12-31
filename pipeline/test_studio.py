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

    def test_the_handle_is_put_in_the_hand(self):
        c = self.V[2][:30].mean(0); off = c + [0.05, 0.02, 0.0]               # the fit hung it 5 cm off the hand
        P, _ = studio.paddle_poses(dict(paddle_pose=[None, None, [[float(v) for v in off], [0, 1, 0], [0, 0, 1]], None, None]), self.V, self.joint)
        for i in range(5):
            mid = P[i][0] + P[i][1] * studio.HANDLE_MID
            self.assertTrue(np.allclose(mid, self.V[i][:30].mean(0), atol=1e-4))

    def test_a_paddle_far_from_both_hands_is_left_where_the_fit_put_it(self):
        far = self.V[2][:30].mean(0) + [0.4, 0.0, 0.0]
        P, _ = studio.paddle_poses(dict(paddle_pose=[None, None, [[float(v) for v in far], [0, 1, 0], [0, 0, 1]], None, None]), self.V, self.joint)
        self.assertTrue(np.allclose(P[2][0], far, atol=1e-4))

    def test_no_fitted_frame_means_no_paddle(self):
        P, carried = studio.paddle_poses(dict(paddle_pose=[None] * 5), self.V, self.joint)
        self.assertIsNone(P)

    def test_a_turning_hand_turns_the_paddle(self):
        c, s = np.cos(0.5), np.sin(0.5); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        V = np.stack([self.V[0], self.V[0] @ R.T])
        P, _ = studio.paddle_poses(dict(paddle_pose=[[[0, 0, 0], [1, 0, 0], [0, 0, 1]], None]), V, self.joint)
        self.assertTrue(np.allclose(P[1][1], R @ [1, 0, 0], atol=1e-4))


    def test_the_fit_does_not_say_which_side_its_normal_points_so_a_flip_is_undone(self):
        g = [0.0, 0, 0]; pp = [[g, [0, 1, 0], [0, 0, 1]], [g, [0, 1, 0], [0, 0.1, -0.99]], [g, [0, 1, 0], [0, 0, -1]], [g, [0, 1, 0], [0, 0, 1]], None]
        P, _ = studio.paddle_poses(dict(paddle_pose=pp), self.V, self.joint)
        self.assertTrue((P[1:, 2] * P[:-1, 2]).sum(1).min() > 0.9)                     # no half turn between neighbours
        mid = studio.catmull(P, np.array([0.5, 1.5, 2.5], np.float32))[:, 2]
        self.assertGreater(np.linalg.norm(mid, axis=1).min(), 0.9)                      # so the in-between normal never passes through nothing

    def test_smoothing_keeps_a_fitted_paddle_in_the_hand(self):
        # a hand swinging fast on a curve: smoothing pulls it inward by centimetres. The paddle must be pulled with it.
        ang = np.linspace(0, 2.4, 9); base = np.random.RandomState(3).rand(100, 3).astype(np.float32) * 0.05
        V = np.stack([base + [0.7 * np.cos(a), 0.7 * np.sin(a), 0] for a in ang]).astype(np.float32)
        pose = [[[float(v) for v in V[i][:30].mean(0)], [0, 1, 0], [0, 0, 1]] for i in range(9)]
        P, carried = studio.paddle_poses(dict(paddle_pose=pose), V, self.joint); self.assertEqual(carried, [])
        S, Ps = studio.smooth_time(V, 4), studio.smooth_time(P, 4)
        self.assertGreater(np.linalg.norm(S[:, :30].mean(1) - V[:, :30].mean(1), axis=1).max(), 0.01)      # the hand did move
        self.assertLess(np.linalg.norm(Ps[:, 0] + Ps[:, 1] * studio.HANDLE_MID - S[:, :30].mean(1), axis=1).max(), 8e-3)   # (the made-up left hand sits 5 mm from the right, and either may be the nearer)                 # and the grip went with it
        self.assertTrue(np.allclose(Ps[4], P[4]))                                                         # contact itself untouched


class Ground(unittest.TestCase):
    def test_no_foot_goes_under_the_floor_and_a_hop_stays_a_hop(self):
        low = np.array([0, 0, -0.04, -0.03, 0, 0, 0, 0.09, 0.12, 0, 0, 0], np.float32)
        lift = studio.floor_lifts(low, 0.0)
        self.assertGreaterEqual((low + lift).min(), -1e-6); self.assertEqual(float(lift[7]), 0.0); self.assertEqual(float(lift[8]), 0.0)
        self.assertLess(float(np.abs(np.diff(lift)).max()), 0.03)                       # raised smoothly, not in a jump

    def test_the_camera_follows_so_a_lunge_is_not_drawn_small(self):
        c = np.linspace(0, 1.2, 30); lo, hi = c - 0.5, c + 0.5                           # a player 1 m wide who moves 1.2 m sideways
        u, visible = studio.follow(lo, hi, 1.0, 9 / 16)
        fixed = (hi.max() - lo.min()) / 0.84 / (9 / 16)
        self.assertLess(visible, 0.75 * fixed)                                           # closer than one fixed view of everywhere the player went
        self.assertLessEqual(np.maximum(hi - u, u - lo).max() * 2, visible * (9 / 16) * 0.84 + 1e-6)   # and every frame still inside the picture's middle 84%
        self.assertLess(np.abs(np.diff(u, 2)).max(), 0.01)                               # sliding, not jerking

    def test_a_shoe_moves_as_one_piece_with_its_foot_and_never_through_the_floor(self):
        g = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_garments.npz"))
        m = g["shoe_side"] == 0; last, rest, grip, mix = g["shoe_last"][m], g["shoe_rest"][m], g["shoe_grip"][m], g["shoe"][g["shoe_idx"][m]] / 255
        c, s = np.cos(0.6), np.sin(0.6); R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]); foot = (rest @ R.T * 1.1 + [0.3, 0.2, -0.1]).astype(np.float32)
        S = studio.shod(foot, last, rest, grip, mix); full = mix > 0.7
        self.assertLess(np.abs(S[full] - (last[full] @ R.T * 1.1 + [0.3, 0.2, -0.1])).max(), 1e-3)     # turned, sized and moved with the foot
        floor = float(S[:, 1].min()) + 0.03
        self.assertGreaterEqual(float(studio.shod(foot, last, rest, grip, mix, floor)[full][:, 1].min()), floor - 1e-5)
        self.assertAlmostEqual(float(rest[:, 1].min() - last[:, 1].min()), fitbody.SOLE, places=3)


class Ball(unittest.TestCase):
    def test_short_gaps_in_the_ball_track_are_joined_and_long_ones_left(self):
        b = [[0, 0, 0], None, [2, 0, 0], None, None, None, None, None, [9, 0, 0], None]
        f = studio.fill_gaps(b)
        self.assertEqual(f[1], [1.0, 0.0, 0.0]); self.assertIsNone(f[4]); self.assertIsNone(f[9])

    def setUp(self):
        self.F = 41; self.hit = 20
        self.pose = np.tile(np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]], np.float32), (self.F, 1, 1))     # face's middle at (0, 1.235, 0)
        self.V = np.zeros((self.F, 30, 3), np.float32); self.V[:, :, 0] = 5                               # the body, well away
        self.track = [[0.3 * (i - self.hit), 1.235, 0.0] for i in range(self.F)]                          # a ball through the face's middle at contact

    def test_a_ball_that_meets_the_paddle_is_drawn_but_only_near_contact(self):
        out, why, gap = studio.ball_track(self.track, self.pose, self.V, self.hit, 30.0)
        self.assertIsNone(why); self.assertLess(gap, 0.01)
        shown = [i for i, b in enumerate(out) if b is not None]
        self.assertEqual((shown[0], shown[-1]), (self.hit - 8, self.hit + 8))                              # a quarter of a second either side at 30 a second

    def test_a_ball_that_is_nowhere_near_the_paddle_at_contact_is_not_drawn(self):
        far = [[b[0], b[1] + 0.7, b[2]] for b in self.track]                             # the same flight, 0.7 m above the face
        out, why, gap = studio.ball_track(far, self.pose, self.V, self.hit, 30.0)
        self.assertTrue(all(b is None for b in out)); self.assertIn("0.70 m from the paddle", why); self.assertAlmostEqual(gap, 0.7, places=2)

    def test_a_ball_not_seen_round_contact_is_not_drawn(self):
        t = list(self.track)
        for i in range(self.hit - 2, self.hit + 3): t[i] = None
        out, why, _ = studio.ball_track(t, self.pose, self.V, self.hit, 30.0)
        self.assertTrue(all(b is None for b in out)); self.assertIn("not seen", why)
        self.assertEqual(studio.ball_track(None, self.pose, self.V, self.hit)[1], "no ball track")

    def test_the_ball_is_not_drawn_from_where_the_depth_guess_puts_it_inside_the_body(self):
        V = self.V.copy(); V[self.hit + 5, :, :] = self.track[self.hit + 5]                                # the body sits on the ball's place there
        out, _, _ = studio.ball_track(self.track, self.pose, V, self.hit, 30.0)
        self.assertIsNotNone(out[self.hit + 4]); self.assertIsNone(out[self.hit + 5]); self.assertIsNone(out[self.hit + 6])


class Kit(unittest.TestCase):
    def setUp(self):
        self.g = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_garments.npz"))

    def test_garments_file_matches_the_body_model(self):
        g = self.g
        for k in ("shirt", "shorts", "shoe", "sock", "sole", "joint"):
            self.assertEqual(len(g[k]), 18439)
        shirt, shorts, shoe = g["shirt"] > 127, g["shorts"] > 127, g["shoe"] > 127
        self.assertLess(int((shirt & shorts).sum()), 400)                   # only the untucked hem of the shirt laps the waistband
        self.assertFalse((shoe & shorts).any()); self.assertFalse((shoe & shirt).any())
        self.assertGreater(shirt.sum(), 1500); self.assertGreater(shorts.sum(), 500); self.assertGreater(shoe.sum(), 800)
        hands = (g["joint"] >= 41) & (g["joint"] < 65) | (g["joint"] >= 77) & (g["joint"] < 101)
        self.assertFalse((hands & (shirt | shorts | shoe)).any())           # hands and the head stay bare
        self.assertFalse(((g["joint"] >= 113) & shirt).any())
        self.assertFalse(((g["sole"] > 127) & ~(g["shoe"] > 127)).any())    # the sole is part of the shoe

    def test_garment_edges_are_ramps_wide_enough_to_draw_a_clean_hem(self):
        # an edge is where the value crosses one half; if nearly every point is at 0 or 1 the edge follows the triangles' zigzag
        for k in ("shirt", "shorts"):
            v = self.g[k].astype(float) / 255; between = ((v > 0.1) & (v < 0.9)).sum()
            self.assertGreater(between, 250, k)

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
        self.assertEqual(studio_post.title_for(dict(shot="drive or drop", wing="side unclear")), "Drive or drop")

    def test_the_numbers_come_from_this_swing_not_the_nth_hit(self):
        ev = [dict(event="bounce", frame=10), dict(event="hit", frame=40, speed_mph=30), dict(event="hit", frame=95, speed_mph=44, unconfirmed=True), dict(event="hit", frame=160, speed_mph=51)]
        self.assertEqual(studio_post.pick_event(ev, 158)["speed_mph"], 51)       # the scene's own contact frame decides
        self.assertEqual(studio_post.pick_event(ev, 97)["speed_mph"], 44)
        self.assertIsNone(studio_post.pick_event(ev, 120))                        # no hit beside this swing: no numbers, not a neighbour's
        self.assertIsNone(studio_post.pick_event(ev, None))                       # an old scene that does not say where it starts, several hits: none
        self.assertEqual(studio_post.pick_event(ev[:2], None)["speed_mph"], 30)
        self.assertIsNone(studio_post.pick_event([], 5)); self.assertIsNone(studio_post.pick_event(None, 5))

    def test_the_speed_label_is_worked_out_not_assumed(self):
        self.assertEqual(studio_post.speed_label(30.0, 4, 60), "Half speed")
        self.assertEqual(studio_post.speed_label(30.0, 2, 60), "Real speed")
        self.assertEqual(studio_post.speed_label(60.0, 4, 60), "Quarter speed")
        self.assertEqual(studio_post.speed_label(240.0, 4, 60), "16\u00d7 slower")
        self.assertEqual(studio_post.speed_label(None, 4, 60), "Slow motion")     # frame rate not known: no figure claimed
        self.assertEqual(studio_post.speed_label(0, 4, 60), "Slow motion")

    def test_a_face_number_the_drawn_paddle_contradicts_is_not_shown(self):
        e = dict(face_deg=12, face_confidence="good", face_word="open")
        self.assertEqual(studio_post.face_chip(e, dict(face_tilt_drawn_deg=15.0, hit_out=80)), "12\u00b0 open")
        self.assertIsNone(studio_post.face_chip(e, dict(face_tilt_drawn_deg=40.0, hit_out=80)))
        self.assertIsNone(studio_post.face_chip(e, dict(hit_out=80, paddle_carried_out=[79, 80, 81])))      # the paddle at contact is a guess
        self.assertIsNone(studio_post.face_chip(dict(e, face_matches_drawn=False), {}))                     # the reading is of the fit's other turn

    def test_the_reel_says_what_is_guessed(self):
        fixed, carried = studio_post.notes_for(None, dict(paddle=True, hit_out=80, paddle_carried_out=[80, 81], ball=False,
                                                          ball_why="the ball's track is 0.62 m from the paddle at contact: another ball, or the contact frame is off"))
        self.assertIn("guess", fixed[0]); self.assertIn("Ball not drawn", fixed[1]); self.assertIn("estimated", carried)
        fixed, carried = studio_post.notes_for(dict(unconfirmed=True), dict(paddle=True, hit_out=80, paddle_carried_out=[], ball=True))
        self.assertIsNone(carried); self.assertIn("distance estimated", fixed[0]); self.assertIn("not seen at the paddle", fixed[1])
        self.assertEqual(studio_post.notes_for(None, dict(paddle=True, hit_out=80, paddle_carried_out=[], ball=False, ball_why="no ball track")), ([], None))

    def test_a_reel_that_stopped_part_way_is_reported_failed_not_left_waiting(self):
        now = 1000.0
        self.assertEqual(studio_post.status_view(None, now, False), {"state": "none"})
        self.assertEqual(studio_post.status_view(dict(state="rendering", updated=now - 30), now, False)["state"], "rendering")
        self.assertEqual(studio_post.status_view(dict(state="rendering", updated=now - 400), now, False)["state"], "failed")
        self.assertEqual(studio_post.status_view(dict(state="done", updated=now - 4000), now, True)["state"], "done")
        self.assertEqual(studio_post.status_view(dict(state="done", updated=now - 4000), now, False)["state"], "failed")



if __name__ == "__main__":
    unittest.main()


class Grip(unittest.TestCase):
    def test_only_the_holding_hand_is_closed(self):
        h = np.zeros(108, np.float32); g = fitbody.with_grip(h, right=True)
        self.assertTrue(np.allclose(g[:54], 0)); self.assertTrue(np.allclose(g[54:], fitbody.GRIP_SHARE * fitbody.GRIP))
        both = fitbody.with_grip(h, left=True, right=True); self.assertTrue(np.allclose(both[:54], both[54:]))

    def test_no_paddle_no_change(self):
        h = np.random.RandomState(0).rand(108).astype(np.float32); self.assertTrue(np.allclose(fitbody.with_grip(h), h))

    def test_the_grip_is_one_hand_of_settings(self):
        self.assertEqual(fitbody.GRIP.shape, (54,)); self.assertLess(float(np.abs(fitbody.GRIP).max()), 2.0)


class CameraSide(unittest.TestCase):
    def test_the_reel_looks_from_where_the_real_camera_stood(self):
        body = np.array([0.0, 1.0, 0.0])
        for eye in ([0.0, 1.5, -8.0], [6.0, 1.5, 0.0], [-5.0, 2.0, -5.0], [0.0, 1.5, 7.0]):
            az = studio.camera_side_azimuth(eye, body); a = np.radians(az)
            want = studio.bl(np.array(eye, np.float32)) - studio.bl(body.astype(np.float32)); want = want[:2] / np.linalg.norm(want[:2])
            self.assertTrue(np.allclose([np.sin(a), -np.cos(a)], want, atol=1e-5))        # the reel camera sits at (sin a, -cos a) from the player

    def test_a_camera_straight_overhead_gives_no_side(self):
        self.assertIsNone(studio.camera_side_azimuth([0.05, 9.0, 0.0], [0.0, 1.0, 0.0]))
