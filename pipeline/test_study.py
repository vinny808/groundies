"""Tests for study.py on small made-up scenes (no real footage): a camera that is not mirrored, view names that
mean what they say, speed in the right units, the rule for which path the ribbon follows, body colours.

    python3 -m unittest test_study
"""
import json, os, shutil, tempfile, unittest
import cv2
import numpy as np
import study

BODY, HANDC, PADC, BG = (40, 60, 200), (40, 200, 40), (250, 30, 250), (120, 120, 120)     # BGR
W, H, FOCAL, CAM_H = 640, 360, 500.0, 1.2


def ball(centre, radii, n=10):
    """A closed lump of triangles."""
    V = [[0, 1, 0]]; F = []
    for i in range(1, n):
        for j in range(2 * n):
            a, b = np.pi * i / n, np.pi * j / n; V.append([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)])
    V.append([0, -1, 0]); bot = len(V) - 1; ring = lambda i, j: 1 + (i - 1) * 2 * n + j % (2 * n)
    for j in range(2 * n):
        F.append([0, ring(1, j), ring(1, j + 1)]); F.append([bot, ring(n - 1, j + 1), ring(n - 1, j)])
        for i in range(1, n - 1):
            F.append([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)]); F.append([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)])
    return np.array(V, float) * radii + centre, np.array(F)


def make_scene(d, fps=30.0, omega=0.08, fits=None, fw=(-0.6, 0, -0.8), tilt_deg=0.0, T=41, fh=20, paddle_over_body=False,
               passer=(), with_kp=True, with_dom=True, left_handed=False, fine=12):
    """A player (a tall lump, with a small green lump for the paddle hand on the player's own right) swinging the hand
    on an arc of radius 0.6 m at omega radians a frame. The camera is at the origin of camera space, 1.2 m up, level.
    tilt_deg: write a world whose floor is wrongly tilted by this much (the body's own up is saved as it would be).
    Returns what the test needs to know."""
    os.makedirs(f"{d}/gfr", exist_ok=True)
    fw = study.unit(np.array(fw, float)); up = np.array([0, 1.0, 0]); rt = np.cross(up, fw); centre = np.array([0.4, 0, 6.0])
    loc = lambda r, u, f: centre + r * rt + u * up + f * fw
    Vb, Fb = ball([0, 0, 0], [1, 1, 1], fine); body = np.array([loc(v[0] * 0.22, 0.9 + v[1] * 0.9, v[2] * 0.14) for v in Vb])
    Vh, Fh = ball([0, 0, 0], [1, 1, 1], 6); faces = np.concatenate([Fb, Fh + len(Vb)]); nb = len(Vb)
    side = -1.0 if left_handed else 1.0; sh = loc(0.30 * side, 1.4, 0.0); r = 0.6
    th = (np.arange(T) - fh) * omega; hand = np.array([sh + r * (np.cos(t) * -up + np.sin(t) * fw) for t in th]); A = study.unit(hand - sh)
    N = np.tile(rt, (T, 1)); Vw = np.zeros((1, T, len(Vb) + len(Vh), 3), np.float32)
    for i in range(T):
        Vw[0, i, :nb] = body; Vw[0, i, nb:] = Vh * 0.07 + hand[i]
    V = Vw.copy(); V[..., 1] = CAM_H - Vw[..., 1]                                    # camera space: x right, y DOWN, z away
    masks = np.zeros((1, T, H // 2, W // 2), bool); pj = lambda X: np.stack([FOCAL * X[:, 0] / X[:, 2] + W / 2, FOCAL * X[:, 1] / X[:, 2] + H / 2], 1)
    for i in range(T):
        img = np.full((H, W, 3), BG, np.uint8); uv = pj(V[0, i].astype(float)); tri = uv[faces]; dep = V[0, i][faces][:, :, 2].mean(1)
        for q in np.argsort(-dep):
            cv2.fillConvexPoly(img, np.round(tri[q]).astype(np.int32), BODY if q < len(Fb) else HANDC)
        if paddle_over_body:                                                         # a paddle-coloured patch over the chest, with its outline in the masks
            c = pj(np.array([[centre[0], CAM_H - 1.2, centre[2]]]))[0].astype(int); cv2.circle(img, tuple(c), 9, PADC, -1); m = np.zeros((H // 2, W // 2), np.uint8); cv2.circle(m, (c[0] // 2, c[1] // 2), 5, 1, -1); masks[0, i] = m > 0
        if i in passer:                                                              # something the 3D knows nothing about, in front for a few frames
            c = pj(np.array([[centre[0], CAM_H - 0.6, centre[2]]]))[0].astype(int); cv2.rectangle(img, (c[0] - 30, c[1] - 12), (c[0] + 30, c[1] + 12), (255, 255, 255), -1)
        cv2.imwrite(f"{d}/gfr/{i:04d}.png", img)
    ok = np.ones(T, bool) if fits is None else np.asarray(fits, bool)
    G = hand.copy(); Aw = A.copy()
    G[~ok] += [3.0, 2.0, -4.0]; Aw[~ok] = [0, 1, 0]                                  # where the paddle did not fit, what it says is rubbish
    # the (possibly wrong) world that render.py would have written
    a = np.radians(tilt_deg); Rt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    wr = lambda X: (np.asarray(X, float) @ Rt.T).astype(np.float32)
    head = loc(0, 1.75, 0.06); hips = [loc(-0.15, 0.95, 0), loc(0.15, 0.95, 0)]
    z = dict(hits=np.array([[fh, 0]]), faces=faces.astype(np.int32), WH=np.array([W, H]), focal=FOCAL, fps=np.array(fps), P=1,
             Gw0=wr(G), Aw0=wr(Aw), Nw0=wr(N), measured0=np.ones(T, bool), fits0=ok, hand0=wr(hand), hfwd0=wr(fw), upb=wr(up))
    if with_kp:
        z["kp0"] = wr(np.tile(np.array([head, hips[0], hips[1]]), (T, 1, 1)))
    if with_dom:
        z["dom0"] = np.array("left" if left_handed else "right")
    np.savez(f"{d}/game_scene.npz", **z); np.save(f"{d}/gs_V.npy", V); np.save(f"{d}/gs_Vw.npy", wr(Vw)); np.save(f"{d}/gs_masks.npy", masks)
    return dict(fw=fw, rt=rt, centre=centre, tip_speed=(r + study.LT) * omega, hand=hand, nb=nb, sh=sh)


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="study_test_")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True); del study._SC[:]


class Camera(Base):
    def test_right_is_right_and_up_is_up(self):
        cam = study.Cam([0, 1, -5], [0, 1, 0]); (c, r, u, n), dep = cam(np.array([[0, 1, 0], [1, 1, 0], [0, 2, 0], [1, 1, -2]]))
        self.assertAlmostEqual(c[0], study.PW / 2); self.assertAlmostEqual(c[1], study.PH / 2)
        self.assertGreater(r[0], c[0]); self.assertAlmostEqual(r[1], c[1])            # world +x is on the right of the picture
        self.assertLess(u[1], c[1])                                                   # world +y is at the top
        self.assertGreater(n[0] - c[0], r[0] - c[0]); self.assertLess(dep[3], dep[1])  # nearer is bigger
        self.assertLess(np.linalg.det(cam.R), 0)                                      # left-handed world into a right-handed camera

    def test_looking_straight_down_does_not_fail(self):
        uv, dep = study.Cam([0, 6, 0], [0, 0, 0])(np.array([[0, 0, 0], [1, 0, 0]]))
        self.assertTrue(np.isfinite(uv).all()); self.assertAlmostEqual(uv[0, 0], study.PW / 2)

    def test_view_from_the_real_camera_matches_the_video(self):
        k = make_scene(self.d); S = study.Scene(self.d)
        self.assertFalse(S.mirrored)
        a, _ = study.project_cam(np.array(S.V[S.fh]).astype(float), S.f, S.W, S.H); b, _ = study.camera_for(S, study.CHECK_VIEW, S.fh)(S.body(S.fh))
        a = a - a.mean(0); b = b - b.mean(0); s = np.linalg.norm(b) / np.linalg.norm(a)
        self.assertLess(np.abs(b - a * s).max(), 0.03 * np.ptp(b[:, 1]))              # the same picture, bigger: not flipped, not turned

    def test_a_mirrored_scene_is_refused(self):
        make_scene(self.d); V = np.load(f"{self.d}/gs_V.npy"); V[..., 0] *= -1; np.save(f"{self.d}/gs_V.npy", V)
        with self.assertRaises(SystemExit):
            study.Scene(self.d)


class Views(Base):
    def eye(self, S, name):
        return study.camera_for(S, next(v for v in study.VIEWS if v[0] == name), S.fh).eye - (S.centre + [0, S.look, 0])

    def test_names_mean_the_players_own_sides(self):
        for fw in ((-0.6, 0, -0.8), (1, 0, 0.2), (0, 0, 1)):
            shutil.rmtree(self.d); k = make_scene(self.d, fw=fw); S = study.Scene(self.d)
            self.assertGreater(S.fw @ k["fw"], 0.98); self.assertGreater(S.rt @ k["rt"], 0.98)
            self.assertGreater(self.eye(S, "Front") @ k["fw"], 3); self.assertLess(self.eye(S, "Rear") @ k["fw"], -3)
            self.assertGreater(self.eye(S, "Right side") @ k["rt"], 3); self.assertLess(self.eye(S, "Left side") @ k["rt"], -3)
            self.assertGreater(self.eye(S, "Front right") @ k["fw"], 1); self.assertGreater(self.eye(S, "Front right") @ k["rt"], 1)
            self.assertLess(self.eye(S, "Rear right") @ k["fw"], -1); self.assertGreater(self.eye(S, "Rear right") @ k["rt"], 1)
            self.assertGreater(self.eye(S, "Overhead")[1], 3)
            g = study.camera_for(S, next(v for v in study.VIEWS if v[0] == "Ground level"), S.fh).eye; self.assertAlmostEqual(g[1], 0.12)
            # the right shoulder is on the LEFT of the picture from the front and on the RIGHT from behind
            for name, sign in (("Front", -1), ("Rear", 1)):
                cam = study.camera_for(S, next(v for v in study.VIEWS if v[0] == name), S.fh); (a, b), _ = cam(np.array([S.centre + [0, 1.4, 0], k["sh"]]))
                self.assertGreater((b[0] - a[0]) * sign, 5, name)

    def test_facing_without_keypoints_falls_back(self):
        k = make_scene(self.d, with_kp=False); S = study.Scene(self.d); self.assertGreater(S.fw @ k["fw"], 0.98)

    def test_paddle_hand_side(self):
        for left in (False, True):
            for dom in (True, False):
                shutil.rmtree(self.d); make_scene(self.d, left_handed=left, with_dom=dom); S = study.Scene(self.d)
                self.assertEqual(S.hand_side, -1.0 if left else 1.0, (left, dom))

    def test_orbit_turns_on_every_output_frame_and_others_stand_still(self):
        orbit = study.plan(study.VIEWS[0], 20, 12); front = study.plan(study.VIEWS[1], 20, 12)
        self.assertEqual(len(orbit), 33 * 2 + study.HOLD); self.assertEqual(len({t for _, _, t in orbit}), len(orbit))
        self.assertEqual(len(set(front)), 33 + 1); self.assertEqual(sum(h for _, h, _ in front), study.HOLD)
        self.assertTrue(all(o == 0 for o, h, _ in front if h))
        make_scene(self.d); S = study.Scene(self.d); e = [study.camera_for(S, study.VIEWS[0], S.fh, t).eye for t in (0, 0.25, 0.5)]
        self.assertGreater((e[0] - S.centre) @ S.fw, 3); self.assertGreater((e[1] - S.centre) @ S.rt, 3); self.assertLess((e[2] - S.centre) @ S.fw, -3)

    def test_choosing_views(self):
        self.assertEqual(len(study.chosen_views("")), 14); self.assertEqual(len(study.chosen_views("all")), 14)
        self.assertEqual([v[0] for v in study.chosen_views("Overhead,Front")], ["Front", "Overhead"])
        self.assertEqual(study.chosen_views("check"), [study.CHECK_VIEW]); self.assertEqual(len(study.VIEWS), 14)
        self.assertIn("Grip close-up", [v[0] for v in study.VIEWS]); self.assertIn("Ball flight", [v[0] for v in study.VIEWS])

    def test_captions_do_not_say_paddle_for_a_hand_path(self):
        for v in study.VIEWS:
            self.assertNotIn("paddle", v[3].format(path="hand").lower(), v[0])


class Speed(Base):
    def test_metres_a_second_at_real_speed(self):
        for omega in (0.08, 0.3, 0.5):                                               # 0.5 rad a frame at 30 a second: a real, fast swing
            shutil.rmtree(self.d); k = make_scene(self.d, fps=30.0, omega=omega); S = study.Scene(self.d)
            self.assertEqual(S.kind, "paddle tip"); true = k["tip_speed"] * 30
            self.assertLess(abs(S.tip_mps - true) / true, 0.05, omega); self.assertLessEqual(S.tip_mps, true * 1.001)

    def test_frame_rate_scales_it(self):
        make_scene(self.d, fps=60.0); S = study.Scene(self.d); a = S.tip_mps
        shutil.rmtree(self.d); make_scene(self.d, fps=30.0); self.assertAlmostEqual(a, 2 * study.Scene(self.d).tip_mps, 5)
        self.assertAlmostEqual(study.MPH, 3600 / 1609.344, 3)

    def test_no_number_in_slow_motion(self):
        make_scene(self.d, fps=0.0); S = study.Scene(self.d); self.assertEqual(S.kind, "paddle tip"); self.assertIsNone(S.tip_mps)

    def test_no_number_when_the_paddle_did_not_fit_around_contact(self):
        for miss in (19, 20, 21):
            shutil.rmtree(self.d); f = np.ones(41, bool); f[miss] = False; make_scene(self.d, fits=f); S = study.Scene(self.d)
            self.assertEqual(S.kind, "paddle tip"); self.assertIsNone(S.tip_mps, miss)

    def test_path_speed_is_distance_per_frame(self):
        P = np.array([[0, 0, 0], [3, 4, 0], [6, 8, 0], [9, 12, 0]], float); np.testing.assert_allclose(study.path_speed(P), 5.0)


class Ribbon(Base):
    def test_follows_the_tip_only_when_the_paddle_fitted_enough(self):
        f = np.ones(41, bool); f[::2] = False                                         # 16 of the 33 swing frames
        make_scene(self.d, fits=f); S = study.Scene(self.d)
        self.assertEqual(S.kind, "hand"); self.assertFalse(S.tip_seen); self.assertIsNone(S.tip_mps); self.assertFalse(S.joined.any())
        np.testing.assert_allclose(S.path, study.smooth(S.hand, 3), atol=1e-6)        # the rubbish paddle of the unfitted frames is nowhere in it

    def test_one_long_gap_is_enough_to_fall_back(self):
        f = np.ones(41, bool); f[5:5 + study.GAP_MAX + 1] = False; make_scene(self.d, fits=f); self.assertEqual(study.Scene(self.d).kind, "hand")
        shutil.rmtree(self.d); f = np.ones(41, bool); f[5:5 + study.GAP_MAX] = False; make_scene(self.d, fits=f); S = study.Scene(self.d)
        self.assertEqual(S.kind, "paddle tip"); self.assertEqual(int(S.joined.sum()), study.GAP_MAX)

    def test_tip_is_joined_across_frames_that_did_not_fit(self):
        f = np.ones(41, bool); f[8:12] = False; f[30] = False; k = make_scene(self.d, fits=f, fps=0.0); S = study.Scene(self.d)
        tip = study.tip_path(S.G, S.A, S.hand, S.measured); d = np.linalg.norm(tip - S.hand, axis=1)
        np.testing.assert_allclose(d, study.LT, atol=1e-6)                            # always a paddle's length from the hand
        true = k["hand"] + study.unit(k["hand"] - k["sh"]) * study.LT
        self.assertLess(np.abs(tip - true).max(), 0.03)                               # and within 3 cm of where it really was
        self.assertTrue(S.joined[8:12].all() and S.joined[30] and S.joined.sum() == 5)

    def test_ramp_runs_blue_to_red(self):
        lo, hi = study.ramp(0.0), study.ramp(1.0); self.assertGreater(lo[0], lo[2]); self.assertGreater(hi[2], hi[0])
        np.testing.assert_allclose(study.ramp(-3), lo); np.testing.assert_allclose(study.ramp(7), hi)

    def test_curve_goes_through_the_points(self):
        P = np.array([[0, 0, 0], [1, 2, 0], [3, 3, 1], [4, 0, 2]], float); Q, t = study.curve(P, 6)
        np.testing.assert_allclose(Q[::6], P, atol=1e-9); np.testing.assert_allclose(t[::6], np.arange(4))

    def test_hidden_behind_the_body(self):
        make_scene(self.d, fine=48); S = study.Scene(self.d); cam = study.camera_for(S, study.VIEWS[1], S.fh)     # from the front; a body as finely made as the real one
        S.path = np.tile(S.centre + [0, 0.9, 0], (S.T, 1)) - S.fw * 0.6 + np.linspace(-0.01, 0.01, S.T)[:, None]     # a path behind the player's back
        uv, d, col, hidden, pale = study.ribbon_parts(cam, S, S.fh, 1.0, cam(S.body(S.fh))); self.assertTrue(hidden.all())
        S.path = S.path + S.fw * 1.2; self.assertFalse(study.ribbon_parts(cam, S, S.fh, 1.0, cam(S.body(S.fh)))[3].any())


class Colours(Base):
    def near(self, cols, c, tol=45):
        return np.abs(cols - np.array(c, float)).sum(1) < tol

    def test_body_takes_the_videos_colours_and_none_is_left_out(self):
        k = make_scene(self.d); S = study.Scene(self.d); c = S.cols
        self.assertTrue(np.isfinite(c).all()); self.assertEqual(c.shape, (S.V.shape[1], 3))
        self.assertGreater(S.seen_share, 0.3); self.assertLess(S.seen_share, 0.8)     # one camera: about half
        self.assertGreater(self.near(c[:k["nb"]], BODY, 60).mean(), 0.97)             # the unseen back took the front's colour
        self.assertEqual(self.near(c, BG, 60).sum(), 0)                               # no background on the body
        self.assertGreater(self.near(c[k["nb"]:], HANDC, 90).mean(), 0.5)

    def test_paddle_in_front_is_not_painted_on(self):
        k = make_scene(self.d, paddle_over_body=True); S = study.Scene(self.d)
        self.assertEqual(self.near(S.cols[:k["nb"]], PADC, 150).sum(), 0)

    def test_something_passing_in_front_for_a_few_frames_is_thrown_out(self):
        k = make_scene(self.d, passer=range(6, 18)); S = study.Scene(self.d)
        self.assertGreater(self.near(S.cols[:k["nb"]], BODY, 40).mean(), 0.97)        # not even a tint of it is left

    def test_spread_fills_everything(self):
        V, F = ball([0, 0, 0], [1, 1, 1], 6); V2, F2 = ball([5, 0, 0], [1, 1, 1], 6); F = np.concatenate([F, F2 + len(V)]); n = len(V) * 2
        cols = np.zeros((n, 3)); seen = np.zeros(n, bool); seen[0] = True; cols[0] = (10, 200, 30)
        out = study.spread(cols, seen, F)
        np.testing.assert_allclose(out[:len(V)], np.tile([10, 200, 30], (len(V), 1)), atol=1e-6)      # one coloured point colours its whole piece
        np.testing.assert_allclose(out[len(V):], 150)                                                # a piece with none comes out grey, not black
        self.assertTrue(np.isfinite(out).all())

    def test_floor_colour_comes_from_the_video(self):
        make_scene(self.d); S = study.Scene(self.d); self.assertLess(np.abs(np.array(S.floor) - BG).max(), 12)


class Ground(Base):
    def test_a_badly_tilted_floor_is_stood_upright_and_said_so(self):
        k = make_scene(self.d, tilt_deg=40.0); S = study.Scene(self.d); b = S.body(S.fh)[:k["nb"]]
        self.assertTrue(S.relevelled); self.assertAlmostEqual(np.ptp(b[:, 1]), 1.8, 1); self.assertLess(abs(b[:, 1].min()), 0.05)
        self.assertLess(abs(S.fw[1]), 1e-6); self.assertLess(np.ptp(S.hand @ S.rt), 0.02)     # the swing is still in the plane it was made in
        self.assertFalse(S.mirrored)

    def test_a_small_tilt_is_left_alone(self):
        make_scene(self.d, tilt_deg=12.0); self.assertFalse(study.Scene(self.d).relevelled)

    def test_level(self):
        self.assertIsNone(study.level([0, 1, 0.2])); R = study.level([0, 1, 1]); np.testing.assert_allclose(R @ study.unit([0, 1, 1]), [0, 1, 0], atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, 6)


class Whole(Base):
    def run_main(self, args, views="Right side"):
        os.environ["STUDY_VIEWS"] = views; os.environ["STUDY_PROCS"] = "1"
        try:
            return study.main(args)
        finally:
            del os.environ["STUDY_VIEWS"], os.environ["STUDY_PROCS"]

    def test_one_player(self):
        make_scene(self.d); out = f"{self.d}/o.mp4"; rep = self.run_main([out, self.d, "A"])
        cap = cv2.VideoCapture(out); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); self.assertEqual(n, 33 * 2 + study.HOLD); self.assertEqual(rep["frames"], n)
        self.assertEqual((int(cap.get(3)), int(cap.get(4))), (study.PW, study.PH)); self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 30, 3)
        s = rep["swings"][0]; self.assertEqual(s["ribbon"], "paddle tip"); self.assertEqual(s["paddle_hand"], "right"); self.assertEqual(s["real_fps"], 30.0)
        self.assertAlmostEqual(s["tip_mph_at_contact"], (0.6 + study.LT) * 0.08 * 30 * study.MPH, 0)
        with open(f"{self.d}/o.json") as f:
            self.assertEqual(json.load(f)["views"], ["Right side"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, 45); ok, fr = cap.read(); self.assertTrue(ok)
        red = (fr[..., 2] > 140) & (fr[..., 0] < 100) & (fr[..., 1] < 110); self.assertGreater(red[100:600].sum(), 4000)      # the player is there, in the video's colour

    def test_two_players_side_by_side(self):
        d2 = tempfile.mkdtemp(prefix="study_test_")
        try:
            make_scene(self.d); make_scene(d2, fps=0.0, T=30, fh=8, fits=np.zeros(30, bool)); out = f"{self.d}/o.mp4"; rep = self.run_main([out, self.d, "A", d2, "B"], "Overhead")
            cap = cv2.VideoCapture(out); self.assertEqual(int(cap.get(3)), 2 * study.PW); self.assertEqual(rep["frames"], (8 + 12 + 1) * 2 + study.HOLD)
            self.assertEqual([s["ribbon"] for s in rep["swings"]], ["paddle tip", "hand"]); self.assertIsNone(rep["swings"][1]["tip_mph_at_contact"])
        finally:
            shutil.rmtree(d2, ignore_errors=True)

    def test_no_hit_stops_with_a_message(self):
        make_scene(self.d); z = dict(np.load(f"{self.d}/game_scene.npz")); z["hits"] = np.zeros((0, 2), int); np.savez(f"{self.d}/game_scene.npz", **z)
        with self.assertRaises(SystemExit):
            self.run_main([f"{self.d}/o.mp4", self.d])
        self.assertFalse(os.path.exists(f"{self.d}/o.mp4"))


if __name__ == "__main__":
    unittest.main()
