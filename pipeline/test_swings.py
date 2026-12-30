"""Checks for finding the tapped player's swings from their wrist speed (hits_first.find_swings, swing_plan, _cut)."""
import json, os, shutil, subprocess, tempfile, unittest
from unittest import mock
import numpy as np
import hits_first as HF


def speeds(T, peaks, top=9.0, base=0.6):
    s = np.full(T, float(base))
    for f in peaks:
        s += (top - base) * np.exp(-0.5 * ((np.arange(T) - f) / 3.0) ** 2)
    return s


class FindSwings(unittest.TestCase):
    def test_finds_each_swing_once(self):
        self.assertEqual(HF.find_swings(speeds(600, [100, 220, 400])), [100, 220, 400])

    def test_walking_about_is_not_a_swing(self):
        self.assertEqual(HF.find_swings(speeds(600, [100, 300], top=1.2)), [])              # under SWING_MIN at real speed

    def test_slow_motion_uses_only_the_clips_own_scale(self):
        self.assertEqual(HF.find_swings(speeds(600, [100, 300], top=1.2), fps_real=None), [100, 300])

    def test_a_small_waggle_beside_real_swings_is_left_out(self):
        s = speeds(600, [100, 300]) + speeds(600, [200], top=2.6, base=0)
        self.assertEqual(HF.find_swings(s), [100, 300])

    def test_gaps_in_the_scouting_do_not_break_it(self):
        s = speeds(600, [100, 300]); s[1::2] = np.nan                                       # the scout sees every other frame
        self.assertEqual([round(x, -1) for x in HF.find_swings(s)], [100, 300])

    def test_nothing_known_gives_nothing(self):
        self.assertEqual(HF.find_swings(np.full(100, np.nan)), [])


class SwingPlan(unittest.TestCase):
    def test_clips_are_cut_round_the_swings_of_the_faster_hand(self):
        d = tempfile.mkdtemp(); T = 360; cut = []
        old = HF._cut; HF._cut = lambda video, f0, f1, out, step=1: cut.append((f0, f1, step))
        try:
            wins = []
            for k, a0 in enumerate(range(0, T, 120)):
                os.makedirs(f"{d}/s{k:02d}"); n = 60; K = np.zeros((1, n, 70, 3)); K2 = np.zeros((1, n, 70, 2))
                g = a0 + np.arange(n) * 2
                # the left wrist (62) swings at frames 100 and 290; the right (41) barely moves
                K[0, :, 62, 0] = (np.cumsum(speeds(T, [100, 290])) / 30.0)[g]; K[0, :, 41, 0] = 0.3 * g / 30.0
                K2[0, :, 62] = [640, 360]; K2[0, :, 41] = [100, 100]
                np.savez(f"{d}/s{k:02d}/shot.npz", pred_keypoints_3d=K, pred_keypoints_2d=K2)
                wins.append(dict(f0=a0, f1=a0 + 119, hits=[], step=2, dir=f"s{k:02d}", focus=None))
            json.dump(dict(video_frames=T, size=[1280, 720], scout=True, windows=wins, gpu_frames=180), open(f"{d}/plan.json", "w"))
            p = HF.swing_plan(d, "video.mp4")
        finally:
            HF._cut = old
        self.assertEqual(p["paddle_hand"], "left"); self.assertNotIn("scout", p); self.assertTrue(p["scouted"])
        self.assertEqual(len(p["swings"]), 2)
        for got, want in zip(p["swings"], [100, 290]):
            self.assertLessEqual(abs(got - want), 3)
        self.assertEqual([w["dir"] for w in p["windows"]], ["w00", "w01"])
        w = p["windows"][0]; self.assertEqual(w["f0"], p["swings"][0] - HF.BEFORE); self.assertEqual(w["focus"][1:], [640.0, 360.0])
        self.assertEqual(json.load(open(f"{d}/w00/hints.json")), [HF.BEFORE]); self.assertEqual([c[2] for c in cut], [1, 1])

    def test_swings_close_together_share_a_clip_until_it_gets_long(self):
        d = tempfile.mkdtemp(); T = 600; old = HF._cut; HF._cut = lambda *a, **k: None
        try:
            os.makedirs(f"{d}/s00"); K = np.zeros((1, T, 70, 3)); K[0, :, 41, 0] = np.cumsum(speeds(T, [60, 110, 160, 210, 260, 310, 360])) / 30.0
            np.savez(f"{d}/s00/shot.npz", pred_keypoints_3d=K, pred_keypoints_2d=np.zeros((1, T, 70, 2)))
            json.dump(dict(video_frames=T, size=[1280, 720], scout=True, windows=[dict(f0=0, f1=T - 1, hits=[], step=1, dir="s00", focus=None)]), open(f"{d}/plan.json", "w"))
            p = HF.swing_plan(d, "video.mp4")
        finally:
            HF._cut = old
        self.assertEqual(len(p["swings"]), 7); self.assertGreater(len(p["windows"]), 1)
        self.assertTrue(all(w["f1"] - w["f0"] <= HF.CLIP_MAX + HF.SWING_AFTER for w in p["windows"]))
        self.assertEqual(sum(len(w["hits"]) for w in p["windows"]), 7)


def scouted(d, T, right_x, pieces=None, step=2, skip=None):
    """A job folder as the scouting leaves it: 120-frame pieces at every `step` frames, the right wrist at right_x[frame]."""
    wins = []
    for k, a0 in enumerate(range(0, T, 120)):
        os.makedirs(f"{d}/s{k:02d}"); g = np.arange(a0, min(T, a0 + 120), step); n = len(g)
        wins.append(dict(f0=a0, f1=min(T, a0 + 120) - 1, hits=[], step=step, dir=f"s{k:02d}", focus=None))
        if skip and k in skip:
            open(f"{d}/s{k:02d}/skip.txt", "w").write(skip[k]); continue
        if pieces is not None and k not in pieces:
            continue
        K = np.zeros((1, n, 70, 3)); K[0, :, 41, 0] = right_x[g]; K2 = np.zeros((1, n, 70, 2)); K2[0, :, 41] = [640, 360]
        np.savez(f"{d}/s{k:02d}/shot.npz", pred_keypoints_3d=K, pred_keypoints_2d=K2)
    json.dump(dict(video_frames=T, size=[1280, 720], scout=True, windows=wins, gpu_frames=T // step), open(f"{d}/plan.json", "w"))


class Joined(unittest.TestCase):
    def setUp(self):
        self.old = HF._cut; HF._cut = lambda *a, **k: None

    def tearDown(self):
        HF._cut = self.old

    def test_a_swing_across_two_scouting_pieces_is_found_where_it_is(self):
        # Fastest exactly where one piece ends and the next begins (frame 120), beside two swings well inside pieces.
        # Reading each piece on its own halves the speed at its first and last frame and moved or lost this swing.
        # (a soft one, 2.5 metres a second, was lost outright at frames 119, 120 and 240).
        for top in (9.0, 2.5):
            for at in (118, 119, 120, 121, 240):
                d = tempfile.mkdtemp(); T = 480
                scouted(d, T, np.cumsum(speeds(T, [60, at, 400], top=top)) / 30.0)
                p = HF.swing_plan(d, "video.mp4")
                self.assertEqual(len(p["swings"]), 3, (top, at))
                self.assertLessEqual(abs(p["swings"][1] - at), 1, (top, at, p["swings"]))

    def test_speed_is_the_same_at_a_join_as_inside_a_piece(self):
        d = tempfile.mkdtemp(); T = 480
        scouted(d, T, 3.0 * np.arange(T) / 30.0)                                              # a steady 3 metres a second
        sp, _ = HF.wrist_speeds(d, json.load(open(f"{d}/plan.json")))
        known = sp[np.isfinite(sp[:, 0]), 0]
        self.assertEqual(len(known), T // 2); self.assertTrue(np.allclose(known[2:-2], 3.0, atol=1e-6))                # all but the very ends of the stretch
        self.assertTrue(np.allclose(sp[[116, 118, 120, 122, 238, 240, 242], 0], 3.0, atol=1e-6))

    def test_a_piece_the_player_was_not_followed_in_leaves_a_gap_not_a_swing(self):
        d = tempfile.mkdtemp(); T = 600
        scouted(d, T, np.cumsum(speeds(T, [60, 400, 520])) / 30.0 + 5.0 * (np.arange(T) >= 240), pieces={0, 1, 3, 4},
                skip={2: "no player: the player you chose is not in this stretch"})
        p = HF.swing_plan(d, "video.mp4")
        self.assertEqual([round(x, -1) for x in p["swings"]], [60, 400, 520])                 # the jump over the gap is not a swing
        self.assertEqual((p["scout_pieces"], p["scout_followed"]), (5, 4))
        self.assertEqual(p["scout_missed"], {"no player: the player you chose is not in this stretch": 1})

    def test_player_never_found_gives_no_clips_and_says_why(self):
        d = tempfile.mkdtemp(); T = 360
        scouted(d, T, np.zeros(T), skip={k: "no player: the tap was not on a player" for k in range(3)})
        p = HF.swing_plan(d, "video.mp4")
        self.assertEqual((p["swings"], p["windows"], p["scout_followed"], p["gpu_frames"]), ([], [], 0, 0))
        self.assertEqual(p["scout_missed"], {"no player: the tap was not on a player": 3})

    def test_clips_from_an_earlier_cut_are_cleared(self):
        d = tempfile.mkdtemp(); T = 480
        scouted(d, T, np.cumsum(speeds(T, [200])) / 30.0)
        for k in (0, 3):
            os.makedirs(f"{d}/w{k:02d}"); open(f"{d}/w{k:02d}/skip.txt", "w").write("left over"); open(f"{d}/w{k:02d}/shot.npz", "w").write("left over")
        p = HF.swing_plan(d, "video.mp4")
        self.assertEqual(len(p["windows"]), 1)
        self.assertEqual(sorted(os.listdir(f"{d}/w00")), ["hints.json", "scouted"]); self.assertFalse(os.path.exists(f"{d}/w03"))


class Clips(unittest.TestCase):
    def test_no_two_clips_share_a_frame_and_each_swing_is_in_exactly_one(self):
        for gap in (18, 25, 40, 61, 62, 90):
            sw = list(range(30, 1500, gap)); wins = HF.swing_clips(sw, 1600)
            for a, b in zip(wins, wins[1:]):
                self.assertGreater(b["f0"], a["f1"], gap)
            for f in sw:
                self.assertEqual(sum(w["f0"] <= f <= w["f1"] for w in wins), 1, (gap, f))
            self.assertEqual(sorted(f for w in wins for f in w["hits"]), sw)
            for w in wins:
                self.assertTrue(all(w["f0"] <= f <= w["f1"] for f in w["hits"]))
                self.assertLessEqual(w["f1"] - w["f0"], HF.CLIP_MAX + HF.SWING_AFTER)

    def test_a_swing_alone_gets_its_wind_up_and_follow_through(self):
        self.assertEqual(HF.swing_clips([300], 1000), [dict(f0=300 - HF.BEFORE, f1=300 + HF.SWING_AFTER, hits=[300])])
        self.assertEqual(HF.swing_clips([5, 995], 1000), [dict(f0=0, f1=5 + HF.SWING_AFTER, hits=[5]), dict(f0=995 - HF.BEFORE, f1=999, hits=[995])])


class Report(unittest.TestCase):
    """merge(): every swing is accounted for, hit or not."""
    def job(self):
        d = tempfile.mkdtemp()
        wins = [dict(f0=78, f1=234, hits=[100, 200], dir="w00"), dict(f0=278, f1=334, hits=[300], dir="w01"),
                dict(f0=378, f1=434, hits=[400], dir="w02"), dict(f0=478, f1=534, hits=[500], dir="w03")]
        json.dump(dict(video_frames=600, gpu_frames=300, bounces=[50], scouted=True, swings=[100, 200, 300, 400, 500], windows=wins,
                       scout_pieces=5, scout_followed=4, scout_missed={"no player: the player you chose is not in this stretch": 1}), open(f"{d}/plan.json", "w"))
        for w in wins:
            os.makedirs(f"{d}/{w['dir']}")
        open(f"{d}/w00/shot.npz", "w").write("x")          # two swings; the ball was seen at the paddle for the first only, 9 frames early
        json.dump(dict(events=[dict(frame=13, event="hit", player="Blue"), dict(frame=60, event="bounce")]), open(f"{d}/w00/shots.json", "w"))
        open(f"{d}/w01/shot.npz", "w").write("x"); json.dump(dict(events=[]), open(f"{d}/w01/shots.json", "w"))
        open(f"{d}/w02/skip.txt", "w").write("no player: this hit was not by the player you chose (people seen: likeness 0.70 at 3 px from the ball)")
        return d                                             # w03: nothing came back at all

    def test_every_swing_is_listed_with_what_became_of_it(self):
        d = self.job(); HF.merge(d); j = json.load(open(f"{d}/shots.json")); sw = j["swings"]
        self.assertEqual([s["frame"] for s in sw], [100, 200, 300, 400, 500])
        self.assertEqual([s["hit"] for s in sw], [True, False, False, False, False]); self.assertEqual(sw[0]["hit_frame"], 91)
        self.assertEqual(sw[1]["why"], "ball not seen at the paddle"); self.assertEqual(sw[2]["why"], "ball not seen at the paddle")
        self.assertEqual(sw[3]["why"], "clip set aside: no player: this hit was not by the player you chose"); self.assertEqual(sw[4]["why"], "clip not analysed")
        self.assertEqual([e["event"] for e in j["events"]], ["bounce", "hit"])                     # the table of hits itself is unchanged
        self.assertEqual(j["followed"]["pieces"], 5); self.assertEqual(j["followed"]["with_player"], 4)

    def test_one_hit_is_not_counted_for_two_swings(self):
        d = self.job(); p = json.load(open(f"{d}/plan.json")); p["windows"][0]["hits"] = [100, 118]; json.dump(p, open(f"{d}/plan.json", "w"))
        json.dump(dict(events=[dict(frame=31, event="hit", player="Blue")]), open(f"{d}/w00/shots.json", "w"))      # frame 109: between the two
        HF.merge(d); sw = json.load(open(f"{d}/shots.json"))["swings"]
        self.assertEqual([s["hit"] for s in sw[:2]], [True, False])

    def test_a_job_without_a_followed_player_has_no_swing_list(self):
        d = self.job(); p = json.load(open(f"{d}/plan.json")); p.pop("scouted"); json.dump(p, open(f"{d}/plan.json", "w"))
        HF.merge(d); self.assertNotIn("swings", json.load(open(f"{d}/shots.json")))


class Everyone(unittest.TestCase):
    def test_people_are_grouped_into_players_by_their_clothes(self):
        a = np.array([1.0, 0, 0]); b = np.array([0, 1.0, 0]); same = lambda x, y: float(x @ y)
        tr = []
        for k in range(5):                                   # two players in every piece, listed in changing order
            pair = [dict(piece=f"s{k:02d}", idx=0, look=a, size=400.0), dict(piece=f"s{k:02d}", idx=1, look=b, size=200.0)]
            tr += pair[::-1] if k % 2 else pair
            for j, x in enumerate(tr[-2:]):
                x["idx"] = j
        tr.append(dict(piece="s02", idx=2, look=np.array([0, 0, 1.0]), size=150.0))       # a passer-by in one piece
        pls = HF.group_players(tr, same, 0.86)
        self.assertEqual([len(p["sel"]) for p in pls], [5, 5, 1]); self.assertGreater(pls[0]["size"], pls[1]["size"])
        self.assertTrue(all(tr_["look"] is a for tr_ in tr if (tr_["piece"], tr_["idx"]) in pls[0]["sel"].items()))

    def test_two_people_in_one_piece_are_never_one_player(self):
        a = np.array([1.0, 0, 0]); same = lambda x, y: float(x @ y)
        pls = HF.group_players([dict(piece="s00", idx=0, look=a, size=300.0), dict(piece="s00", idx=1, look=a, size=290.0)], same, 0.86)
        self.assertEqual(len(pls), 2)


class SwingsShown(unittest.TestCase):
    def test_a_swing_with_no_hit_beside_it_is_added_and_marked(self):
        d = tempfile.mkdtemp(); open(f"{d}/scouted", "w").write("1"); json.dump([22, 80], open(f"{d}/hints.json", "w"))
        json.dump(dict(events=[dict(frame=25, t=0.83, event="hit", player="Blue", shot="drive"), dict(frame=50, t=1.6, event="bounce")]), open(f"{d}/shots.json", "w"))
        self.assertEqual(HF.add_swing_events(d), 1); self.assertEqual(HF.add_swing_events(d), 0)          # and not twice
        ev = [e for e in json.load(open(f"{d}/shots.json"))["events"] if e["event"] == "hit"]
        self.assertEqual([(e["frame"], e.get("ball_seen")) for e in ev], [(25, None), (80, False)]); self.assertEqual(ev[1]["shot"], "swing")

    def test_clips_not_cut_round_swings_are_left_alone(self):
        d = tempfile.mkdtemp(); json.dump([22], open(f"{d}/hints.json", "w")); json.dump(dict(events=[]), open(f"{d}/shots.json", "w"))
        self.assertEqual(HF.add_swing_events(d), 0)

    def test_report_tells_a_drawn_swing_from_a_confirmed_hit(self):
        d = tempfile.mkdtemp(); os.makedirs(f"{d}/w00"); open(f"{d}/w00/shot.npz", "w").write("x"); open(f"{d}/w00/shots.json", "w").write("{}")
        p = dict(windows=[dict(dir="w00", f0=100, f1=260, hits=[122, 200], who="Player 2")])
        rows = [dict(event="hit", frame=124, clip="w00"), dict(event="hit", frame=200, clip="w00", ball_seen=False)]
        r = HF.swing_report(d, p, rows)
        self.assertEqual([(x["hit"], x.get("drawn"), x["player"]) for x in r], [(True, None, "Player 2"), (False, True, "Player 2")])


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class CutTogether(unittest.TestCase):
    """_cut_many must give the clips _cut gives: the same frames of the video, in the same number."""
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.video = f"{cls.d}/video.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", cls.video], check=True)
        cls.cuts = [(5, 30, 1), (31, 60, 1), (40, 99, 2), (70, 70, 1), (100, 119, 1), (0, 119, 3)]       # more than CUT_TOGETHER, one every other frame

    def frames(self, path):
        import cv2
        cap = cv2.VideoCapture(path); out = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr.astype(np.int16))
        return out

    def test_same_frames_as_cutting_one_by_one(self):
        self.assertGreater(len(self.cuts), HF.CUT_TOGETHER)
        for k, (f0, f1, st) in enumerate(self.cuts):
            HF._cut(self.video, f0, f1, f"{self.d}/one{k}.mp4", st)
        HF._cut_many(self.video, [(f0, f1, f"{self.d}/many{k}.mp4", st) for k, (f0, f1, st) in enumerate(self.cuts)])
        whole = self.frames(self.video)
        for k, (f0, f1, st) in enumerate(self.cuts):
            a, b = self.frames(f"{self.d}/one{k}.mp4"), self.frames(f"{self.d}/many{k}.mp4")
            self.assertEqual(len(b), len(range(f0, f1 + 1, st))); self.assertEqual(len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                self.assertLess(np.abs(x - y).mean(), 0.5)                                  # the same picture, to the encoder's noise
                self.assertLess(np.abs(y - whole[f0 + i * st]).mean(), 4.0)                 # and it is the frame that was asked for,
                if f0 + i * st + 2 < len(whole):
                    self.assertGreater(np.abs(y - whole[f0 + i * st + 2]).mean(), np.abs(y - whole[f0 + i * st]).mean())      # not a neighbour
        self.assertFalse([x for x in os.listdir(self.d) if x.endswith(".part.mp4")])

    def test_a_shared_reading_that_fails_falls_back_to_one_by_one(self):
        made = []
        real = subprocess.run

        def run(cmd, **kw):
            if "-filter_complex" in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            return real(cmd, **kw)
        with mock.patch.object(HF.subprocess, "run", run):
            HF._cut_many(self.video, [(0, 9, f"{self.d}/fb0.mp4", 1), (10, 19, f"{self.d}/fb1.mp4", 1)])
        self.assertEqual([len(self.frames(f"{self.d}/fb{k}.mp4")) for k in (0, 1)], [10, 10])

    def test_a_single_clip_is_cut_the_old_way(self):
        with mock.patch.object(HF, "_cut") as cut:
            HF._cut_many(self.video, [(3, 8, "out.mp4", 2)])
        cut.assert_called_once_with(self.video, 3, 8, "out.mp4", 2)


if __name__ == "__main__":
    unittest.main()
