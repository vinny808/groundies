"""Checks for finding the tapped player's swings from their wrist speed (hits_first.find_swings, swing_plan, _cut)."""
import json, os, tempfile, unittest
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
        self.assertEqual(HF.find_swings(speeds(600, [100, 300], top=1.8)), [])              # under SWING_MIN at real speed

    def test_slow_motion_uses_only_the_clips_own_scale(self):
        self.assertEqual(HF.find_swings(speeds(600, [100, 300], top=1.8), fps_real=None), [100, 300])

    def test_a_small_waggle_beside_real_swings_is_left_out(self):
        s = speeds(600, [100, 300]) + speeds(600, [200], top=3.2, base=0)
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
                x = np.cumsum(speeds(T, [100, 290])[g]) * 2 / 30.0
                K[0, :, 62, 0] = x; K[0, :, 41, 0] = np.cumsum(np.full(n, 0.3)) * 2 / 30.0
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


if __name__ == "__main__":
    unittest.main()
