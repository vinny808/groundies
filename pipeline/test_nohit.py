"""Regression for the owner's 1.41 s hit that came back with no hits and a blank page.

The live page floored the length to 1 s. On that trim the ball chooser kept a slow yellow blob
instead of the ball, found no path change, and the job stopped with no_video. The full clip's
real contact was also labelled a bounce and dropped because the ball kept going the same way
sideways. These checks use the clip when it is on this machine, and synthetic tracks otherwise.
"""
import os, shutil, subprocess, tempfile, unittest
import numpy as np
import ball_track as BT
import hits_first as HF

NOHIT = os.environ.get("GROUNDIES_NOHIT") or "/home/ubuntu/.cursor/projects/agent-repos-groundies/uploads/nohit_f7b8.mov"


def _track(frames, start, step):
    p = [np.array(start, float) + np.array(step, float) * i for i in range(frames)]
    return dict(p=p, f=list(range(frames)), a=[20.0] * frames, v=None)


class ChoosePrefersTravel(unittest.TestCase):
    def test_a_slow_long_blob_does_not_beat_the_moving_ball(self):
        # Same shape as the 1 s trim: a 30-frame drift of ~52 px, and a 25-frame ball that travels ~470 px.
        blob = _track(30, (613, 509), (-1.8, -0.1))
        ball = _track(25, (1129, 611), (18.9, 0.3))
        C = [np.eye(3)] * 30
        keep = BT.choose([blob, ball], np.zeros((0, 30, 4), np.float32), C, 1.5, 30, None)
        self.assertEqual(len(keep), 1)
        self.assertGreater(np.linalg.norm(np.array(keep[0]["p"][-1]) - np.array(keep[0]["p"][0])), 200)


class BounceAboveFloor(unittest.TestCase):
    def test_a_sideways_continuing_upward_strike_is_kept(self):
        s = 1.5
        ball = np.full((42, 2), np.nan, np.float32)
        ball[12] = [1399, 634]
        events = [dict(frame=12, kind="bounce", v_before=[20.8, 2.7], v_after=[13.0, -13.8], change=18.3)]
        hits = HF.likely_hits(events, s, ball, (1920, 1080))
        self.assertTrue(any(h["frame"] == 12 for h in hits), hits)

    def test_a_low_floor_bounce_is_still_dropped(self):
        s = 1.5
        ball = np.full((42, 2), np.nan, np.float32)
        ball[12] = [900, 980]
        events = [dict(frame=12, kind="bounce", v_before=[20.8, 2.7], v_after=[13.0, -13.8], change=18.3)]
        self.assertEqual(HF.likely_hits(events, s, ball, (1920, 1080)), [])


class FallbackWindow(unittest.TestCase):
    def test_a_short_clip_is_analysed_whole(self):
        w = HF.fallback_window(42, [], None)
        self.assertEqual((w["f0"], w["f1"], w["unconfirmed"]), (0, 41, True))

    def test_find_swings_keeps_the_fastest_frame_when_the_clip_is_all_swing(self):
        T = 30
        s = np.full(T, 2.0) + 2.0 * np.exp(-0.5 * ((np.arange(T) - 12) / 3.0) ** 2)
        got = HF.find_swings(s)
        self.assertTrue(got)
        self.assertLessEqual(abs(got[0] - 12), 2)


@unittest.skipUnless(os.path.exists(NOHIT) and shutil.which("ffmpeg"), "needs the owner's nohit clip and ffmpeg")
class OwnerClip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.full = f"{cls.d}/full.mp4"
        cls.one = f"{cls.d}/one.mp4"
        vf = "fps=30,scale='if(gt(iw,2400),2400,iw)':-2"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", NOHIT, "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", cls.full], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", NOHIT, "-t", "1.0", "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", cls.one], check=True)

    def _plan(self, video, name):
        job = f"{self.d}/{name}"
        os.makedirs(job, exist_ok=True)
        return HF.plan(video, job, 1)

    def test_the_full_clip_finds_a_window_covering_the_hit(self):
        p = self._plan(self.full, "full")
        self.assertTrue(p["windows"], p)
        hits = [f for w in p["windows"] for f in w["hits"]]
        # Contact is around frame 12. A candidate within 12 frames is merged into the same clip, and shots.py
        # looks 12 frames either side of the hint, so the window must cover the contact.
        self.assertTrue(any(w["f0"] <= 12 <= w["f1"] for w in p["windows"]), p["windows"])
        self.assertTrue(any(abs(f - 12) <= 12 for f in hits) or p.get("fallback"), hits)

    def test_the_one_second_trim_still_tracks_the_moving_ball_or_falls_back(self):
        p = self._plan(self.one, "one")
        self.assertTrue(p["windows"], "a short clip with a hit must not plan zero windows")
        self.assertGreaterEqual(p["ball_frames"], 10)
        # The moving ball starts near x=1130, not the slow blob near x=600.
        z = np.load(f"{self.d}/one/ball.npz")
        ball = z["ball"]
        seen = ball[np.isfinite(ball[:, 0])]
        self.assertGreater(float(np.median(seen[:, 0])), 900, seen[:5])


class BallAtAGap(unittest.TestCase):
    """A bounce can be placed inside a stretch where the ball was not seen. Reading its place must not fail."""
    def test_seen_frame_is_returned_as_is(self):
        import ball_track as BT
        b = np.array([[1.0, 2.0], [3.0, 4.0]]); self.assertEqual(BT.at(b, 1).tolist(), [3.0, 4.0])

    def test_gap_is_read_off_the_line_between_sightings(self):
        import ball_track as BT
        b = np.full((9, 2), np.nan); b[2] = [10, 100]; b[6] = [30, 60]
        self.assertEqual(BT.at(b, 4).tolist(), [20.0, 80.0])

    def test_one_sided_gap_uses_the_nearest_sighting_and_none_when_far(self):
        import ball_track as BT
        b = np.full((60, 2), np.nan); b[3] = [5, 6]
        self.assertEqual(BT.at(b, 8).tolist(), [5.0, 6.0]); self.assertIsNone(BT.at(b, 50)); self.assertIsNone(BT.at(b, 99))

    def test_the_drawing_step_no_longer_indexes_the_ball_at_a_bounce(self):
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("render.py", "shots.py", "hits_first.py"):
            src = open(os.path.join(here, name)).read()
            self.assertNotIn("ball[b_['frame']]", src); self.assertNotIn("toref(ball[f1]", src); self.assertNotIn("toref(ball[f],f)); d.update", src)


class DrawAgain(unittest.TestCase):
    def test_only_a_finished_whole_video_job_with_saved_players_and_no_video(self):
        import os, tempfile; SA = HF
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(SA.redrawable(d, dict(mode="hits", no_video=True)))
            os.makedirs(d + "/w00"); open(d + "/w00/shot.npz", "w").close(); open(d + "/plan.json", "w").close()
            self.assertTrue(SA.redrawable(d, dict(mode="hits", no_video=True)))
            self.assertFalse(SA.redrawable(d, dict(mode="hits", no_video=False))); self.assertFalse(SA.redrawable(d, dict(mode="clip", no_video=True)))


if __name__ == "__main__":
    unittest.main()


class HitInAGap(unittest.TestCase):
    """The ball is hidden at the paddle for a few frames: the hit is found inside that gap of its track."""
    def test_a_bend_hidden_in_a_gap_is_found_near_its_middle(self):
        import ball_track as BT
        T = 40; ball = np.full((T, 2), np.nan, np.float32); C = [np.eye(3) for _ in range(T)]
        for f in range(5, 18): ball[f] = (100 + 6 * f, 300 - 2 * f)            # in, to the right
        for f in range(24, 36): ball[f] = (208 - 12 * (f - 21), 258 - 3 * (f - 21))     # out, to the left, after six hidden frames
        masks = np.zeros((1, T, 270, 480), bool); masks[0, :, 120:136, 98:112] = True      # the paddle, where the ball turns round
        ev, _ = BT.events(ball, C, masks, 1.0)
        hits = [e for e in ev if e["kind"] == "hit"]
        self.assertEqual(len(hits), 1); self.assertTrue(17 <= hits[0]["frame"] <= 24); self.assertTrue(hits[0]["in_gap"])

    def test_a_long_gap_is_not_searched(self):
        import ball_track as BT
        T = 80; ball = np.full((T, 2), np.nan, np.float32); C = [np.eye(3) for _ in range(T)]
        for f in range(5, 18): ball[f] = (100 + 6 * f, 300 - 2 * f)
        for f in range(50, 62): ball[f] = (208 - 12 * (f - 47), 258 - 3 * (f - 47))
        ev, _ = BT.events(ball, C, np.zeros((1, T, 270, 480), bool), 1.0)
        self.assertFalse([e for e in ev if e.get("in_gap")])
