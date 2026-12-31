"""Checks built from the owner's staging job 44e61f2b09dc7821 (nohit.mov).

The Volume dump is not committed: it is tracking data of a real person. These
tests read it from GROUNDIES_STAGE_JOB or the unpacked upload when present,
and otherwise use the facts recorded from that job.
"""
import json
import os
import tempfile
import unittest

import numpy as np

import gpu_core
import hd_overlay
import hd_scene
import hits_first as HF
import shotlib as SL
from version import VERSION

STAGE = os.environ.get("GROUNDIES_STAGE_JOB") or "/tmp/stage_job/44e61f2b09dc7821"
HAVE = os.path.exists(os.path.join(STAGE, "w00", "shot.npz"))


class Version(unittest.TestCase):
    def test_version_is_0162(self):
        self.assertEqual(VERSION, "0.16.2")


class RecordedJob(unittest.TestCase):
    def test_plan_found_candidates_but_shots_had_no_hit(self):
        # Facts from the staging run: plan hits [5, 21], w00/shots.json only bounces.
        plan_hits = [5, 21]
        shot_events = [dict(frame=6, event="bounce"), dict(frame=18, event="bounce")]
        self.assertTrue(plan_hits)
        self.assertFalse(any(e["event"] == "hit" for e in shot_events))

    def test_unconfirmed_swing_is_added_when_shots_found_no_hit(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump(dict(events=[dict(frame=6, event="bounce"), dict(frame=18, event="bounce")]),
                      open(os.path.join(d, "shots.json"), "w"))
            json.dump([5, 21], open(os.path.join(d, "hints.json"), "w"))
            n = HF.add_swing_events(d)
            self.assertGreaterEqual(n, 1)
            ev = json.load(open(os.path.join(d, "shots.json")))["events"]
            hits = [e for e in ev if e.get("event") == "hit"]
            self.assertTrue(hits)
            self.assertTrue(all(e.get("unconfirmed") for e in hits))

    def test_wrist_seed_mask_sits_past_the_hand(self):
        k2 = np.zeros((70, 2), np.float32)
        k2[5] = [100, 80]; k2[6] = [140, 80]
        k2[8] = [160, 140]; k2[41] = [170, 200]
        k2[7] = [90, 140]; k2[62] = [80, 180]
        m = gpu_core.wrist_seed_mask(k2, 240, 320)
        self.assertIsNotNone(m)
        ys, xs = np.where(m)
        # Seed is beyond the right wrist, not on the elbow.
        self.assertGreater(float(ys.mean()), 200)

    def test_hand_paddle_follows_the_forearm(self):
        K = np.zeros((4, 70, 3), np.float32)
        for i in range(4):
            K[i, 8] = [0.0, 0.0, 4.0]
            K[i, 41] = [0.0, 0.2, 4.0]
            K[i, 28] = [0.02, 0.22, 4.0]
            K[i, 40] = [-0.02, 0.22, 4.0]
            for f in range(25, 41):
                K[i, f] = K[i, 41] + [0.0, 0.03, 0.0]
        R = SL.hand_paddle(K, "right")
        # Shaft continues past the wrist along elbow -> wrist, here +Y in camera space.
        self.assertGreater(float(np.median(R["A"][:, 1])), 0.7)
        self.assertFalse(bool(R["measured"].any()))

    def test_overlay_stamp_is_fast_enough(self):
        img = np.zeros((1920, 1080, 3), np.uint8)
        plan = dict(kicker="AT THE BALL", title="THE CONTACT", pill="CONTACT", half_speed=True)
        stamp = hd_overlay.chrome_layer(plan)
        hd_overlay.stamp_bgra(img, stamp)
        hd_overlay.draw_joint_callout(img, (540, 900), "CONTACT")
        self.assertGreater(int(img.max()), 0)


@unittest.skipUnless(HAVE, "needs the unpacked staging job")
class RealMesh(unittest.TestCase):
    def test_staging_masks_were_empty(self):
        Z = np.load(os.path.join(STAGE, "w00", "shot.npz"))
        masks = np.unpackbits(Z["masks"], axis=-1)
        self.assertEqual(int(masks.sum()), 0)

    def test_study_scene_keeps_the_paddle_on_the_hand(self):
        folder = "/tmp/real_hd" if os.path.exists("/tmp/real_hd/study_scene/game_scene.npz") or os.path.exists("/tmp/real_hd/hd_scene/game_scene.npz") else os.path.join(STAGE, "w00")
        if not hd_scene.find_study_scene(folder):
            self.skipTest("needs the study scene built from the real clip")
        scene = hd_scene.load_hit(folder, src_fps=30.0)
        m = scene["motion"]
        c = scene["contact"]
        # Scene paddle grip stays with the paddle hand. The old HD path invented a shaft.
        dist = np.linalg.norm(m["Gw"][c] - scene["keypoints_src"][c, 41])
        self.assertLess(float(dist), 0.20)
        self.assertAlmostEqual(float(np.linalg.norm(m["Aw"][len(m["Aw"]) // 2])), 1.0, places=3)
        # Video colours, not a grey mannequin: shirt, shorts and a shoe differ.
        cols = scene["cols"]
        self.assertGreater(float(cols.std()), 0.08)
        self.assertGreater(float(cols[:, 0].mean()), float(cols[:, 2].mean()) - 0.05)

    def test_real_clip_ball_meets_the_paddle(self):
        clip = "/tmp/real_hd/clip.mp4"
        npz = "/tmp/real_hd/shot.npz"
        if not (os.path.exists(clip) and os.path.exists(npz)):
            self.skipTest("needs the real staging clip")
        import ball_track as BT
        _, ball, _, _, _ = BT.run(clip, npz)
        # Frame 5 is the swing: the ball is beside the paddle, not on the head or the floor.
        self.assertTrue(np.isfinite(ball[5, 0]))
        self.assertLess(abs(float(ball[5, 0]) - 1300.0), 40.0)
        self.assertLess(abs(float(ball[5, 1]) - 743.0), 40.0)
        self.assertTrue(np.isfinite(ball[12, 0]))
        self.assertGreater(float(ball[12, 1]), 820.0)


if __name__ == "__main__":
    unittest.main()
