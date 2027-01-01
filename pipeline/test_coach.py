"""The coach report (coach.py) and the phase video's checkpoints (phases.py)."""
import json, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coach, phases


def hit(**kw):
    fr = list(range(10, 41)); flat = lambda v: [v] * len(fr)
    e = dict(frame=30, t=1.0, event="hit", wing="forehand", hand_speed_is_real=True, swing_time_s=0.5, peak_frames_before_contact=1, mechanics_fps=30.0,
             swing_up_cm=25, knee_confidence="ok", knee_flexion_deg=45, contact_zone_confidence="ok", contact_in_front_cm=40, head_confidence="ok",
             head_displacement_cm=3, base_confidence="ok", com_base_margin_cm=8, weight_confidence="ok", weight_shift=1.2,
             angles=dict(frames=fr, setup=10, backswing_top=18, contact=30, finish=40,
                         curves=dict(knee_left_deg=flat(45), knee_right_deg=flat(45), elbow_bend_deg=flat(60)),
                         confidence=dict(knee_left_deg="ok", knee_right_deg="ok", elbow_bend_deg="ok")))
    e.update(kw); return e


class Report(unittest.TestCase):
    def test_a_swing_on_target_everywhere_scores_at_the_top_with_no_fixes(self):
        r = coach.report(hit())
        self.assertEqual(r["score"], coach.HIGH); self.assertEqual(r["fixes"], []); self.assertTrue(all(p["status"] == "good" for p in r["phases"]))

    def test_the_worst_thing_measured_is_the_first_fix_and_carries_its_number(self):
        r = coach.report(hit(contact_in_front_cm=-5, head_displacement_cm=7))
        self.assertEqual(r["fixes"][0]["id"], "contact_front"); self.assertIn("-5", r["fixes"][0]["detail"]); self.assertLess(r["score"], coach.HIGH)
        self.assertEqual([f["rank"] for f in r["fixes"]], list(range(1, len(r["fixes"]) + 1))); self.assertLessEqual(len(r["fixes"]), 3)
        self.assertIn(r["fixes"][0]["title"][1:], r["take"])

    def test_unsure_numbers_are_not_judged(self):
        r = coach.report(hit(contact_zone_confidence="low", head_confidence="low", base_confidence="low", contact_in_front_cm=-50))
        self.assertIsNone(next(p for p in r["phases"] if p["key"] == "contact")["score"]); self.assertFalse(any(m["phase"] == "contact" for m in r["measured"]))
        self.assertTrue(any("contact point" in n for n in r["notes"]))

    def test_without_the_ball_contact_and_timing_are_left_out_and_it_says_so(self):
        r = coach.report(hit(unconfirmed=True))
        ids = {m["id"] for m in r["measured"]}
        self.assertFalse(ids & {"contact_front", "speed_timing", "low_to_high"}); self.assertFalse(r["confirmed"]); self.assertTrue(any("not seen at the paddle" in n for n in r["notes"]))

    def test_too_little_measured_gives_no_score_rather_than_a_guess(self):
        r = coach.report(dict(frame=3, event="hit", unconfirmed=True))
        self.assertIsNone(r["score"]); self.assertIsNone(r["level"]); self.assertIn("Not enough", r["take"])

    def test_nonsense_timing_is_skipped(self):
        ids = lambda **k: {m["id"] for m in coach.report(hit(**k))["measured"]}
        self.assertNotIn("speed_timing", ids(peak_frames_before_contact=24)); self.assertNotIn("backswing_time", ids(swing_time_s=0.0)); self.assertIn("speed_timing", ids())

    def test_shot_type_drops_rules_that_do_not_apply_and_names_the_report(self):
        r = coach.report(hit(swing_up_cm=-40), "soft")
        self.assertEqual(r["label"], "Soft shot"); self.assertNotIn("low_to_high", {m["id"] for m in r["measured"]})
        self.assertEqual(coach.report(hit(), "nonsense")["shot"], None)

    def test_scores_stay_in_range_and_everything_is_json(self):
        r = coach.report(hit(knee_flexion_deg=200, contact_in_front_cm=900, head_displacement_cm=99, com_base_margin_cm=-90, weight_shift=-3, swing_time_s=9))
        self.assertGreaterEqual(r["score"], coach.LOW); self.assertLessEqual(r["score"], coach.HIGH); json.dumps(r)

    def test_every_rule_has_its_words(self):
        for c in coach.checks(hit()):
            t = coach.TEXT[c["id"]]; self.assertEqual(len(t["drill"]), 4); t["detail"].format(v="1")

    def test_reports_leads_with_a_confirmed_scored_swing(self):
        R = coach.reports(dict(events=[hit(unconfirmed=True), dict(event="bounce"), hit()]))
        self.assertEqual(R["lead"], 1); self.assertEqual(len(R["swings"]), 2); self.assertEqual(R["score"], R["swings"][1]["score"])
        self.assertIsNone(coach.reports(dict(events=[]))["lead"])


class Checkpoints(unittest.TestCase):
    def test_five_rising_frames_inside_the_clip(self):
        for a in (dict(setup=76, backswing_top=76, contact=96, finish=108), dict(contact=5), dict(setup=10, backswing_top=30, contact=30, finish=30), dict(setup=0, backswing_top=1, contact=2, finish=3)):
            c = phases.checkpoints(a, 120)
            self.assertEqual(len(c), 5); self.assertTrue(all(0 <= x < 120 for x in c)); self.assertEqual(sorted(set(c)), c, a)

    def test_contact_stays_where_it_was_measured(self):
        self.assertEqual(phases.checkpoints(dict(setup=76, backswing_top=80, contact=96, finish=108), 200)[3], 96)

    def test_the_window_follows_a_moving_player_and_stays_in_the_picture(self):
        import numpy as np
        B = np.array([[100.0 + 20 * f, 300, 200 + 20 * f, 600] for f in range(60)])
        win = phases.crop_boxes(B, 0, 59, 1920, 1080)
        for f, (x, y, w, h) in win.items():
            self.assertTrue(0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080); self.assertAlmostEqual(w / h, phases.VW / phases.VH, 3)
        self.assertGreater(win[50][0], win[10][0] + 300)


class Files(unittest.TestCase):
    def test_the_video_maker_does_not_leave_the_clip_data_open(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "phases.py")).read()
        self.assertIn("with np.load(", src); self.assertEqual(src.count("np.load("), 1)


if __name__ == "__main__":
    unittest.main()
