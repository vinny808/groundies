"""Joining one person's track parts, in-view records, and hits that are not hits."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track_join as TJ
import ball_track as BT
import hits_first as HF


def tr(frames, x=100.0, h=200.0, tag=0):
    return dict(boxes={k: np.array([x, 50.0, x + 80, 50.0 + h]) for k in frames}, tag=tag, last=max(frames), box=None)


same = lambda a, b: 1.0 if a == b else 0.5
look = lambda t: t["tag"]


class Join(unittest.TestCase):
    def test_two_parts_of_one_person_become_one_track(self):
        out = TJ.join([tr(range(0, 12), tag=1), tr(range(30, 50), tag=1)], look, same, 0.86)
        self.assertEqual(len(out), 1); self.assertEqual(len(out[0]["boxes"]), 32)

    def test_people_in_view_together_are_never_joined(self):
        out = TJ.join([tr(range(0, 20), tag=1), tr(range(10, 40), tag=1)], look, same, 0.86)
        self.assertEqual(len(out), 2)

    def test_different_clothes_are_not_joined(self):
        self.assertEqual(len(TJ.join([tr(range(0, 12), tag=1), tr(range(30, 50), tag=2)], look, same, 0.86)), 2)

    def test_a_far_person_is_not_joined_to_a_near_one(self):
        self.assertEqual(len(TJ.join([tr(range(0, 12), h=100, tag=1), tr(range(30, 50), h=400, tag=1)], look, same, 0.86)), 2)

    def test_a_scrap_is_left_alone_and_inputs_are_not_changed(self):
        a, b = tr(range(0, 2), tag=1), tr(range(30, 50), tag=1)
        out = TJ.join([a, b], look, same, 0.86)
        self.assertEqual(len(out), 2); self.assertEqual(len(a["boxes"]), 2)
        c, d = tr(range(0, 12), tag=1), tr(range(30, 50), tag=1); TJ.join([c, d], look, same, 0.86)
        self.assertEqual(len(c["boxes"]), 12)

    def test_three_parts_join_into_one(self):
        out = TJ.join([tr(range(0, 8), tag=1), tr(range(20, 30), tag=1), tr(range(45, 60), tag=1), tr(range(0, 60), tag=2)], look, same, 0.86)
        self.assertEqual(sorted(len(t["boxes"]) for t in out), [33, 60])


class Seen(unittest.TestCase):
    def test_short_breaks_are_bridged_and_long_ones_are_not(self):
        s = TJ.seen({2: 0, 3: 0, 9: 0, 30: 0, 31: 0}, 40)
        self.assertTrue(s[2:10].all()); self.assertFalse(s[10:30].any()); self.assertTrue(s[30:32].all()); self.assertFalse(s[:2].any() or s[32:].any())


class InView(unittest.TestCase):
    def test_clip_is_trimmed_to_the_run_holding_its_swing(self):
        known = np.r_[np.arange(90, 156, 2), np.arange(196, 300, 2)]
        self.assertEqual(HF.in_view(known, 128, 184, [150]), (128, 154))
        self.assertEqual(HF.in_view(known, 180, 260, [226]), (196, 260))

    def test_left_alone_when_too_short_or_the_swing_is_in_no_run(self):
        known = np.arange(100, 110)
        self.assertEqual(HF.in_view(known, 90, 140, [105]), (90, 140)); self.assertEqual(HF.in_view(known, 300, 340, [320]), (300, 340))
        self.assertEqual(HF.in_view([], 3, 9, [5]), (3, 9))


class ByView(unittest.TestCase):
    def test_swings_either_side_of_an_absence_go_in_separate_groups(self):
        known = np.r_[np.arange(90, 156, 2), np.arange(196, 300, 2)]
        self.assertEqual(HF.by_view(known, [150, 210, 256, 298]), [[150], [210, 256, 298]])
        wins = [w for g in HF.by_view(known, [150, 210, 256, 298]) for w in HF.swing_clips(g, 534)]
        self.assertEqual([w["hits"] for w in wins], [[150], [210, 256, 298]])
        self.assertEqual(HF.in_view(known, wins[0]["f0"], wins[0]["f1"], wins[0]["hits"])[1], 154)

    def test_all_in_view_is_one_group_and_no_view_record_is_one_each(self):
        self.assertEqual(HF.by_view(np.arange(0, 400), [50, 120, 300]), [[50, 120, 300]])
        self.assertEqual(HF.by_view([], [50, 120]), [[50], [120]])


class NotAHit(unittest.TestCase):
    def test_a_dot_that_never_leaves_the_player_is_on_the_player(self):
        T = 40; box = np.tile([100.0, 100, 300, 500], (T, 1)); ball = np.full((T, 2), np.nan); ball[12:30] = [200, 300]
        self.assertTrue(BT.on_player(ball, box, 20))

    def test_a_ball_that_arrives_from_outside_is_not(self):
        T = 40; box = np.tile([100.0, 100, 300, 500], (T, 1)); ball = np.full((T, 2), np.nan)
        for f in range(10, 31): ball[f] = [600 - 20 * f + 0.0, 300]          # crosses into the box
        self.assertFalse(BT.on_player(ball, box, 20))

    def test_too_few_sightings_to_judge_is_not_called_on_the_player(self):
        T = 40; box = np.tile([100.0, 100, 300, 500], (T, 1)); ball = np.full((T, 2), np.nan); ball[20] = [200, 300]
        self.assertFalse(BT.on_player(ball, box, 20))


class SameSwing(unittest.TestCase):
    def test_a_hit_well_before_the_fastest_hand_moment_is_that_swings_hit(self):
        self.assertTrue(HF.same_swing(50, 64)); self.assertTrue(HF.same_swing(70, 64)); self.assertFalse(HF.same_swing(30, 64)); self.assertFalse(HF.same_swing(85, 64))


if __name__ == "__main__":
    unittest.main()
