"""Paddle in the hand: which boxes may start the tracker, and which outlines are kept."""
import unittest
import numpy as np
import paddle_seed as PS


def body(hand=(500.0, 500.0), fore=80.0):
    k = np.zeros((70, 2), np.float32) + 5000        # everything else far away
    k[list(range(21, 41))] = hand; k[41] = (hand[0], hand[1] - 10); k[8] = (hand[0], hand[1] - 10 - fore)
    return k


class Boxes(unittest.TestCase):
    def test_a_paddle_sized_box_at_the_hand_is_kept(self):
        self.assertTrue(PS.box_ok([495, 420, 560, 505], (500, 500), 80))

    def test_a_box_across_the_net_is_not_this_players_paddle(self):
        self.assertFalse(PS.box_ok([700, 300, 760, 380], (500, 500), 80))

    def test_a_box_the_size_of_a_person_is_not_a_paddle(self):
        self.assertFalse(PS.box_ok([400, 300, 640, 520], (500, 500), 80))

    def test_a_sliver_is_not_a_paddle(self):
        self.assertFalse(PS.box_ok([498, 440, 502, 505], (500, 500), 80))

    def test_starts_are_spread_through_the_clip(self):
        got = PS.spread(range(100), 5); self.assertEqual(len(got), 5); self.assertEqual((got[0], got[-1]), (0, 99))
        self.assertEqual(PS.spread([3, 9], 5), [3, 9])


class Leash(unittest.TestCase):
    def mask(self, x0, y0, x1, y1):
        m = np.zeros((540, 960), bool); m[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = True; return m

    def test_an_outline_in_the_hand_is_kept(self):
        self.assertTrue(PS.leash(self.mask(490, 420, 550, 500), body()))

    def test_an_outline_at_the_other_player_is_dropped(self):
        self.assertFalse(PS.leash(self.mask(800, 200, 860, 280), body()))

    def test_an_outline_that_swallowed_the_body_is_dropped(self):
        self.assertFalse(PS.leash(self.mask(300, 200, 700, 700), body()))

    def test_a_speck_is_dropped(self):
        self.assertFalse(PS.leash(self.mask(498, 498, 502, 502), body()))


if __name__ == "__main__":
    unittest.main()
