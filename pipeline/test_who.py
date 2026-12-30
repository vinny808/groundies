"""Checks for recognising the tapped player by their clothes (who.py). Made-up pictures only.
On the one real clip tried (two players, 432 frames) the right player was chosen in 430, nobody in 2, the wrong one never."""
import unittest
import numpy as np
import who


def person(shirt, shorts, w=60, h=160, noise=0):
    """A picture holding one 'person': a box with a shirt colour over a shorts colour (BGR)."""
    rng = np.random.default_rng(noise)
    img = np.full((200, 100, 3), (90, 120, 100), np.uint8)
    img[20:20 + h // 2, 20:20 + w] = shirt
    img[20 + h // 2:20 + h, 20:20 + w] = shorts
    if noise:
        img = np.clip(img.astype(int) + rng.integers(-12, 13, img.shape), 0, 255).astype(np.uint8)
    return img, (20, 20, 20 + w, 20 + h)


GREY_PINK = ((200, 200, 200), (150, 140, 230))
WHITE_BLACK = ((250, 250, 250), (30, 30, 30))
RED_NAVY = ((40, 40, 220), (90, 40, 30))


class Who(unittest.TestCase):
    def test_same_clothes_score_high_and_different_low(self):
        a = who.look(*person(*GREY_PINK)); b = who.look(*person(*GREY_PINK, noise=3)); c = who.look(*person(*RED_NAVY))
        self.assertGreater(who.same(a, b), 0.9); self.assertLess(who.same(a, c), 0.5)

    def test_picks_the_tapped_player_wherever_they_are_in_the_list(self):
        ref = who.look(*person(*GREY_PINK))
        looks = [who.look(*person(*WHITE_BLACK, noise=1)), who.look(*person(*RED_NAVY, noise=2)), who.look(*person(*GREY_PINK, noise=4))]
        self.assertEqual(who.choose(ref, looks), 2)

    def test_nobody_when_the_tapped_player_is_not_there(self):
        ref = who.look(*person(*GREY_PINK))
        self.assertIsNone(who.choose(ref, [who.look(*person(*WHITE_BLACK)), who.look(*person(*RED_NAVY))]))

    def test_does_not_guess_between_two_dressed_alike(self):
        ref = who.look(*person(*GREY_PINK))
        self.assertIsNone(who.choose(ref, [who.look(*person(*GREY_PINK, noise=1)), who.look(*person(*GREY_PINK, noise=2))]))

    def test_shirt_and_shorts_swapped_is_a_different_player(self):
        a = who.look(*person(*GREY_PINK)); b = who.look(*person(GREY_PINK[1], GREY_PINK[0]))
        self.assertLess(who.same(a, b), who.SAME_MIN)

    def test_size_of_the_player_in_the_picture_does_not_matter(self):
        a = who.look(*person(*GREY_PINK)); b = who.look(*person(*GREY_PINK, w=30, h=80))
        self.assertGreater(who.same(a, b), 0.95)

    def test_tiny_box_gives_no_description(self):
        img, _ = person(*GREY_PINK); self.assertIsNone(who.look(img, (10, 10, 14, 18))); self.assertEqual(who.same(None, None), 0.0)

    def test_tap_lands_in_the_right_box(self):
        boxes = [(0, 0, 100, 300), (200, 50, 260, 250), (220, 80, 250, 200)]
        self.assertEqual(who.tapped(boxes, 50, 150), 0)
        self.assertEqual(who.tapped(boxes, 235, 120), 2)          # inside two boxes: the smaller, nearer the tap's own person
        self.assertEqual(who.tapped(boxes, 270, 150), 1)          # just outside a box still counts
        self.assertIsNone(who.tapped(boxes, 600, 600))


if __name__ == "__main__":
    unittest.main()
