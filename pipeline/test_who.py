"""Checks for recognising the tapped player by their clothes (who.py). Made-up pictures only.
On the one real clip tried (two players, 432 frames) the right player was chosen in 430, nobody in 2, the wrong one never.
A second check of that clip by a reviewer (436 frames, eight different tapped frames, boxes from another detector):
the near player chosen in 407-408, nobody in 24-28 (their box was missing in 28), another box in 1-4."""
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
        self.assertEqual(who.tapped(boxes, 235, 140), 2)          # inside two boxes, on the middle of the smaller one
        self.assertEqual(who.tapped(boxes, 270, 150), 1)          # just outside a box still counts
        self.assertIsNone(who.tapped(boxes, 600, 600))

    def test_tap_on_the_near_player_is_not_taken_for_the_far_player_behind_them(self):
        # Sizes as on the real drill clip (1920 wide): the near player's box, and the far player's small box behind
        # the near player's head and shoulders. The smallest-box rule gave the far player for every one of these taps.
        near, far = (421, 604, 712, 1020), (531, 561, 598, 711)
        for x, y in ((566, 812), (566, 770), (520, 800), (610, 850), (566, 740)):
            self.assertEqual(who.tapped([near, far], x, y), 0, (x, y)); self.assertEqual(who.tapped([far, near], x, y), 1, (x, y))
        self.assertEqual(who.tapped([near, far], 564, 630), 1)    # a tap on the far player's own middle is still the far player
        self.assertEqual(who.tapped([near, far], 564, 580), 1)

    def test_tap_rule_ignores_empty_boxes(self):
        self.assertEqual(who.tapped([(5, 5, 5, 90), (0, 0, 100, 300)], 50, 150), 1)


if __name__ == "__main__":
    unittest.main()
