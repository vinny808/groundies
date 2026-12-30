"""Telling the player the user tapped from the others, by what they are wearing.

The user taps one player on a still from their video. `look` reduces a person's box to a short description of the
colours of their middle (shirt and shorts); `same` scores two descriptions from 0 (nothing alike) to 1 (identical);
`choose` picks, among the people seen around a hit, the one who looks most like the tapped player, or nobody.

Limits: two players dressed alike cannot be told apart this way, and a player who changes their top between the tap
and the hit will not be recognised.
"""
import cv2
import numpy as np

SAME_MIN = 0.86        # below this likeness the best match is "not them". From one real clip: the tapped player scored 0.91+ in 95% of frames, other people under 0.82 in 95%
MARGIN = 0.04          # the best match must beat the runner-up by this much, when both look alike


def look(img, box):
    """Colours of the middle of a person's box (BGR picture; box = x0, y0, x1, y1). None if the box is too small."""
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    w, h = x1 - x0, y1 - y0
    a = img[int(max(0, y0 + 0.18 * h)):int(y0 + 0.72 * h), int(max(0, x0 + 0.25 * w)):int(x1 - 0.25 * w)]
    if a.shape[0] < 8 or a.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    top, low = hsv[:hsv.shape[0] // 2], hsv[hsv.shape[0] // 2:]          # shirt and shorts apart: order matters
    out = []
    for part in (top, low):
        hs = cv2.calcHist([part], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([part], [2], None, [6], [0, 256]).ravel()
        # colourless pixels (white, grey, black) have no meaningful hue: count them by brightness only
        grey = part[..., 1] < 40
        g = np.histogram(part[..., 2][grey], bins=6, range=(0, 256))[0].astype(float)
        hs = cv2.calcHist([part[~grey][None]], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel() if (~grey).any() else hs * 0
        d = np.concatenate([hs, g, v * 0.5]); out.append(d / max(d.sum(), 1e-9))
    return np.concatenate(out) / 2


def same(a, b):
    """Likeness of two descriptions, 0 to 1."""
    if a is None or b is None:
        return 0.0
    return float(np.sqrt(a * b).sum())


def choose(ref, looks):
    """Index of the person in `looks` who is the tapped player, or None if nobody looks enough like them."""
    s = [same(ref, x) for x in looks]
    if not s:
        return None
    k = int(np.argmax(s))
    if s[k] < SAME_MIN:
        return None
    rest = sorted(s, reverse=True)
    if len(rest) > 1 and rest[0] - rest[1] < MARGIN:
        return None                                     # two people look the same: do not guess
    return k


def tapped(boxes, x, y):
    """Which person box the tap is on: the one whose middle the tap is nearest to, measured in that box's own half
    widths and heights. A tap just outside a box (within half its smaller side) still counts.
    Not simply the smallest box holding the tap: a far player standing behind the near one has a small box that
    sits inside the near player's, and a tap on the near player's back then picked the far player (on the one real
    clip tried, 9% of taps on the near player's body)."""
    best = None
    for i, b in enumerate(boxes):
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        if w <= 0 or h <= 0:
            continue
        d = np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))
        if d <= 0.5 * min(w, h):
            off = float(np.hypot((x - (b[0] + b[2]) / 2) / (w / 2), (y - (b[1] + b[3]) / 2) / (h / 2)))
            if best is None or off < best[0]:
                best = (off, i)
    return None if best is None else best[1]
