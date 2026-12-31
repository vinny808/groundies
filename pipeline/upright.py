"""Which way is up, from the scene itself: the upright edges of posts, fences, walls and banners.

Why: the paddle's face angle is measured against upright. The two estimates there were (a floor fitted to the
player's feet, and head-over-ankles) both lean on the player, and a player in a ready stance leans forward, so they
disagreed by 20 degrees and more and the face angle was withheld. Upright edges in the background do not lean.
In the picture, lines that are truly vertical all point at one "vanishing point"; the direction from the camera to
that point is up (or down). Needs the focal length the body model already assumes.
"""
import numpy as np

NEAR_UPRIGHT = 25.0        # degrees from the picture's vertical a line segment may be to count as possibly upright
LONG = 0.07                # of the picture's height: shorter segments are ignored
INLIER = 2.0               # degrees a segment may miss the common direction by


def segments(gray, boxes=()):
    """Line segments that could be upright edges: x0, y0, x1, y1 rows. boxes: people to leave out (they lean)."""
    import cv2
    H, W = gray.shape[:2]
    lsd = cv2.createLineSegmentDetector(0)
    out = lsd.detect(gray)[0]
    if out is None:
        return np.zeros((0, 4))
    s = out.reshape(-1, 4); d = s[:, 2:] - s[:, :2]; L = np.hypot(d[:, 0], d[:, 1]); ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
    keep = (L >= LONG * H) & (ang <= NEAR_UPRIGHT)
    mid = (s[:, :2] + s[:, 2:]) / 2
    for x0, y0, x1, y1 in boxes:
        keep &= ~((mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1))
    return s[keep]


def up_from_segments(seg, f, W, H):
    """(up, inliers, used) from segments of one or many frames; up is a unit vector in camera space (x right, y down,
    z away) with y < 0, or None if fewer than 6 segments agree."""
    if len(seg) < 6:
        return None, 0, len(seg)
    a = np.c_[(seg[:, 0] - W / 2) / f, (seg[:, 1] - H / 2) / f, np.ones(len(seg))]; b = np.c_[(seg[:, 2] - W / 2) / f, (seg[:, 3] - H / 2) / f, np.ones(len(seg))]
    n = np.cross(a, b); n /= np.linalg.norm(n, axis=1, keepdims=True)          # each segment's plane through the camera
    w = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]); d = np.array([0.0, 1.0, 0.0])
    miss = lambda d_: np.degrees(np.arcsin(np.clip(np.abs(n @ d_), 0, 1)))
    ok = miss(d) <= 30.0                                    # start from the picture's own vertical, then close in
    for gate in (12.0, 5.0, INLIER, INLIER):
        if ok.sum() < 6:
            return None, int(ok.sum()), len(seg)
        M = (n[ok] * w[ok, None]).T @ n[ok]; ev, evec = np.linalg.eigh(M); d = evec[:, 0]; d = d if d[1] > 0 else -d
        ok = miss(d) <= gate
    if ok.sum() < 6 or d[1] < np.cos(np.radians(50)):
        return None, int(ok.sum()), len(seg)
    return -d, int(ok.sum()), len(seg)


def up_of_clip(frames, f, boxes=None, every=8):
    """One up for a clip filmed from a still (or only panning sideways) camera: dict(up, pitch_deg, roll_deg,
    inliers, segments, frames, spread_deg) or None. pitch: camera looking down is positive. spread_deg: how far the
    single frames' own answers lie from the clip's, middle value."""
    import cv2
    H, W = frames[0].shape[:2]; allseg = []; per = []
    for i in range(0, len(frames), every):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        s = segments(g, [] if boxes is None else boxes[i]); allseg.append(s)
        u, k, _ = up_from_segments(s, f, W, H)
        if u is not None:
            per.append(u)
    seg = np.concatenate(allseg) if allseg else np.zeros((0, 4))
    up, k, n = up_from_segments(seg, f, W, H)
    if up is None:
        return None
    spread = float(np.median([np.degrees(np.arccos(np.clip(u @ up, -1, 1))) for u in per])) if per else None
    return dict(up=[float(v) for v in up], pitch_deg=round(float(np.degrees(np.arctan2(-up[2], -up[1]))), 1), roll_deg=round(float(np.degrees(np.arcsin(up[0]))), 1),
                inliers=k, segments=n, frames=len(per), spread_deg=None if spread is None else round(spread, 1))


STRONG_INLIERS, STRONG_SPREAD = 100, 2.0     # enough agreeing edges, and the single frames within this many degrees


def up_of_video(path, f, boxes=None, every=8):
    """up_of_clip for a video file, reading only the frames it uses. boxes: P x T x 4 people boxes, if known."""
    import cv2
    cap = cv2.VideoCapture(path); T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); frames = []; bx = []
    for i in range(0, T, every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read()
        if not ok:
            break
        frames.append(im); bx.append([] if boxes is None else [tuple(float(v) for v in boxes[p][min(i, len(boxes[p]) - 1)]) for p in range(len(boxes))])
    return up_of_clip(frames, f, bx, every=1) if frames else None


def strong(r):
    """Is this estimate good enough to be the only word on which way is up?"""
    return bool(r and r["inliers"] >= STRONG_INLIERS and r["spread_deg"] is not None and r["spread_deg"] <= STRONG_SPREAD)
