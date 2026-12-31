"""Swing study: one hit, or two hits side by side, replayed in 3D from a string of named camera views.

    python3 study.py OUT.mp4 SCENE_DIR [NAME] [SCENE_DIR_2 [NAME_2]]

SCENE_DIR is the scratch folder render.py leaves behind (run it with GROUNDIES_TMP=SCENE_DIR): the 3D body in every
frame, the fitted paddle, the hit frame and the video frames themselves.

What it draws, per view:
  - the player's 3D body, coloured from the video's own pixels (see `skin`), standing on a floor with a soft shadow;
  - the paddle;
  - a ribbon along the path of the paddle tip, coloured by how fast the tip is moving (blue slow, red fast);
  - at contact, the tip speed, if the video's real frame rate is known and the paddle was actually seen;
  - the real player from the video in the corner, and the view's name and a line saying what to look at.
With two scenes the swings are lined up at contact and shown side by side.

What it does NOT know, and says so on screen rather than guessing:
  - the back of the player is never seen by the one camera; its colours are spread from the nearest seen surface;
  - when the paddle outline was seen in too few frames of the swing, the ribbon follows the paddle HAND instead and
    is labelled "hand path"; no tip speed is shown;
  - slow-motion footage with no known frame rate gets no speed in mph.
"""
import json, os, subprocess, sys
import cv2
import numpy as np

LT = 0.335                      # grip to tip, metres (same as shotlib)
PW, PH = 640, 720               # one panel
BEFORE, AFTER = 20, 12          # frames of swing shown either side of contact
SEEN_MIN = 0.6                  # share of swing frames the fitted paddle must sit on its outline for a tip path
GAP_MAX = 6                     # ...and the longest run of frames without it that the tip path may be joined across
TILT_MAX = 25.0                 # degrees between the floor's up and the players' own up before the floor is not believed
MPH = 2.237
FOV = 34.0
HOLD = 24                       # output frames the picture rests on contact
FLOOR = (98, 124, 106)          # BGR; used when the video gives no floor colour
SKY_TOP, SKY_LOW = (30, 34, 40), (84, 94, 102)

# name, where the camera sits as (forward, right, up) of the PLAYER (forward = the way the hips face, right = the
# player's own right), distance x, what to look at. 'orbit' turns once round. 'hand' follows the paddle hand.
# The captions only point the eye; none of them claims a measurement. {path} becomes "paddle" or "hand" to match
# what the ribbon really follows.
VIEWS = [
    ("Orbit", "orbit", 1.0, "The whole swing, all the way round"),
    ("Front", (1, 0, 0.12), 1.0, "Watch the shoulders turn toward the net"),
    ("Front right", (0.75, 0.75, 0.15), 1.0, "Watch the bend at the right hip"),
    ("Close-up", (0.85, 0.35, 0.18), 0.55, "Does the wrist angle hold from setup to contact?"),
    ("Over the right shoulder", (-0.35, 0.55, 0.35), 0.7, "Follow the hitting elbow"),
    ("Right side", (0, 1, 0.1), 1.0, "Follow the {path} path through contact"),
    ("Ground level", (0.8, 0.6, "low"), 1.0, "Watch the right knee at contact"),
    ("Rear right", (-0.75, 0.75, 0.15), 1.0, "Watch the shoulders turn through the swing"),
    ("Rear", (-1, 0, 0.15), 1.0, "Watch the weight move into the ball"),
    ("Rear left", (-0.75, -0.75, 0.15), 1.0, "Watch the other side of the turn"),
    ("Left side", (0, -1, 0.1), 1.0, "Is the {path} path low to high?"),
    ("Overhead", (0.001, 0, 1), 1.0, "The shape of the swing from above"),
    ("Ball flight", "ball", 1.0, "Where the ball goes after contact"),
    ("Grip close-up", "hand", 0.42, "Watch the wrist from setup to contact"),
]
# Which body part the teaching skeleton lights up, per view. Empty = no skeleton.
HIGHLIGHT = {
    "Front": "shoulders", "Front right": "hip", "Close-up": "wrist",
    "Over the right shoulder": "elbow", "Right side": "arm", "Ground level": "knee",
    "Rear right": "shoulders", "Rear": "hips", "Grip close-up": "wrist",
}
CHECK_VIEW = ("From the real camera", "camera", 1.0, "Check: this must match the video in the corner")


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def smooth(a, n=5):
    """Running mean over n frames (n = 3 uses 1-2-1 weights), ends held."""
    k = np.array([1, 2, 1]) / 4 if n == 3 else np.ones(n) / n
    return np.stack([np.convolve(np.pad(a[:, c], len(k) // 2, mode="edge"), k, mode="valid") for c in range(a.shape[1])], 1)


def ramp(x):
    """0..1 -> BGR, blue-green-yellow-red."""
    stops = np.array([[235, 200, 60], [150, 225, 90], [70, 225, 240], [60, 150, 250], [50, 60, 235]], float)
    x = np.clip(np.asarray(x, float), 0, 1) * (len(stops) - 1); i = np.minimum(x.astype(int), len(stops) - 2); t = (x - i)[..., None]
    return stops[i] * (1 - t) + stops[i + 1] * t


def path_speed(raw):
    """Metres a frame along a path, from the positions as measured: half the distance between the frame before and
    the frame after. (Taking it from a smoothed path reads low at contact, where the paddle is turning fastest:
    a 5-frame mean of a real-speed swing lost about a third.)"""
    raw = np.asarray(raw, float)
    if len(raw) < 2:
        return np.zeros(len(raw))
    return np.linalg.norm(np.gradient(raw, axis=0), axis=1)


def tip_path(G, A, hand, ok):
    """Where the paddle tip is in every frame, using the fitted paddle ONLY in the frames where it fitted (ok).
    In between, the tip's place relative to the hand is carried across from the fitted frame before to the one after
    (the hand itself is known in every frame). Frames before the first or after the last fitted one hold the nearest."""
    G, A, hand, ok = np.asarray(G, float), np.asarray(A, float), np.asarray(hand, float), np.asarray(ok, bool)
    off = G + A * LT - hand
    if not ok.any():
        return hand.copy()
    good = np.nonzero(ok)[0]; t = np.arange(len(ok)); o = np.stack([np.interp(t, good, off[good, c]) for c in range(3)], 1)
    o = unit(o) * np.interp(t, good, np.linalg.norm(off[good], axis=1))[:, None]          # keep the paddle's length through the join
    return hand + o


def longest_gap(ok):
    """The longest run of False."""
    best = run = 0
    for v in ok:
        run = 0 if v else run + 1; best = max(best, run)
    return best


def level(up):
    """The turn that stands the direction `up` upright (onto +y), or None if it already is within TILT_MAX degrees."""
    u = unit(up); y = np.array([0, 1.0, 0]); c = float(np.clip(u @ y, -1, 1))
    if np.degrees(np.arccos(c)) <= TILT_MAX:
        return None
    ax = np.cross(u, y); s_ = np.linalg.norm(ax); ax = ax / (s_ + 1e-12); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + s_ * K + (1 - c) * K @ K


def facing(kp):
    """The level direction the player faces: square to the line through the hips, on the side the head is on,
    middle value over the frames given. kp: frames x (head, one hip, other hip) x 3, world."""
    kp = np.asarray(kp, float); sd = kp[:, 2] - kp[:, 1]; sd[:, 1] = 0; sd = unit(sd)
    fc = np.stack([-sd[:, 2], np.zeros(len(sd)), sd[:, 0]], 1); mid = (kp[:, 1] + kp[:, 2]) / 2
    sg = np.sign(((kp[:, 0] - mid) * fc).sum(1)); sg[sg == 0] = 1
    fw = np.median(fc * sg[:, None], axis=0); fw[1] = 0
    return unit(fw)


def project_cam(V, f, W, H):
    return np.stack([f * V[:, 0] / V[:, 2] + W / 2, f * V[:, 1] / V[:, 2] + H / 2], 1), V[:, 2]


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); vn = np.zeros((len(V), 3))
    for c in range(3):
        for a in range(3):
            vn[:, a] += np.bincount(F[:, c], fn[:, a], len(V))
    return unit(vn)


def near_grid(uv, dep, W, H, s=4, grow=3):
    """A coarse picture of the nearest depth of a set of points, for 'is something in front of this?'."""
    gx = np.clip((uv[:, 0] / s).astype(int), 0, W // s); gy = np.clip((uv[:, 1] / s).astype(int), 0, H // s)
    zb = np.full((H // s + 1, W // s + 1), 1e9, np.float32); np.minimum.at(zb, (gy, gx), dep.astype(np.float32))
    return cv2.erode(zb, np.ones((grow, grow), np.uint8)), gx, gy


class Scene:
    def __init__(self, d, name=""):
        self.d = d
        z = np.load(f"{d}/game_scene.npz", allow_pickle=True)
        self.d, self.name = d, name
        hits = z["hits"]
        if not len(hits):
            raise SystemExit(f"{d}: no hit in this clip")
        hk = int(os.environ.get("STUDY_HIT", "0"))             # which of the clip's hits, in order
        if hk >= len(hits):
            raise SystemExit(f"{d}: no such hit ({hk})")
        self.fh, self.p = int(hits[hk][0]), int(hits[hk][1])
        p = self.p
        if f"Gw{p}" not in z.files:
            raise SystemExit(f"{d}: no paddle hand found for the player who hit")
        self.Vall = np.load(f"{d}/gs_V.npy", mmap_mode="r")            # every player, camera space
        self.V = self.Vall[p]
        Vw_all = np.load(f"{d}/gs_Vw.npy", mmap_mode="r")
        # Light temporal smooth of the body: SAM 3D Body jitter is the main source of a flickering mesh.
        raw_vw = np.array(Vw_all[p], float)
        sm = raw_vw.copy()
        if len(raw_vw) >= 3:
            ker = np.array([1.0, 2.0, 1.0]) / 4
            for c in range(3):
                sm[:, :, c] = np.stack([np.convolve(np.pad(raw_vw[:, j, c], 1, mode="edge"), ker, mode="valid") for j in range(raw_vw.shape[1])], 1)
        self.Vw = sm.astype(np.float32)                               # world: x right, y up, z away; floor is y = 0
        self.Fw = None                                                 # the standard athletic body in the same pose (studio reel), same smoothing
        if os.path.exists(f"{d}/gs_Fw.npy"):
            rf = np.array(np.load(f"{d}/gs_Fw.npy", mmap_mode="r")[p], float); sf = rf.copy()
            if len(rf) >= 3:
                for c in range(3):
                    sf[:, :, c] = np.stack([np.convolve(np.pad(rf[:, j, c], 1, mode="edge"), np.array([1.0, 2.0, 1.0]) / 4, mode="valid") for j in range(rf.shape[1])], 1)
            self.Fw = sf.astype(np.float32)
        self.masks = np.load(f"{d}/gs_masks.npy", mmap_mode="r") if os.path.exists(f"{d}/gs_masks.npy") else None   # paddle outlines, half size
        self.T = len(self.Vw); self.faces = z["faces"].astype(np.int64)
        if not 0 <= self.fh < self.T:
            raise SystemExit(f"{d}: hit frame outside the clip")
        self.W, self.H = [int(v) for v in z["WH"]]; self.f = float(z["focal"]); self.fps = float(z["fps"])
        # The world's floor comes from the lowest points of the bodies (render.py). With one player in a short clip that
        # fit can be far out, and then the body leans in every view. render.py also saves the players' own up (head over
        # ankles, middle value over the clip): when the two disagree by more than TILT_MAX degrees the floor is not
        # believed, the world is stood upright on the players' own up, and the video says so.
        self.Rw = level(z["upb"].astype(float)) if "upb" in z.files else None
        self.yoff = 0.0; self.relevelled = self.Rw is not None
        if self.relevelled:
            self.yoff = float(np.median([(np.array(self.Vw[i]).astype(float)[::10] @ self.Rw.T)[:, 1].min() for i in range(0, self.T, max(1, self.T // 20))]))
        pos = (lambda X: X.astype(float) @ self.Rw.T - [0, self.yoff, 0]) if self.relevelled else (lambda X: X.astype(float))
        dirn = (lambda X: X.astype(float) @ self.Rw.T) if self.relevelled else (lambda X: X.astype(float))
        self.G, self.A, self.N = pos(z[f"Gw{p}"]), dirn(z[f"Aw{p}"]), dirn(z[f"Nw{p}"])
        # Drawing copies: a light smooth so the paddle does not flicker. Measurement still uses G, A, N as fitted.
        self.Gdraw = smooth(self.G, 3) if len(self.G) >= 3 else self.G
        self.Adraw = unit(smooth(self.A, 3)) if len(self.A) >= 3 else self.A
        self.Ndraw = unit(smooth(self.N, 3)) if len(self.N) >= 3 else self.N
        self.measured = z[f"measured{p}"].astype(bool)
        if f"fits{p}" in z.files:                              # stricter: the outline was seen AND the fitted paddle covers it
            self.measured = self.measured & z[f"fits{p}"].astype(bool)
        self.hand = pos(z[f"hand{p}"])                 # paddle hand, world space
        self.a0, self.a1 = max(0, self.fh - BEFORE), min(self.T - 1, self.fh + AFTER)
        if f"kp{p}" in z.files:                                # head and both hips: the way the hips face, over this swing, in the levelled world
            self.fw = facing(pos(z[f"kp{p}"])[self.a0:self.a1 + 1])
        else:                                                  # older scenes: render.py's own answer (whole clip, and wrong if the floor was)
            fw = dirn(z[f"hfwd{p}"]); fw[1] = 0; self.fw = unit(fw)
        self.rt = np.cross([0, 1.0, 0], self.fw)                                 # the player's right: world is left-handed (x right, y up, z away)
        sw = slice(self.a0, self.a1 + 1)
        self.seen_share_paddle = float(self.measured[sw].mean())
        self.tip_seen = self.seen_share_paddle >= SEEN_MIN and longest_gap(self.measured[sw]) <= GAP_MAX
        raw = tip_path(self.G, self.A, self.hand, self.measured) if self.tip_seen else self.hand
        self.kind = "paddle tip" if self.tip_seen else "hand"
        self.joined = (~self.measured) if self.tip_seen else np.zeros(self.T, bool)      # frames where the tip is carried across, not seen
        # the drawn line is smoothed for the eye (less at real speed, where a swing is only a few frames long);
        # the speed is NOT taken from the smoothed line
        self.path = smooth(raw, 3 if self.fps > 0 else 5)
        v = path_speed(raw)
        self.speed = v if self.fps > 0 else np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")   # metres a frame
        # a number is shown only if the paddle fitted in the frame before, at and after contact: those three make it
        near = self.measured[max(0, self.fh - 1):self.fh + 2]
        self.tip_mps = float(v[self.fh]) * self.fps if (self.tip_seen and self.fps > 0 and len(near) == 3 and near.all()) else None
        body = self.body(self.fh)
        self.centre = body.mean(0); self.centre[1] = 0
        self.height = float(body[:, 1].max())
        if f"dom{p}" in z.files:                               # which hand holds the paddle, as the paddle fit decided
            self.hand_side = 1.0 if str(z[f"dom{p}"]) == "right" else -1.0
        else:                                                  # older scenes: which side of the body the paddle hand is on, frame by frame
            ids = range(self.a0, self.a1 + 1, 3); side = np.median([(self.hand[i] - self.body(i)[::40].mean(0)) @ self.rt for i in ids])
            self.hand_side = 1.0 if side >= 0 else -1.0
        # camera position in the world, from the two copies of the body: Vw = V @ M + t
        v0 = np.array(self.V[self.fh]).astype(float)[::20]; M_ = np.linalg.lstsq(np.c_[v0, np.ones(len(v0))], body[::20], rcond=None)[0]
        self.M, self.cam_eye = M_[:3], M_[3]
        self.mirrored = bool(np.linalg.det(self.M) > 0)        # camera space is right-handed, the world left-handed: must be negative
        if self.mirrored:
            raise SystemExit(f"{d}: the 3D scene is mirrored against the video")
        # how far the cameras stand back: the body and the whole path, with room for the words above
        pts = np.concatenate([body[::40], self.path[sw]]); top = max(self.height, float(pts[:, 1].max())) + 0.08
        self.look = top / 2 * 0.92
        rh = float(np.linalg.norm((pts - self.centre)[:, [0, 2]], axis=1).max())
        tv = np.tan(np.radians(FOV) / 2); self.reach = rh
        self.D = float(np.clip(max((top / 2) / 0.70 / tv, rh / (tv * PW / PH) * 0.8), 4.2, 7.5))
        self.cols = skin(self)
        self.boxes = self._boxes()
        self.floor = floor_colour(self)
        self._cut = {}; self._bg = {}
        self.Kw = pos(z[f"Kw{p}"]) if f"Kw{p}" in z.files else None     # 70 joints, world
        self.Kc = np.asarray(z[f"Kc{p}"], float) if f"Kc{p}" in z.files else None
        self.K2 = np.asarray(z[f"K2{p}"], float) if f"K2{p}" in z.files else None
        self.ball = None
        if "ballS" in z.files and "Cm" in z.files:
            self.ball = np.asarray(z["ballS"], float)
        self.bounces = [int(v) for v in z["bnc"]] if "bnc" in z.files else []
        self.two_handed = False
        if self.Kw is not None:
            dhands = np.linalg.norm(self.Kw[:, 41] - self.Kw[:, 62], axis=1)
            self.two_handed = bool(np.median(dhands[self.a0:self.a1 + 1]) < 0.28)
        self.angles = self.chain = self.foot = self.calls = None
        try:
            import joints, chain, footwork, callouts
            if self.Kc is not None:
                up = np.array([0.0, -1.0, 0.0])
                hand = "right" if self.hand_side > 0 else "left"
                self.angles = joints.series(self.Kc, up, hand, self.K2, contact=self.fh, path=self.Kc[:, 41 if hand == "right" else 62], a0=self.a0, a1=self.a1)
                fps = self.fps if self.fps > 0 else 30.0
                self.chain = chain.measure(self.Kc, fps=fps, hand=hand, contact=self.fh, a0=self.a0, a1=self.a1)
                self.foot = footwork.measure(self.Kc, fps=fps, hand=hand, contact=self.fh, bounces=self.bounces, a0=self.a0, a1=self.a1)
            self.calls = callouts.from_trail(self.path, self.fh, self.a0)
        except Exception:
            pass
        # Peak tip speed over the swing, for the Peak label. Same honesty rule as tip speed at contact.
        sw = slice(self.a0, self.a1 + 1)
        self.peak_mps = None
        if self.tip_seen and self.fps > 0:
            self.peak_mps = float(np.nanmax(self.speed[sw])) * self.fps
            self.peak_frame = self.a0 + int(np.nanargmax(self.speed[sw]))

    def body(self, i):
        """The player's body at frame i, in the (levelled) world."""
        X = np.array(self.Vw[i]).astype(float)
        return X @ self.Rw.T - [0, self.yoff, 0] if self.relevelled else X

    def body_fit(self, i):
        """The standard athletic body at frame i, placed exactly as body(i) is. None if the clip has none."""
        if self.Fw is None:
            return None
        X = np.array(self.Fw[i]).astype(float)
        return X @ self.Rw.T - [0, self.yoff, 0] if self.relevelled else X

    def frame(self, i):
        return cv2.imread(f"{self.d}/gfr/{i:04d}.png")

    def to_cam(self, X):
        """World points back into the real camera's space."""
        return (np.asarray(X, float) - self.cam_eye) @ np.linalg.inv(self.M)

    def _boxes(self):
        """A box in the video round the player for each swing frame: one size throughout, following the player
        smoothly so it does not jitter."""
        ids = list(range(self.a0, self.a1 + 1)); lo = []; hi = []
        for i in ids:
            uv, _ = project_cam(np.array(self.V[i]).astype(float)[::8], self.f, self.W, self.H); lo.append(uv.min(0)); hi.append(uv.max(0))
            if self.masks is not None and self.masks[self.p, i].any():           # room for the paddle too
                ys, xs = np.nonzero(self.masks[self.p, i]); s = self.W / self.masks.shape[3]
                lo[-1] = np.minimum(lo[-1], [xs.min() * s, ys.min() * s]); hi[-1] = np.maximum(hi[-1], [xs.max() * s, ys.max() * s])
        lo, hi = np.array(lo), np.array(hi); size = (hi - lo).max(0) * 1.08 + 8; mid = smooth((lo + hi) / 2, 5)
        return {i: (mid[n] - size / 2, mid[n] + size / 2) for n, i in enumerate(ids)}

    def cutout(self, i, ih=210, wmax=230):
        """The real player at frame i, cut out of the video: the pixels under the 3D body laid back over the
        picture, plus this player's paddle outline. Returns (picture, how solid each pixel is), or None."""
        if i in self._cut:
            return self._cut[i]
        if not self.boxes or i not in self.boxes:
            return None
        (x0, y0), (x1, y1) = self.boxes[i]; fr = self.frame(i); out = None
        if fr is not None and x1 > x0 + 8 and y1 > y0 + 8:
            k = min(ih / (y1 - y0), wmax / (x1 - x0)); iw, ih_ = max(2, int((x1 - x0) * k)), max(2, int((y1 - y0) * k))
            A = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], float)                  # the box may hang over the edge of the picture
            c = cv2.warpAffine(fr, A, (iw, ih_), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            uv, _ = project_cam(np.array(self.V[i]).astype(float), self.f, self.W, self.H); uv = (uv - [x0, y0]) * k
            m = np.zeros((ih_, iw), np.uint8); cv2.fillPoly(m, list(np.round(uv[self.faces] * 16).astype(np.int32)), 255, shift=4)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            if self.masks is not None:
                pm = np.ascontiguousarray(self.masks[self.p, i]).astype(np.uint8) * 255; s = self.W / pm.shape[1]
                pm = cv2.warpAffine(pm, np.array([[k * s, 0, -x0 * k], [0, k * s, -y0 * k]], float), (iw, ih_), flags=cv2.INTER_LINEAR)
                m = np.maximum(m, cv2.dilate(pm, np.ones((3, 3), np.uint8)))
            out = (c, cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32) / 255)
        self._cut[i] = out
        return out


def skin(S):
    """A colour for every point of the body, taken from the video. In each swing frame the body is laid over the
    picture; a point takes the pixel under it if it faces the camera, no nearer part of this body or of another
    player's body covers it, and no paddle outline lies over it. Over the frames a point keeps the colours that agree
    with its middle value, so something that passes in front for a few frames (a ball, a person the 3D does not
    know about) is thrown out. Points the camera never saw (the far side of the player) take the colour of the
    seen surface around them, spread across the body."""
    nV = S.V.shape[1]; F = S.faces; P = S.Vall.shape[0]
    fr_ids = sorted({int(v) for v in np.linspace(0, S.T - 1, min(S.T, 48))} | {S.fh})     # the whole clip, not just the swing: more of the body gets seen, and more often
    px = np.zeros((len(fr_ids), nV, 3), np.float32); wt = np.zeros((len(fr_ids), nV), np.float32)
    for n, i in enumerate(fr_ids):
        img = S.frame(i)
        if img is None:
            continue
        V = np.array(S.V[i]).astype(float); uv, dep = project_cam(V, S.f, S.W, S.H)
        vn = vertex_normals(V, F); face = -(vn * unit(V)).sum(1)
        if np.median(face) < 0 and (face > 0).mean() < 0.3:
            face = -face
        zb, gx, gy = near_grid(uv, dep, S.W, S.H)
        ok = (face > 0.3) & (dep <= zb[gy, gx] + 0.06) & (uv[:, 0] >= 1) & (uv[:, 0] < S.W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < S.H - 1)
        for q in range(P):                                   # another player standing in front
            if q == S.p:
                continue
            Vq = np.array(S.Vall[q, i]).astype(float)
            if not np.isfinite(Vq).all() or Vq[:, 2].min() <= 0.1:
                continue
            uq, dq = project_cam(Vq, S.f, S.W, S.H); zq, _, _ = near_grid(uq, dq, S.W, S.H, grow=5); ok &= dep <= zq[gy, gx] + 0.05
        xi = np.clip(uv[:, 0].astype(int), 0, S.W - 1); yi = np.clip(uv[:, 1].astype(int), 0, S.H - 1)
        if S.masks is not None:                              # any paddle lying over the body
            pm = np.zeros(S.masks.shape[2:], np.uint8)
            for q in range(S.masks.shape[0]):
                pm |= np.ascontiguousarray(S.masks[q, i]).astype(np.uint8)
            pm = cv2.dilate(pm, np.ones((7, 7), np.uint8)); sx = pm.shape[1] / S.W; sy = pm.shape[0] / S.H
            ok &= pm[np.clip((yi * sy).astype(int), 0, pm.shape[0] - 1), np.clip((xi * sx).astype(int), 0, pm.shape[1] - 1)] == 0
        px[n] = cv2.GaussianBlur(img, (3, 3), 0)[yi, xi]; wt[n] = np.where(ok, face ** 2, 0.0)
    got = wt > 0; cnt = got.sum(0)
    mid = np.ma.median(np.ma.array(px, mask=np.repeat(~got[..., None], 3, 2)), axis=0).filled(0)       # middle value, per colour channel
    agree = np.abs(px - mid[None]).sum(2) < 90; w = wt * agree
    wsum = w.sum(0); seen = (wsum > 0.3) & (cnt >= min(3, len(fr_ids))); S.seen_share = float(seen.mean())
    cols = np.where(seen[:, None], (px * w[..., None]).sum(0) / np.maximum(wsum, 1e-6)[:, None], 0.0).astype(float)
    seen2 = seen.copy()
    if not seen.all() and seen.any():
        cols, seen2 = through(S, cols, seen)
    S.guessed_share = float(1 - seen2.mean())
    cols = spread(cols, seen2, F)                             # what is still missing: from the neighbours on the surface
    return spread(cols, seen, F, rounds=3)                    # and a light blur over everything that was guessed


def through(S, cols, seen, thick=0.24):
    """A first guess for points the camera never saw: the colour of the seen surface straight in front of them,
    if that surface is within a body part's thickness (the back of a shirt takes the front's colour, the back of
    a leg the front's). Asked in several frames; the middle answer is kept."""
    ids = sorted({int(v) for v in np.linspace(S.a0, S.a1, 7)}); need = np.nonzero(~seen)[0]; got = []
    for i in ids:
        V = np.array(S.V[i]).astype(float); uv, dep = project_cam(V, S.f, S.W, S.H); s = 3
        gx = np.clip((uv[:, 0] / s).astype(int), 0, S.W // s); gy = np.clip((uv[:, 1] / s).astype(int), 0, S.H // s); cell = gy * (S.W // s + 1) + gx
        front = np.full((S.H // s + 1) * (S.W // s + 1), -1, np.int64); sv = np.nonzero(seen)[0]; o = sv[np.argsort(-dep[sv])]
        front[cell[o]] = o                                       # the nearest seen point in each cell wins (written last)
        f = front[cell[need]]; ok = (f >= 0) & (np.abs(dep[need] - dep[np.maximum(f, 0)]) < thick) & (dep[need] > dep[np.maximum(f, 0)])
        c = np.full((len(need), 3), np.nan); c[ok] = cols[f[ok]]; got.append(c)
    got = np.array(got); n = np.isfinite(got[..., 0]).sum(0); fill = n >= max(2, len(ids) // 3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # points with no answer in any frame stay empty
        mid = np.nanmedian(got, axis=0)
    cols = cols.copy(); seen2 = seen.copy(); cols[need[fill]] = mid[fill]; seen2[need[fill]] = True
    return cols, seen2


def spread(cols, seen, F, rounds=25):
    """Fill the points with no colour from their neighbours on the surface, outward from the coloured ones, then even
    the filled part out. Points on a piece of surface with no coloured point at all come out mid grey."""
    nV = len(cols); cols = cols.copy()
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); have = seen.copy()

    def around(mask):                                        # sum and count of the neighbours in mask, for every point
        src = mask[e[:, 0]]; a, b = e[src, 0], e[src, 1]
        return np.stack([np.bincount(b, cols[a, c], nV) for c in range(3)], 1), np.bincount(b, minlength=nV)
    for _ in range(1000):
        if have.all():
            break
        s_, n_ = around(have); new = (~have) & (n_ > 0)
        if not new.any():
            break
        cols[new] = s_[new] / n_[new][:, None]; have |= new
    cols[~have] = (150, 150, 150)
    everyone = np.ones(nV, bool)
    for _ in range(rounds):                              # soften the guessed part only
        s_, n_ = around(everyone); cols[~seen] = (s_[~seen] / np.maximum(n_[~seen], 1)[:, None])
    return cols


def floor_colour(S):
    """The colour of the ground near the player, from the video: the middle colour of the floor points within 2.5 m
    that are in the picture and not under the player. Falls back to a plain green-grey."""
    try:
        img = S.frame(S.fh)
        g = np.stack(np.meshgrid(np.arange(-2.5, 2.51, 0.125), np.arange(-2.5, 2.51, 0.125)), -1).reshape(-1, 2)
        g = g[np.linalg.norm(g, axis=1) > 0.5]; P = np.c_[g[:, 0] + S.centre[0], np.zeros(len(g)), g[:, 1] + S.centre[2]]
        uv, dep = project_cam(S.to_cam(P), S.f, S.W, S.H)
        ok = (dep > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < S.W) & (uv[:, 1] >= 0) & (uv[:, 1] < S.H)
        ub, _ = project_cam(np.array(S.V[S.fh]).astype(float)[::10], S.f, S.W, S.H); bx0, by0 = ub.min(0) - 6; bx1, by1 = ub.max(0) + 6
        ok &= ~((uv[:, 0] > bx0) & (uv[:, 0] < bx1) & (uv[:, 1] > by0) & (uv[:, 1] < by1))
        if img is None or ok.sum() < 60:
            return FLOOR
        c = np.median(cv2.GaussianBlur(img, (5, 5), 0)[uv[ok, 1].astype(int), uv[ok, 0].astype(int)].astype(float), axis=0)
        c = c * 0.8 + c.mean() * 0.2                          # a little greyer, so the player stands out
        return tuple(float(v) for v in np.clip(c * min(1.0, 150 / max(c.max(), 1)), 30, 200))
    except Exception:
        return FLOOR


class Cam:
    """A camera in the world (x right, y up, z away: left-handed). Looking along +z, world +x lands on the right of
    the picture and world +y at the top: nothing is mirrored."""
    def __init__(self, eye, at, fov=FOV, w=PW, h=PH):
        self.eye = np.asarray(eye, float); fw = unit(np.asarray(at, float) - self.eye)
        up = np.array([0, 1.0, 0]) if abs(fw[1]) < 0.97 else np.array([0, 0, 1.0])
        rt = unit(np.cross(up, fw)); self.R = np.stack([rt, -np.cross(fw, rt), fw])      # picture y runs down
        self.f = h / 2 / np.tan(np.radians(fov) / 2); self.w, self.h = w, h

    def __call__(self, X):
        c = (np.asarray(X, float) - self.eye) @ self.R.T
        z = np.maximum(c[..., 2], 1e-3)
        return np.stack([self.f * c[..., 0] / z + self.w / 2, self.f * c[..., 1] / z + self.h / 2], -1), c[..., 2]


def backdrop(cam, centre, floor=FLOOR):
    img = np.zeros((cam.h, cam.w, 3), np.uint8)
    g = np.linspace(0, 1, cam.h)[:, None, None] ** 1.5
    img[:] = (np.array(SKY_TOP) * (1 - g) + np.array(SKY_LOW) * g).astype(np.uint8)
    # floor: one colour, darker with distance, with a faint line every metre so the eye can read the ground and
    # the turn of the camera. These are NOT court lines.
    n = 10; c = np.round(centre); base = np.array(floor, float); h = 0.5; R = int(n / h)
    ix, iz = np.meshgrid(np.arange(-R, R), np.arange(-R, R)); ix, iz = ix.ravel(), iz.ravel()
    q = np.stack([np.stack([ix, 0 * ix, iz], 1), np.stack([ix + 1, 0 * ix, iz], 1), np.stack([ix + 1, 0 * ix, iz + 1], 1), np.stack([ix, 0 * ix, iz + 1], 1)], 1) * h
    q = q * [1, 0, 1] + [c[0], 0, c[2]]; uv, d = cam(q.reshape(-1, 3)); uv = uv.reshape(-1, 4, 2); d = d.reshape(-1, 4)
    fade = np.clip(1 - np.hypot(ix + 0.5, iz + 0.5) * h / n, 0, 1)
    ok = (d.min(1) > 0.2) & (fade > 0) & (np.abs(uv).max((1, 2)) < 20000); o = np.argsort(-d.mean(1))
    pts = np.round(uv * 16).astype(np.int32)
    for k in o[ok[o]]:
        col = base * (0.42 + 0.58 * fade[k] ** 0.8) + np.array(SKY_LOW) * 0.0
        cv2.fillConvexPoly(img, pts[k], [int(v) for v in col], lineType=cv2.LINE_AA, shift=4)
    for k in range(-n, n + 1):
        for a, b in ((np.array([k, 0, -n]), np.array([k, 0, n])), (np.array([-n, 0, k]), np.array([n, 0, k]))):
            t = np.linspace(0, 1, 41)[:, None]; L = (a * (1 - t) + b * t) + [c[0], 0, c[2]]; u, dd = cam(L)
            f2 = np.clip(1 - np.linalg.norm(L - [c[0], 0, c[2]], axis=1) / n, 0, 1)
            for j in range(40):
                if dd[j] > 0.3 and dd[j + 1] > 0.3 and f2[j] > 0.05 and np.abs(u[j:j + 2]).max() < 20000:
                    col = base * (0.42 + 0.58 * f2[j] ** 0.8) * 1.0 + 14 * f2[j]
                    cv2.line(img, tuple(np.round(u[j] * 4).astype(int)), tuple(np.round(u[j + 1] * 4).astype(int)), [int(v) for v in np.clip(col, 0, 255)], 1, cv2.LINE_AA, 2)
    return img


def draw_mesh(img, cam, V, F, cols, light, extra=None):
    """Triangles, far to near, each lit by the smooth surface direction at its corners (so the body does not look
    faceted). extra: (triangles Nx3x3, colours) for the paddle, drawn two-sided."""
    uv, dep = cam(V); tri = uv[F]
    fn = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); mid = V[F].mean(1)
    out = (fn * (mid - V.mean(0))).sum(1); sign = 1.0 if np.median(out) > 0 else -1.0           # make normals point out of the body
    fn = fn * sign; toward = (fn * unit(cam.eye - mid)).sum(1)
    keep = (toward > 0) & (dep[F].min(1) > 0.1)
    vn = vertex_normals(V, F) * sign
    lit = np.clip((vn * light).sum(1), -0.3, 1); rim = 1 - np.clip((vn * unit(cam.eye - V)).sum(1), 0, 1)
    vs = 0.72 + 0.30 * lit - 0.16 * rim ** 2                 # the video's own light is already in the colours: keep ours gentle
    fc = cols[F].mean(1) * vs[F].mean(1)[:, None]
    pts = [tri[keep]]; cc = [fc[keep]]; dd = [dep[F].mean(1)[keep]]
    if extra is not None:
        T3, C3 = extra; u3, d3 = cam(T3.reshape(-1, 3)); u3 = u3.reshape(-1, 3, 2); d3 = d3.reshape(-1, 3)
        ok = d3.min(1) > 0.1; pts.append(u3[ok]); cc.append(C3[ok]); dd.append(d3.mean(1)[ok] - 0.01)
    pts = np.concatenate(pts); cc = np.clip(np.concatenate(cc), 0, 255).astype(np.int32); dd = np.concatenate(dd)
    o = np.argsort(-dd); pi = np.round(pts[o] * 16).astype(np.int32); cc = cc[o].tolist()
    for q in range(len(o)):
        cv2.fillConvexPoly(img, pi[q], cc[q], lineType=cv2.LINE_AA, shift=4)
    return uv, dep


def shadow(img, cam, V):
    """The body's shadow on the floor, from a light high up and a little to one side."""
    L = np.array([0.30, -1.0, 0.22]); P = V - L * (V[:, 1:2] / L[1]); P[:, 1] = 0; uv, d = cam(P); uv = uv[d > 0.2]
    if len(uv) < 8:
        return
    xy = np.round(uv).astype(int); ok = (xy[:, 0] >= 0) & (xy[:, 0] < cam.w) & (xy[:, 1] >= 0) & (xy[:, 1] < cam.h); xy = xy[ok]
    m = np.zeros(img.shape[:2], np.uint8); m[xy[:, 1], xy[:, 0]] = 255
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((7, 7), np.uint8)), (0, 0), 4).astype(np.float32) / 255 * 0.45
    img[:] = (img * (1 - m[..., None])).astype(np.uint8)


def paddle_tris(G, a, n):
    """Paddle as triangles in world space: handle, and a rounded face 0.20 m wide."""
    s = np.cross(a, n); out = []; col = []
    hw = 0.016; h0, h1 = G - a * 0.02, G + a * 0.13
    q = [h0 - s * hw, h0 + s * hw, h1 + s * hw, h1 - s * hw]; out += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]; col += [(225, 225, 225)] * 2
    c = G + a * 0.235; ring = []
    for t in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        x, y = np.cos(t), np.sin(t); r = 1 / (abs(x) ** 4 + abs(y) ** 4) ** 0.25            # squircle
        ring.append(c + s * 0.10 * r * x + a * 0.105 * r * y)
    for k in range(20):
        out.append([c, ring[k], ring[(k + 1) % 20]]); col.append((34, 34, 38))
    return np.array(out, float), np.array(col, float)


def curve(P, sub=6):
    """A smooth curve through the points (Catmull-Rom). Returns the curve and, for each of its points, where it is
    along the frames (0 .. len(P)-1)."""
    P = np.asarray(P, float); n = len(P)
    if n < 3:
        t = np.linspace(0, n - 1, (n - 1) * sub + 1); i = np.minimum(t.astype(int), n - 2); w = (t - i)[:, None]
        return P[i] * (1 - w) + P[i + 1] * w, t
    E = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    t = np.linspace(0, n - 1, (n - 1) * sub + 1); i = np.minimum(t.astype(int), n - 2); u = (t - i)[:, None]
    p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3), t


def ribbon_parts(cam, S, upto, vmax, body=None):
    """The path so far as picture points, colours, and for each step whether the body is in front of it there.
    body: (picture points, depths) of the body's surface, from draw_mesh's camera."""
    P = S.path[S.a0:upto + 1]
    if len(P) < 2:
        return None
    Q, t = curve(P); sp = np.interp(t, np.arange(len(P)), S.speed[S.a0:upto + 1])
    uv, d = cam(Q); col = ramp(sp / max(vmax, 1e-6)); hidden = np.zeros(len(Q), bool)
    pale = np.interp(t, np.arange(len(P)), S.joined[S.a0:upto + 1].astype(float)) > 0.5     # tip not seen here: carried across
    col[pale] = col[pale] * 0.25 + np.array([150, 150, 150]) * 0.75
    if body is not None:
        zb, _, _ = near_grid(body[0], body[1], cam.w, cam.h, s=4, grow=3)
        gx = np.clip((uv[:, 0] / 4).astype(int), 0, cam.w // 4); gy = np.clip((uv[:, 1] / 4).astype(int), 0, cam.h // 4)
        hidden = d > zb[gy, gx] + 0.09
    return uv, d, col, hidden, pale


def ribbon(img, parts, behind):
    """Draw the steps of the path that are behind the body (before the body is drawn) or in front of it (after)."""
    if parts is None:
        return
    uv, d, col, hidden, pale = parts
    seg = [k for k in range(len(uv) - 1) if d[k] > 0.2 and d[k + 1] > 0.2 and (hidden[k] and hidden[k + 1]) == behind and np.abs(uv[k:k + 2]).max() < 20000]
    for th, dark in ((10, True), (6, False)):
        for k in seg:
            c = (24, 24, 28) if dark else [int(v) for v in col[k]]
            cv2.line(img, tuple(np.round(uv[k] * 4).astype(int)), tuple(np.round(uv[k + 1] * 4).astype(int)), c, th - (3 if pale[k] else 0), cv2.LINE_AA, 2)


def text(img, s, x, y, scale=0.6, col=(255, 255, 255), centre=False, bold=1):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, bold)
    if centre:
        x = int(x - w / 2)
    for dx, dy in ((1, 1), (2, 2), (-1, 1), (1, -1)):        # a dark edge from offset copies: a thicker stroke changes the letters' width
        cv2.putText(img, s, (int(x) + dx, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), bold, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)
    return w


def callout(img, cam, S):
    """Tip speed at contact: only with a real frame rate and a paddle that fitted in the frames around contact."""
    if S.tip_mps is None:
        return
    uv, d = cam(S.path[S.fh][None]); u = uv[0]
    if d[0] < 0.2 or not (0 <= u[0] < cam.w and 0 <= u[1] < cam.h):
        return
    v = S.tip_mps; lab = f"Tip ~ {v * MPH:.0f} mph"; sub = f"{v:.1f} m/s"
    bx = int(np.clip(u[0] - 150, 8, cam.w - 150)); by = int(np.clip(u[1] - 86, 104, cam.h - 60))
    cv2.line(img, (int(u[0]), int(u[1])), (bx + 70, by + 44), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (int(u[0]), int(u[1])), 7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(img, (bx, by), (bx + 142, by + 46), (24, 24, 28), -1); cv2.rectangle(img, (bx, by), (bx + 142, by + 46), (90, 90, 90), 1)
    text(img, lab, bx + 8, by + 19, 0.5, bold=1); text(img, sub, bx + 8, by + 38, 0.42, (120, 190, 235))


def camera_for(S, view, k, turn=None, D=None):
    """The camera for one view at swing frame k. turn: 0..1, how far round the orbit has got. D: how far back."""
    name, where, dist, _ = view
    if where == "camera":                                   # where the real camera stood: must look like the video
        return Cam(S.cam_eye, S.centre + [0, S.height / 2, 0], fov=14)
    D = (D or S.D) * dist
    if where == "hand":                                     # from in front, on the side the paddle hand is on
        at = S.hand[np.clip(k, 0, S.T - 1)]; eye = at + unit(S.fw * 0.75 + S.rt * 0.6 * S.hand_side + np.array([0, 0.25, 0])) * D
        return Cam(eye, at, fov=24)
    if where == "ball":                                     # look along the outgoing path; hold on the contact point
        at = S.path[min(S.T - 1, max(S.fh, k))]
        eye = at + unit(-S.fw * 0.4 + S.rt * 0.7 + np.array([0, 0.35, 0])) * (D * 0.85)
        return Cam(eye, at, fov=28)
    at = S.centre + [0, S.look, 0]
    if where == "orbit":
        th = 2 * np.pi * (turn if turn is not None else 0.0); dirn = S.fw * np.cos(th) + S.rt * np.sin(th) + np.array([0, 0.14, 0])
    else:
        low = where[2] == "low"; up = 0.0 if low else where[2]
        dirn = S.fw * where[0] + S.rt * where[1] + np.array([0, up, 0])
        if up >= 0.9:                                 # from above: far enough up to hold the whole path
            D = max(D, S.reach / (np.tan(np.radians(FOV) / 2) * PW / PH) * 1.05) + S.look
    eye = at + unit(dirn) * D
    if where != "orbit" and low:                            # ground level: the lens just above the floor
        eye[1] = 0.12; at = at * [1, 0.8, 1]
    return Cam(eye, at)


def panel(S, view, k, hold, turn=None, D=None):
    """One player's picture for one view at swing frame k."""
    cam = camera_for(S, view, k, turn, D); still = view[1] not in ("orbit", "hand", "ball"); key = view[0]
    if still and key in S._bg:                              # the camera does not move in this view: draw the floor once
        img = S._bg[key].copy()
    else:
        img = backdrop(cam, S.centre, S.floor)
        if still:
            S._bg[key] = img.copy()
    V = S.body(k); shadow(img, cam, V)
    light = unit(np.array([0.3, 0.8, 0.0]) + unit(cam.eye - S.centre) * 0.6)
    shown = bool(S.measured[k])                              # the paddle only where it fitted its outline in this very frame
    vmax = float(np.percentile(S.speed[S.a0:S.a1 + 1], 98))
    parts = ribbon_parts(cam, S, k, vmax, cam(V)); ribbon(img, parts, True)
    Gd, Ad, Nd = getattr(S, "Gdraw", S.G), getattr(S, "Adraw", S.A), getattr(S, "Ndraw", S.N)
    draw_mesh(img, cam, V, S.faces, S.cols, light, paddle_tris(Gd[k], unit(Ad[k]), unit(Nd[k])) if shown else None)
    ribbon(img, parts, False)
    if hold:
        callout(img, cam, S)
    try:
        import study_fx
        Kw = None if S.Kw is None else S.Kw[k]
        study_fx.draw_forearms(img, cam, Kw, getattr(S, "two_handed", False), S.hand_side)
        study_fx.draw_skeleton(img, cam, Kw, HIGHLIGHT.get(view[0]), S.hand_side)
        study_fx.draw_chain_glow(img, cam, Kw, getattr(S, "chain", None), k, S.hand_side)
        study_fx.draw_angles(img, cam, Kw, getattr(S, "angles", None), k, S.hand_side)
        study_fx.draw_speed_labels(img, cam, S, k, hold)
        study_fx.draw_face_and_height(img, cam, S, hold)
        if hold:
            study_fx.draw_callouts(img, S)
        if getattr(S, "chain", None):
            study_fx.draw_legend(img, S.chain, PW - 118, 88)
        if not study_fx.draw_pip_frame(img, S, k):
            cut = S.cutout(k)
            if cut is not None:
                c, a = cut; ih, iw = a.shape; y0, x0 = PH - ih - 34, 12
                sh = cv2.GaussianBlur(a, (0, 0), 5)[..., None] * 0.5; reg = img[y0:y0 + ih, x0:x0 + iw]; reg[:] = (reg * (1 - sh)).astype(np.uint8)
                reg = img[y0:y0 + ih, x0:x0 + iw]; reg[:] = (reg * (1 - a[..., None]) + c * a[..., None]).astype(np.uint8)
                text(img, "from the video", x0, PH - 16, 0.5, (215, 215, 215))
    except Exception:
        cut = S.cutout(k)
        if cut is not None:
            c, a = cut; ih, iw = a.shape; y0, x0 = PH - ih - 34, 12
            sh = cv2.GaussianBlur(a, (0, 0), 5)[..., None] * 0.5; reg = img[y0:y0 + ih, x0:x0 + iw]; reg[:] = (reg * (1 - sh)).astype(np.uint8)
            reg = img[y0:y0 + ih, x0:x0 + iw]; reg[:] = (reg * (1 - a[..., None]) + c * a[..., None]).astype(np.uint8)
            text(img, "from the video", x0, PH - 16, 0.5, (215, 215, 215))
    # bottom right: what the line is, honestly, and what its colours mean
    lines = [S.kind + " path"]                              # large enough to read on a phone, one thing a line
    if S.fps <= 0:
        lines.append("slow motion: no real speeds")
    if S.tip_seen and S.joined[S.a0:S.a1 + 1].any():
        lines.append("grey: paddle not seen, joined up")
    elif not S.tip_seen and not shown:
        lines.append("paddle not clear enough to draw")
    if S.relevelled:
        lines.append("ground not found: stood upright")
    y = PH - 16 - 19 * (len(lines) - 1)
    for ln in lines:
        text(img, ln, PW - 14 - cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0], y, 0.5, (215, 215, 215)); y += 19
    y = PH - 16 - 19 * len(lines) - 4                        # colours run from this swing's slowest to its fastest
    img[y - 8:y - 2, PW - 150:PW - 70] = ramp(np.linspace(0, 1, 80))[None].astype(np.uint8)
    text(img, "slowest", PW - 218, y, 0.5, (215, 215, 215)); text(img, "fastest", PW - 64, y, 0.5, (215, 215, 215))
    return img


_SC = []                                                     # the scenes, shared with the drawing processes


def export(S, out, fit=False):
    """One swing as a file the page's 3D viewer can turn about freely: the body in every frame, its colours, the
    paddle where it was fitted, and the path ribbon. Layout: uint32 header length, JSON header, padding to 4 bytes,
    int16 body points (frames x points x 3, in units of `unit` metres, centred under the player), uint8 colours
    (points x 3, red-green-blue), padding to 4 bytes, uint32 triangles. World: x right, y up, z away from the camera."""
    import struct
    fr = list(range(S.a0, S.a1 + 1)); c = np.array([S.centre[0], 0.0, S.centre[2]]); U = 0.0005
    V = np.stack([np.asarray(S.body_fit(i) if fit else S.body(i), float) - c for i in fr])
    floor = floor_colour(S)
    pads = []
    for i in fr:
        ok = bool(S.measured[max(0, i - 1):i + 2].any())
        pads.append([[round(float(v), 4) for v in (p - c)] for p in paddle_tris(S.G[i], unit(S.A[i]), unit(S.N[i]))[0].reshape(-1, 3)] if ok else None)
    sp = np.asarray(S.speed[S.a0:S.a1 + 1], float); top = float(np.nanpercentile(sp, 98)) if np.isfinite(sp).any() else 1.0
    head = dict(frames=len(fr), points=int(V.shape[1]), triangles=int(len(S.faces)), unit=U, hit=int(S.fh - S.a0), fps=S.fps or None,
                fit=bool(fit), face=getattr(S, 'face_read', None), a0=int(S.a0),
                name=S.name, ribbon=S.kind, height=round(float(S.height), 3), hand=getattr(S, "hand_side", None),
                path=[[round(float(v), 4) for v in (p - c)] for p in S.path[S.a0:S.a1 + 1]],
                speed=[round(float(v) / max(top, 1e-9), 3) if np.isfinite(v) else 0.0 for v in sp],
                tip_mph=round(float(S.tip_mps) * MPH, 1) if getattr(S, "tip_mps", None) else None,
                peak_mph=round(float(S.peak_mps) * MPH, 1) if getattr(S, "peak_mps", None) else None,
                paddle=pads, floor=[int(floor[2]), int(floor[1]), int(floor[0])],
                seen_share=round(float(getattr(S, "seen_share", 0)), 2),
                two_handed=bool(getattr(S, "two_handed", False)),
                angles=getattr(S, "angles", None), chain=getattr(S, "chain", None),
                footwork=getattr(S, "foot", None), callouts=getattr(S, "calls", None),
                joints=None if S.Kw is None else [[[round(float(v), 4) for v in (p - c)] for p in S.Kw[i]] for i in fr],
                note="Colours come from the video. The side the camera never saw is filled in by guess.")
    # Paddle as a pose (grip point, long axis, face normal) so a renderer can place its own paddle model exactly where
    # the fit put it; and the ball. The video gives the ball's direction from the camera but not its distance, so it is
    # placed at the paddle's distance at contact: right at the hit, a guess away from it (ball_note says so).
    head["paddle_pose"] = [[[round(float(v), 4) for v in (S.G[i] - c)], [round(float(v), 4) for v in unit(S.A[i])], [round(float(v), 4) for v in unit(S.N[i])]]
                           if bool(S.measured[max(0, i - 1):i + 2].any()) else None for i in fr]
    try:                                                      # where the real camera stood, so the reel can look from the same side
        head["cam_eye"] = [round(float(v), 3) for v in (np.asarray(S.cam_eye, float) - c)]
    except Exception:
        head["cam_eye"] = None
    head["ball"] = None
    try:
        z = np.load(f"{S.d}/game_scene.npz"); Cm = z["Cm"]; f_ = float(z["focal"]); Wp, Hp = [float(v) for v in z["WH"]]
        Mi = np.linalg.inv(S.M); pc = S.G[S.fh] + unit(S.A[S.fh]) * 0.235; depth = float(((pc - S.cam_eye) @ Mi)[2])
        bl = []
        for i in fr:
            b = S.ball[i] if S.ball is not None and i < len(S.ball) else None
            if b is None or not np.isfinite(b[0]) or abs(i - S.fh) > 20:
                bl.append(None); continue
            px = Cm[i] @ np.array([b[0], b[1], 1.0])
            w = (np.array([(px[0] - Wp / 2) / f_, (px[1] - Hp / 2) / f_, 1.0]) * depth) @ S.M + S.cam_eye
            bl.append([round(float(v), 4) for v in (w - c)])
        head["ball"] = bl; head["ball_note"] = "direction from the video; distance from the camera assumed equal to the paddle's at contact"
    except Exception as e:
        head["ball_note"] = f"no ball: {type(e).__name__}: {e}"[:200]
    hb = json.dumps(head).encode(); hb += b" " * (-len(hb) % 4)
    q = np.clip(np.round(V / U), -32767, 32767).astype("<i2").tobytes()
    cb = np.clip(S.cols[:, ::-1], 0, 255).astype(np.uint8).tobytes(); cb += b"\0" * (-len(cb) % 4)
    with open(out, "wb") as f:
        f.write(struct.pack("<I", len(hb))); f.write(hb); f.write(q + b"\0" * (-len(q) % 4)); f.write(cb); f.write(np.asarray(S.faces, "<u4").tobytes())
    return head


def _draw(job):
    view, o, hold, turn, D = job
    return np.concatenate([panel(S, view, S.fh + o, hold, turn, D) for S in _SC], 1)


def chosen_views(spec):
    """STUDY_VIEWS: '' or 'all' = every view; 'check' = the one from the real camera; else names separated by commas."""
    if spec == "check":
        return [CHECK_VIEW]
    return [v for v in VIEWS if spec in ("", "all") or v[0] in spec.split(",")]


def plan(view, lo, hi):
    """The output frames of one view: (frames from contact, resting on contact?, how far round the orbit). Each swing
    frame is shown twice (half speed) and contact is held. The orbit keeps turning on every output frame, so it
    is smooth; the other cameras stand still, so their repeated frames are drawn once."""
    steps = [(o, False) for o in range(-lo, hi + 1) for _ in range(2)]
    ci = steps.index((0, False)); steps[ci:ci] = [(0, True)] * HOLD
    n = len(steps)
    return [(o, h, (si / n if view[1] == "orbit" else None)) for si, (o, h) in enumerate(steps)]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv); out = argv[0]; a = argv[1:]
    while a and len(_SC) < 2:
        d = a.pop(0); name = a.pop(0) if a and not os.path.isdir(a[0]) else ""
        _SC.append(Scene(d, name))
    scenes = _SC; W = PW * len(scenes); D = max(S.D for S in scenes)       # both players at the same scale
    if os.environ.get("STUDY_EXPORT"):                       # the same swing for the page's own-angle viewer
        try:
            export(scenes[0], os.environ["STUDY_EXPORT"])
        except Exception as e:
            print("export failed:", e, flush=True)
    if os.environ.get("STUDY_FIT") and scenes[0].Fw is not None:   # the same swing on the standard athletic body, for the studio reel
        try:
            export(scenes[0], os.environ["STUDY_FIT"], fit=True)
        except Exception as e:
            print("fit export failed:", e, flush=True)
    if os.environ.get("STUDY_EXPORT_ONLY"):
        return
    lo = min(S.fh - S.a0 for S in scenes); hi = min(S.a1 - S.fh for S in scenes); nfr = 0
    views = chosen_views(os.environ.get("STUDY_VIEWS", ""))
    if not views:
        raise SystemExit("STUDY_VIEWS names no view")
    plans = [plan(v, lo, hi) for v in views]; jobs = []; where = []
    for vi, (view, pl) in enumerate(zip(views, plans)):
        seen = {}
        for o, hold, turn in pl:
            key = (o, hold, turn)
            if key not in seen:
                seen[key] = len(jobs); jobs.append((view, o, hold, turn, D))
            where.append((vi, seen[key]))
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{PH}", "-r", "30", "-i", "-",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-g", "6", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    procs = max(1, int(os.environ.get("STUDY_PROCS", "2")))
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(procs) if procs > 1 else None      # fork: the scenes above are already in memory
    try:
        imgs = pool.imap(_draw, jobs, chunksize=2) if pool else map(_draw, jobs)
        have = {}; it = iter(imgs); nxt = 0; single = len(scenes) == 1 and not scenes[0].name; total = len(where)
        for n_out, (vi, ji) in enumerate(where):
            while ji not in have:                           # pictures arrive in the order they are first needed
                have[nxt] = next(it); nxt += 1
            for old in [q for q in have if q < ji - 1 and jobs[q][0] is not views[vi]]:
                del have[old]
            view = views[vi]; pl = plans[vi]; si = n_out - sum(len(p_) for p_ in plans[:vi]); hold = pl[si][1]
            row = have[ji].copy()
            if len(scenes) == 2:
                cv2.line(row, (PW, 0), (PW, PH), (20, 20, 20), 2)
            for S, x in zip(scenes, (PW / 2, PW * 1.5)):
                if S.name:
                    text(row, S.name, x, 34, 0.7, centre=True)
            kinds = {S.kind for S in scenes}; word = "paddle" if kinds == {"paddle tip"} else ("hand" if kinds == {"hand"} else "paddle or hand")
            text(row, view[0], W / 2, 34 if single else 62, 0.62, (120, 205, 245), centre=True)
            text(row, view[3].format(path=word), W / 2, 64 if single else 92, 0.55, centre=True)
            if hold:
                text(row, "CONTACT", W / 2, 124 if not single else 96, 0.6, (120, 205, 245), centre=True, bold=2)
            cv2.rectangle(row, (0, PH - 5), (W, PH), (40, 40, 40), -1)                    # timeline: the whole study
            cv2.rectangle(row, (0, PH - 5), (int(W * (n_out + 1) / total), PH), (70, 70, 235), -1)
            enc.stdin.write(row.tobytes()); nfr += 1
            if si == len(pl) - 1:
                print(f"view {vi + 1}/{len(views)} {view[0]}", flush=True)
    finally:
        if pool:
            pool.terminate()
        enc.stdin.close(); rc = enc.wait()
    if rc != 0 or not os.path.exists(out) or os.path.getsize(out) < 1000:
        raise SystemExit("the video could not be written")
    rep = dict(frames=nfr, seconds=round(nfr / 30, 1), views=[v[0] for v in views],
               swings=[dict(name=S.name, hit_frame=S.fh, ribbon=S.kind, paddle_seen_share=round(S.seen_share_paddle, 2),
                            body_seen_share=round(S.seen_share, 2), real_fps=S.fps or None, paddle_hand="right" if S.hand_side > 0 else "left", ground_stood_upright=S.relevelled, tip_frames_joined=int(S.joined[S.a0:S.a1 + 1].sum()),
                            tip_mph_at_contact=round(S.tip_mps * MPH, 1) if S.tip_mps is not None else None) for S in scenes])
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))
    del _SC[:]
    return rep


if __name__ == "__main__":
    main()
