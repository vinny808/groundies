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
MPH = 2.237
FLOOR = (98, 124, 106)          # BGR
FLOOR2 = (102, 128, 110)
SKY_TOP, SKY_LOW = (38, 44, 52), (92, 104, 112)

# name, direction the camera sits in (forward, right, up) relative to where the swing goes, distance x, look-at height,
# what to look at. 'orbit' turns once round. 'hand' follows the paddle hand.
VIEWS = [
    ("Orbit", "orbit", 1.0, 0.95, "The whole swing, all the way round"),
    ("Front", (1, 0, 0.12), 1.0, 0.95, "Watch the space under the hitting shoulder"),
    ("Front right", (0.75, 0.75, 0.15), 1.0, 0.95, "Watch the bend at the hips and knees"),
    ("Right side", (0, 1, 0.1), 1.0, 0.95, "Follow the paddle path through contact"),
    ("Rear right", (-0.75, 0.75, 0.15), 1.0, 0.95, "Watch the shoulders turn toward the net"),
    ("Rear", (-1, 0, 0.15), 1.0, 0.95, "Watch the weight move into the ball"),
    ("Left side", (0, -1, 0.1), 1.0, 0.95, "Is the path low to high?"),
    ("Ground level", (0.8, 0.6, -0.02), 1.0, 0.6, "How low does the player get?"),
    ("Overhead", (0.001, 0, 1), 1.05, 0.9, "Compare the shape of the backswing"),
    ("Hand close-up", "hand", 0.42, None, "Watch the wrist from setup to contact"),
]
CHECK_VIEW = ("From the real camera", "camera", 1.0, 0.95, "Check: this must match the video in the corner")


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def smooth(a, n=5):
    k = np.ones(n) / n
    return np.stack([np.convolve(np.pad(a[:, c], n // 2, mode="edge"), k, mode="valid") for c in range(a.shape[1])], 1)


def ramp(x):
    """0..1 -> BGR, blue-green-yellow-red."""
    stops = np.array([[235, 200, 60], [150, 225, 90], [70, 225, 240], [60, 150, 250], [50, 60, 235]], float)
    x = np.clip(x, 0, 1) * (len(stops) - 1); i = np.minimum(x.astype(int), len(stops) - 2); t = (x - i)[..., None]
    return stops[i] * (1 - t) + stops[i + 1] * t


class Scene:
    def __init__(self, d, name=""):
        z = np.load(f"{d}/game_scene.npz", allow_pickle=True)
        self.d, self.name = d, name
        hits = z["hits"]
        if not len(hits):
            raise SystemExit(f"{d}: no hit in this clip")
        self.fh, self.p = int(hits[0][0]), int(hits[0][1])
        p = self.p
        self.V = np.load(f"{d}/gs_V.npy", mmap_mode="r")[p]            # camera space
        self.Vw = np.load(f"{d}/gs_Vw.npy", mmap_mode="r")[p]          # world: x right, y up, z away; floor is y = 0
        self.T = len(self.Vw); self.faces = z["faces"].astype(np.int64)
        self.W, self.H = [int(v) for v in z["WH"]]; self.f = float(z["focal"]); self.fps = float(z["fps"])
        self.G, self.A, self.N = z[f"Gw{p}"].astype(float), z[f"Aw{p}"].astype(float), z[f"Nw{p}"].astype(float)
        self.measured = z[f"measured{p}"].astype(bool)
        if f"fits{p}" in z.files:                              # stricter: the outline was seen AND the fitted paddle covers it
            self.measured = self.measured & z[f"fits{p}"].astype(bool)
        self.hand = z[f"hand{p}"].astype(float)        # paddle hand, world space
        fw = z[f"hfwd{p}"].astype(float); fw[1] = 0; self.fw = unit(fw); self.rt = np.cross([0, 1.0, 0], self.fw)          # the player's right when facing where the swing goes
        self.a0, self.a1 = max(0, self.fh - BEFORE), min(self.T - 1, self.fh + AFTER)
        sw = slice(self.a0, self.a1 + 1)
        self.tip_seen = float(self.measured[sw].mean()) >= SEEN_MIN
        path = self.G + self.A * LT if self.tip_seen else self.hand
        self.path = smooth(path, 5); self.kind = "paddle tip" if self.tip_seen else "hand"
        v = np.linalg.norm(np.gradient(self.path, axis=0), axis=1)                      # metres a frame
        self.speed = np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        self.centre = np.array(self.Vw[self.fh]).astype(float).mean(0); self.centre[1] = 0
        self.height = float(np.array(self.Vw[self.fh])[:, 1].max())
        v0 = np.array(self.V[self.fh]).astype(float); w0 = np.array(self.Vw[self.fh]).astype(float)       # camera position in the world, from the two copies of the body
        A_ = np.c_[v0[::50], np.ones(len(v0[::50]))]; M_ = np.linalg.lstsq(A_, w0[::50], rcond=None)[0]; self.cam_eye = M_[3]
        self.cols = skin(self)
        self.inset = self._inset()

    def frame(self, i):
        return cv2.imread(f"{self.d}/gfr/{i:04d}.png")

    def _inset(self):
        """The real player, cut from the video at each swing frame (same box throughout, so it does not jitter)."""
        uv = np.concatenate([project_cam(np.array(self.V[i]).astype(float), self.f, self.W, self.H)[0] for i in (self.a0, self.fh, self.a1)])
        x0, y0 = uv.min(0) - 0.12 * self.H * 0.2; x1, y1 = uv.max(0) + 0.12 * self.H * 0.2
        x0, y0, x1, y1 = [int(v) for v in (max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1))]
        return (x0, y0, x1, y1)


def project_cam(V, f, W, H):
    return np.stack([f * V[:, 0] / V[:, 2] + W / 2, f * V[:, 1] / V[:, 2] + H / 2], 1), V[:, 2]


def skin(S):
    """A colour for every point of the body, taken from the video. In each swing frame the body is laid over the
    picture; a point takes the pixel under it if it faces the camera and nothing nearer covers it. Points the camera
    never saw (the far side of the player) take the colour of the nearest seen surface, spread across the body."""
    nV = S.V.shape[1]; acc = np.zeros((nV, 3)); wgt = np.zeros(nV); F = S.faces
    for i in range(S.a0, S.a1 + 1, 2):
        V = np.array(S.V[i]).astype(float); img = S.frame(i)
        if img is None:
            continue
        uv, dep = project_cam(V, S.f, S.W, S.H)
        fn = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); vn = np.zeros((nV, 3))
        for c in range(3):
            np.add.at(vn, F[:, c], fn)
        vn = unit(vn); face = -(vn * unit(V)).sum(1)
        if np.median(face) < 0 and (face > 0).mean() < 0.3:
            face = -face
        # nothing nearer: a coarse depth picture of the body itself
        s = 4; gx = np.clip((uv[:, 0] / s).astype(int), 0, S.W // s); gy = np.clip((uv[:, 1] / s).astype(int), 0, S.H // s)
        zb = np.full((S.H // s + 1, S.W // s + 1), np.inf); np.minimum.at(zb, (gy, gx), dep)
        zb = cv2.erode(zb.astype(np.float32), np.ones((3, 3), np.uint8))
        ok = (face > 0.35) & (dep <= zb[gy, gx] + 0.06) & (uv[:, 0] >= 1) & (uv[:, 0] < S.W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < S.H - 1)
        px = cv2.GaussianBlur(img, (3, 3), 0)[np.clip(uv[:, 1].astype(int), 0, S.H - 1), np.clip(uv[:, 0].astype(int), 0, S.W - 1)].astype(float)
        w = np.where(ok, face ** 2, 0.0); acc += px * w[:, None]; wgt += w
    seen = wgt > 0.3; S.seen_share = float(seen.mean())
    cols = np.where(seen[:, None], acc / np.maximum(wgt, 1e-6)[:, None], 0.0)
    # spread to the unseen: repeated averaging over mesh neighbours, seen points held fixed
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    have = seen.copy()
    for _ in range(400):
        if have.all():
            break
        s_ = np.zeros((nV, 3)); n_ = np.zeros(nV); src = have[e[:, 0]]
        np.add.at(s_, e[src, 1], cols[e[src, 0]]); np.add.at(n_, e[src, 1], 1)
        new = (~have) & (n_ > 0); cols[new] = s_[new] / n_[new][:, None]; have |= new
    cols[~have] = (150, 150, 150)
    for _ in range(3):                                   # soften the guessed part only
        s_ = np.zeros((nV, 3)); n_ = np.zeros(nV); np.add.at(s_, e[:, 1], cols[e[:, 0]]); np.add.at(n_, e[:, 1], 1)
        cols[~seen] = (s_[~seen] / np.maximum(n_[~seen], 1)[:, None])
    S.seen = seen
    return cols


class Cam:
    def __init__(self, eye, at, fov=34.0, w=PW, h=PH):
        self.eye = np.asarray(eye, float); fw = unit(np.asarray(at, float) - self.eye)
        up = np.array([0, 1.0, 0]) if abs(fw[1]) < 0.97 else np.array([0, 0, 1.0])
        rt = unit(np.cross(up, fw)); self.R = np.stack([rt, -np.cross(fw, rt), fw])      # world is x right, y up, z away; picture y runs down
        self.f = h / 2 / np.tan(np.radians(fov) / 2); self.w, self.h = w, h

    def __call__(self, X):
        c = (np.asarray(X, float) - self.eye) @ self.R.T
        z = np.maximum(c[..., 2], 1e-3)
        return np.stack([self.f * c[..., 0] / z + self.w / 2, self.f * c[..., 1] / z + self.h / 2], -1), c[..., 2]


def backdrop(cam, centre):
    img = np.zeros((cam.h, cam.w, 3), np.uint8)
    g = np.linspace(0, 1, cam.h)[:, None, None]
    img[:] = (np.array(SKY_TOP) * (1 - g) + np.array(SKY_LOW) * g).astype(np.uint8)
    # floor: checker of 1 m squares out to 9 m, so the eye can read the ground and the turn of the camera
    n = 9; c = np.round(centre)
    for ix in range(-n, n):
        for iz in range(-n, n):
            q = np.array([[ix, 0, iz], [ix + 1, 0, iz], [ix + 1, 0, iz + 1], [ix, 0, iz + 1]], float) + [c[0], 0, c[2]]
            uv, d = cam(q)
            if d.min() < 0.2:
                continue
            fade = max(0.0, 1 - np.hypot(ix + 0.5, iz + 0.5) / n)
            col = np.array(FLOOR if (ix + iz) % 2 else FLOOR2) * (0.55 + 0.45 * fade) + np.array(SKY_LOW) * 0.0
            cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), [int(v) for v in col], lineType=cv2.LINE_AA, shift=4)
    return img


def draw_mesh(img, cam, V, F, cols, light, extra=None):
    """Flat-shaded triangles, far to near. extra: (triangles Nx3x3, colours) for the paddle, drawn two-sided."""
    uv, dep = cam(V); tri = uv[F]; a = tri[:, 1] - tri[:, 0]; b = tri[:, 2] - tri[:, 0]; area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    fn = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); mid = V[F].mean(1)
    out = (fn * (mid - V.mean(0))).sum(1); sign = 1.0 if np.median(out) > 0 else -1.0           # make normals point out of the body
    fn = fn * sign; toward = (fn * unit(cam.eye - mid)).sum(1)
    keep = (toward > 0) & (dep[F].min(1) > 0.1)
    shade = 0.5 + 0.5 * np.clip((fn * light).sum(1), -0.2, 1)
    fc = cols[F].mean(1) * shade[:, None]
    pts = [tri[keep]]; cc = [fc[keep]]; dd = [dep[F].mean(1)[keep]]
    if extra is not None:
        T3, C3 = extra; u3, d3 = cam(T3.reshape(-1, 3)); u3 = u3.reshape(-1, 3, 2); d3 = d3.reshape(-1, 3)
        ok = d3.min(1) > 0.1; pts.append(u3[ok]); cc.append(C3[ok]); dd.append(d3.mean(1)[ok] - 0.01)
    pts = np.concatenate(pts); cc = np.clip(np.concatenate(cc), 0, 255).astype(np.int32); dd = np.concatenate(dd)
    o = np.argsort(-dd); pi = np.round(pts[o] * 16).astype(np.int32); cc = cc[o]
    for q in range(len(o)):
        cv2.fillConvexPoly(img, pi[q], (int(cc[q, 0]), int(cc[q, 1]), int(cc[q, 2])), lineType=cv2.LINE_AA, shift=4)


def shadow(img, cam, V):
    """Soft blob on the floor under the body."""
    P = V[::12].copy(); P[:, 1] = 0; uv, d = cam(P); uv = uv[d > 0.2]
    if len(uv) < 8:
        return
    m = np.zeros(img.shape[:2], np.uint8); hull = cv2.convexHull(np.round(uv).astype(np.int32)); cv2.fillConvexPoly(m, hull, 255)
    m = cv2.GaussianBlur(m, (0, 0), 9).astype(np.float32) / 255 * 0.42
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


def ribbon(img, cam, S, upto, vmax):
    P = S.path[S.a0:upto + 1]
    if len(P) < 2:
        return
    # finer steps so the line bends smoothly
    t = np.linspace(0, len(P) - 1, (len(P) - 1) * 4 + 1); i = np.minimum(t.astype(int), len(P) - 2); w = (t - i)[:, None]
    Q = P[i] * (1 - w) + P[i + 1] * w; sp = np.interp(t, np.arange(len(P)), S.speed[S.a0:upto + 1])
    uv, d = cam(Q); col = ramp(sp / max(vmax, 1e-6))
    for th, dark in ((11, True), (6, False)):
        for k in range(len(uv) - 1):
            if d[k] < 0.2 or d[k + 1] < 0.2:
                continue
            c = (20, 20, 20) if dark else [int(v) for v in col[k]]
            cv2.line(img, tuple(np.round(uv[k] * 4).astype(int)), tuple(np.round(uv[k + 1] * 4).astype(int)), c, th, cv2.LINE_AA, 2)


def text(img, s, x, y, scale=0.6, col=(255, 255, 255), centre=False, bold=1):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, bold)
    if centre:
        x = int(x - w / 2)
    for dx, dy in ((1, 1), (2, 2), (-1, 1), (1, -1)):        # a dark edge from offset copies: a thicker stroke changes the letters' width
        cv2.putText(img, s, (int(x) + dx, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), bold, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)
    return w


def callout(img, cam, S):
    """Tip speed at contact: only with a real frame rate and a paddle that was seen."""
    if not (S.tip_seen and S.fps > 0):
        return
    uv, d = cam(S.path[S.fh][None]); u = uv[0]
    if d[0] < 0.2:
        return
    v = float(S.speed[S.fh]) * S.fps; lab = f"Tip ~ {v * MPH:.0f} mph"; sub = f"{v:.1f} m/s"
    bx = int(np.clip(u[0] - 150, 8, cam.w - 150)); by = int(np.clip(u[1] - 86, 70, cam.h - 60))
    cv2.line(img, (int(u[0]), int(u[1])), (bx + 70, by + 44), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (int(u[0]), int(u[1])), 7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(img, (bx, by), (bx + 142, by + 46), (24, 24, 28), -1); cv2.rectangle(img, (bx, by), (bx + 142, by + 46), (90, 90, 90), 1)
    text(img, lab, bx + 8, by + 19, 0.5, bold=1); text(img, sub, bx + 8, by + 38, 0.42, (120, 190, 235))


def camera_for(S, view, k, n):
    name, where, dist, look, _ = view
    if where == "camera":                                   # where the real camera stood: must look like the video
        return Cam(S.cam_eye, S.centre + [0, S.height / 2, 0], fov=14)
    D = max(2.6, S.height * 2.2) * dist * 1.55
    if where == "hand":
        at = S.hand[np.clip(k, 0, S.T - 1)]; eye = at + (S.fw * 0.75 + S.rt * 0.6 + np.array([0, 0.25, 0])) * D
        return Cam(eye, at, fov=24)
    at = S.centre + [0, look * S.height / 1.75, 0]
    if where == "orbit":
        th = 2 * np.pi * (k - S.a0) / max(1, n); dirn = S.fw * np.cos(th) + S.rt * np.sin(th) + np.array([0, 0.14, 0])
    else:
        dirn = S.fw * where[0] + S.rt * where[1] + np.array([0, where[2], 0])
    eye = at + unit(dirn) * D; eye[1] = max(eye[1], 0.12)
    return Cam(eye, at)


def panel(S, view, k, hold):
    cam = camera_for(S, view, k, S.a1 - S.a0); img = backdrop(cam, S.centre)
    V = np.array(S.Vw[k]).astype(float); shadow(img, cam, V)
    light = unit(np.array([0.3, 0.8, 0.0]) + unit(cam.eye - S.centre) * 0.6)
    draw_mesh(img, cam, V, S.faces, S.cols, light, paddle_tris(S.G[k], unit(S.A[k]), unit(S.N[k])) if S.measured[max(0, k - 1):k + 2].any() else None)
    vmax = float(np.percentile(S.speed[S.a0:S.a1 + 1], 98))
    ribbon(img, cam, S, k, vmax)
    if hold:
        callout(img, cam, S)
    # the real player, bottom left
    x0, y0, x1, y1 = S.inset; fr = S.frame(k)
    if fr is not None and x1 > x0 + 8 and y1 > y0 + 8:
        ih = 170; c = fr[y0:y1, x0:x1]; iw = min(int(ih * c.shape[1] / c.shape[0]), 190)
        c = cv2.resize(c, (iw, ih), interpolation=cv2.INTER_AREA); img[PH - ih - 14:PH - 14, 12:12 + iw] = c
        cv2.rectangle(img, (12, PH - ih - 14), (12 + iw, PH - 14), (235, 235, 235), 1, cv2.LINE_AA)
    if S.name:
        text(img, S.name, PW / 2, 34, 0.7, centre=True)
    note = S.kind + " path" + ("" if S.fps > 0 else ", slow motion") + ("" if S.measured[max(0, k - 1):k + 2].any() else " | paddle not clear here, not drawn")
    text(img, note, PW - 14 - cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0], PH - 16, 0.42, (200, 200, 200))
    return img


def main():
    out = sys.argv[1]; a = sys.argv[2:]; scenes = []
    while a:
        d = a.pop(0); name = a.pop(0) if a and not os.path.isdir(a[0]) else ""
        scenes.append(Scene(d, name))
    scenes = scenes[:2]; W = PW * len(scenes)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{PH}", "-r", "30", "-i", "-",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-g", "6", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    lo = min(S.fh - S.a0 for S in scenes); hi = min(S.a1 - S.fh for S in scenes); nfr = 0
    if os.environ.get("STUDY_VIEWS") == "check":
        os.environ["STUDY_VIEWS"] = CHECK_VIEW[0]; VIEWS.append(CHECK_VIEW)
    views = [v for v in VIEWS if os.environ.get("STUDY_VIEWS", "") in ("", "all") or v[0] in os.environ["STUDY_VIEWS"].split(",")]
    for vi, view in enumerate(views):
        steps = [(o, False) for o in range(-lo, hi + 1) for _ in range(2)]                  # each frame twice: half speed
        ci = steps.index((0, False)); steps[ci:ci] = [(0, True)] * 24                      # hold on contact
        made = {}
        for si, (o, hold) in enumerate(steps):
            if (o, hold) not in made:                         # each frame is shown twice and contact is held: draw it once
                made[(o, hold)] = np.concatenate([panel(S, view, S.fh + o, hold) for S in scenes], 1)
            row = made[(o, hold)].copy()
            if len(scenes) == 2:
                cv2.line(row, (PW, 0), (PW, PH), (20, 20, 20), 2)
            text(row, view[0], W / 2, 34 if len(scenes) == 1 and not scenes[0].name else 62, 0.62, (120, 205, 245), centre=True)
            text(row, view[4], W / 2, 92 if len(scenes) == 2 or scenes[0].name else 64, 0.55, centre=True)
            if hold:
                text(row, "CONTACT", W / 2, PH - 40, 0.6, (120, 205, 245), centre=True, bold=2)
            # timeline: whole study, with this view's share lit
            cv2.rectangle(row, (0, PH - 5), (W, PH), (40, 40, 40), -1)
            x = int(W * (vi + si / len(steps)) / len(views)); cv2.rectangle(row, (0, PH - 5), (x, PH), (70, 70, 235), -1)
            enc.stdin.write(row.tobytes()); nfr += 1
        print(f"view {vi + 1}/{len(views)} {view[0]}", flush=True)
    enc.stdin.close(); enc.wait()
    rep = dict(frames=nfr, seconds=round(nfr / 30, 1), views=[v[0] for v in views],
               swings=[dict(name=S.name, hit_frame=S.fh, ribbon=S.kind, paddle_seen_share=round(float(S.measured[S.a0:S.a1 + 1].mean()), 2),
                            body_seen_share=round(S.seen_share, 2), real_fps=S.fps or None,
                            tip_mph_at_contact=round(float(S.speed[S.fh]) * S.fps * MPH, 1) if S.tip_seen and S.fps > 0 else None) for S in scenes])
    json.dump(rep, open(os.path.splitext(out)[0] + ".json", "w"), indent=1); print(json.dumps(rep))


if __name__ == "__main__":
    main()
