"""The phase breakdown video: the player's own footage at half speed, pausing at five checkpoints (ready, preparation,
forward swing, contact, finish) with a skeleton drawn over them, the phase's score and one cue. CPU only.

    make(clip_dir, k, report, out)   # k: which hit of that clip's shots.json; report: coach.report() for it
"""
import json, os, subprocess
import numpy as np, cv2

W, H = 720, 1280                 # the video: a phone screen
VW, VH = 720, 800                # the footage inside it
TOP = 236                        # where the footage starts
HOLD = 40                        # frames each checkpoint is held for (at 30 a second)
LEAD, TAIL = 8, 10               # frames of footage before the first checkpoint and after the last
BONES = [(5, 6), (5, 7), (7, 62), (6, 8), (8, 41), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13), (10, 12), (12, 14)]
INK = (250, 246, 244); DIM = (176, 160, 150); BG = (26, 16, 12)      # BGR: off-white, grey-blue, Groundies' navy
STATUS = {"good": (120, 214, 110), "work": (60, 190, 245), "fix": (80, 110, 245), "unjudged": (120, 128, 140)}
NAMES = ["Blue", "Orange", "Green", "Pink"]


def checkpoints(angles, T):
    """The five frames to stop at, in order and never the same twice: ready, preparation, forward swing, contact,
    finish. From the swing's own moments; where two fall on one frame they are spread between their neighbours."""
    c = int(angles["contact"]); s = int(min(angles.get("setup", c - 12), c - 4)); b = int(angles.get("backswing_top", s)); f = int(max(angles.get("finish", c + 8), c + 3))
    b = min(max(b, s + 1), c - 2) if c - s >= 3 else s + 1
    if b <= s or b >= c:
        b = s + max(1, (c - s) // 3)
    sw = b + max(1, (c - b) // 2)
    out = [max(0, int(x)) for x in (s, b, sw, c, f)]
    for i in range(1, 5):                                   # strictly rising
        out[i] = max(out[i], out[i - 1] + 1)
    return [int(min(x, T - 1 - (4 - i))) for i, x in enumerate(out)]      # and inside the clip, still rising


def crop_boxes(boxes, f0, f1, Wv, Hv):
    """A window on the footage for every frame f0..f1, VW:VH in shape and one size throughout, that follows the player
    smoothly (a running player leaves a fixed window). Returns {frame: (x, y, w, h)}."""
    b = boxes[f0:f1 + 1]; hs = b[:, 3] - b[:, 1]; ws = b[:, 2] - b[:, 0]
    h = max(float(np.percentile(hs, 90)) * 1.5, float(np.percentile(ws, 90)) * 1.6 * VH / VW, 0.25 * Hv); w = h * VW / VH
    if w > Wv:
        w = Wv; h = w * VH / VW
    if h > Hv:
        h = Hv; w = h * VW / VH
    cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2; k = min(15, len(cx)); ker = np.ones(k) / k
    sm = lambda v: np.convolve(np.pad(v, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")
    cx, cy = sm(cx), sm(cy)
    return {f0 + i: (float(min(max(cx[i] - w / 2, 0), Wv - w)), float(min(max(cy[i] - h / 2, 0), Hv - h)), float(w), float(h)) for i in range(len(cx))}


def _font(size, bold=False):
    from PIL import ImageFont
    for p in (["/usr/share/fonts/opentype/inter/Inter-Bold.otf", "/usr/share/fonts/truetype/inter/Inter-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
              ["/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/truetype/inter/Inter-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def wrap(draw, text, font, width):
    lines = []; cur = ""
    for word in str(text).split():
        t = (cur + " " + word).strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = word
    return lines + ([cur] if cur else [])


def panel(report, i, label):
    """The still parts of the screen for checkpoint i (None: between checkpoints): header, cue and the five chips."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), BG[::-1]); d = ImageDraw.Draw(im); rgb = lambda c: tuple(c[::-1])
    d.text((36, 40), "groundies", font=_font(26, True), fill=rgb(INK)); d.text((W - 36, 44), (label or "Swing").upper() + " BREAKDOWN", font=_font(18), fill=rgb(DIM), anchor="ra")
    ph = report["phases"]
    if i is None:
        d.text((36, 104), "Your " + (label or "swing").lower(), font=_font(50, True), fill=rgb(INK))
        sub = (f"{report['score']} / 10   {report['level']}" if report.get("score") is not None else "Not scored: too little measured"); d.text((36, 172), sub, font=_font(24), fill=rgb(DIM))
        cue = "Five checkpoints from your video, each with one thing to keep or change."
    else:
        p = ph[i]; col = STATUS[p["status"]]
        d.ellipse((36, 108, 88, 160), fill=rgb(col)); d.text((62, 134), str(i + 1), font=_font(28, True), fill=rgb(BG), anchor="mm")
        d.text((104, 104), p["name"], font=_font(46, True), fill=rgb(INK))
        sub = (f"{p['score']} / 10   " + {"good": "Keep this", "work": "Work on this", "fix": "Fix first"}[p["status"]]) if p["score"] is not None else "Not judged on this swing"
        d.text((104, 168), sub, font=_font(24), fill=rgb(col)); cue = p["cue"]
    f = _font(30); y = TOP + VH + 34
    for ln in wrap(d, cue, f, W - 72)[:3]:
        d.text((W // 2, y), ln, font=f, fill=rgb(INK), anchor="ma"); y += 40
    n = len(ph); gap = 10; cw = (W - 72 - gap * (n - 1)) / n; y0 = H - 92
    for k, p in enumerate(ph):
        x = 36 + k * (cw + gap); on = i is not None and k <= i; col = STATUS[p["status"]] if on else (44, 50, 64)
        d.rounded_rectangle((x, y0, x + cw, y0 + 44), 22, fill=rgb(col) if on else None, outline=rgb(INK) if k == i else rgb(col), width=3 if k == i else 2)
        d.text((x + cw / 2, y0 + 22), ["READY", "PREP", "SWING", "CONTACT", "FINISH"][k], font=_font(15, True), fill=rgb(BG) if on else rgb(DIM), anchor="mm")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def skeleton(img, k2, to, colour):
    """The player's limbs drawn over the footage. to: picture point -> screen point."""
    pts = {j: to(k2[j]) for j in {a for b in BONES for a in b}}
    for a, b in BONES:
        cv2.line(img, pts[a], pts[b], (20, 24, 34), 9, cv2.LINE_AA)
    for a, b in BONES:
        cv2.line(img, pts[a], pts[b], colour, 4, cv2.LINE_AA)
    for j, p in pts.items():
        cv2.circle(img, p, 6, INK, -1, cv2.LINE_AA)


def make(clip_dir, k, report, out, fps=30):
    """Write the phase breakdown video for hit k of clip_dir to `out`. Returns dict(frames, checkpoints)."""
    sj = json.load(open(f"{clip_dir}/shots.json")); hits = [e for e in sj.get("events", []) if e.get("event") == "hit"]; e = hits[k]
    with np.load(f"{clip_dir}/shot.npz", allow_pickle=True) as Z:      # closed at once: a file left open stops the Volume from reloading
        p = NAMES.index(e["player"]) if e.get("player") in NAMES else 0; p = min(p, Z["boxes"].shape[0] - 1)
        K2 = Z["pred_keypoints_2d"][p].astype(float); B = Z["boxes"][p].astype(float); Wv, Hv = [int(v) for v in Z["WH"]]
    T = len(K2)
    ang = e.get("angles") or {}
    if "contact" not in ang:
        ang = dict(contact=int(e["frame"]))
    cps = checkpoints(ang, T); f0 = max(0, cps[0] - LEAD); f1 = min(T - 1, cps[-1] + TAIL)
    win = crop_boxes(B, f0, f1, Wv, Hv)
    cap = cv2.VideoCapture(f"{clip_dir}/clip.mp4"); cap.set(cv2.CAP_PROP_POS_FRAMES, f0); frames = {}
    for f in range(f0, f1 + 1):
        ok, im = cap.read()
        if not ok:
            break
        x, y, w, h = win[f]
        frames[f] = cv2.resize(im[int(y):int(y + h), int(x):int(x + w)], (VW, VH), interpolation=cv2.INTER_AREA)
    cap.release()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    label = report.get("label"); base = panel(report, None, label); n = 0

    def put(screen, f, i=None):
        nonlocal n
        s = screen.copy(); v = frames[f].copy()
        if i is not None:
            x, y, w, h = win[f]; sc = VW / w
            skeleton(v, K2[f], lambda q: (int(round((q[0] - x) * sc)), int(round((q[1] - y) * sc))), STATUS[report["phases"][i]["status"]])
        s[TOP:TOP + VH] = v; ff.stdin.write(s.tobytes()); n += 1
    for _ in range(24):                                     # title card on the first frame
        put(base, min(frames))
    done = -1
    for f in sorted(frames):
        i = cps.index(f) if f in cps else None
        if i is not None:
            scr = panel(report, i, label); done = i
            for _ in range(HOLD):
                put(scr, f, i)
        else:
            scr = panel(report, done, label) if done >= 0 else base
            put(scr, f); put(scr, f)                        # half speed between checkpoints
    ff.stdin.close()
    if ff.wait() != 0 or not os.path.exists(out):
        raise RuntimeError("the video could not be written")
    return dict(frames=n, checkpoints=cps, seconds=round(n / fps, 1))


if __name__ == "__main__":
    import sys, coach
    d, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ev = [e for e in json.load(open(f"{d}/shots.json"))["events"] if e.get("event") == "hit"]
    print(make(d, k, coach.report(ev[k], sys.argv[4] if len(sys.argv) > 4 else None), out))
