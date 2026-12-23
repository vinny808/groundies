"""Teaching-look reel for one Modal hit clip.

Draws the SAM 3D Body mesh already stored in shot.npz as a dark charcoal mannequin
with a white wireframe grid, an orange paddle, a yellow ball, and a net, on a dark
navy background. The camera is a static low three-quarter view facing the hitter.

This file only draws. It does not find hits or refit the body. Paddle pose comes
from the existing shotlib fit when a paddle outline is present.

Usage:
  python pipeline/teach_render.py <clip folder> [clip.mp4] [teach.mp4]
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ball_track as BT
import shotlib as SL

W_OUT, H_OUT = 1080, 1920
NAVY_TOP = np.array([18, 11, 7], np.float32)       # BGR
NAVY_MID = np.array([48, 28, 14], np.float32)
COURT = np.array([120, 62, 28], np.float32)
CHARCOAL = np.array([52, 50, 48], np.float32)
GRID = (232, 234, 236)
ORANGE = (18, 106, 255)
ORANGE_EDGE = (90, 70, 255)
HANDLE = (28, 30, 34)
BALL = (40, 220, 255)
WHITE = (247, 248, 251)
YELLOW = (58, 210, 244)


def _font():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (
        os.path.join(here, "..", "fonts", "BarlowCondensed-SemiBold.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(p):
            return p
    return None


def load_clip(folder, clip=None):
    clip = clip or os.path.join(folder, "clip.mp4")
    npz = os.path.join(folder, "shot.npz")
    if not os.path.exists(npz):
        npz = os.path.join(folder, "out", "shot.npz")
    Z = np.load(npz)
    W, H = [int(v) for v in Z["WH"]]
    faces = Z["faces"].astype(np.int32)
    cam = Z["pred_cam_t"].astype(np.float32)
    V = Z["pred_vertices"].astype(np.float32) + cam[:, :, None, :]
    K = Z["pred_keypoints_3d"].astype(np.float32) + cam[:, :, None, :]
    P, T = V.shape[0], V.shape[1]
    f = float(np.median(Z["focal_length"]))
    boxes = Z["boxes"].astype(np.float32)
    masks = None
    if "masks" in Z.files:
        shp = tuple(int(v) for v in Z["mshape"])
        masks = np.ascontiguousarray(np.unpackbits(Z["masks"], axis=-1)[..., :shp[3]]).view(bool)
    ball = None
    try:
        _, ball, _, _, _ = BT.run(clip, npz)
    except Exception:
        ball = None
    # Floor from the lowest body points, same idea as the breakdown renderer.
    feet = np.concatenate([
        np.stack([v[np.argsort(-v[:, 1])[:40]].mean(0) for v in V[p]]) for p in range(P)
    ])
    best = None
    for th in np.radians(np.arange(-60, 60.5, 1.0)):
        d = feet[:, 1] * np.cos(th) + feet[:, 2] * np.sin(th)
        c = np.median(d)
        e = np.median(np.abs(d - c))
        # A flat set of foot points scores every tilt equally. Keep the smallest tilt then.
        if best is None or e < best[0] - 1e-5 or (abs(e - best[0]) <= 1e-5 and abs(th) < abs(best[1])):
            best = (e, th, c)
    _, th, c0 = best
    down = np.array([0, np.cos(th), np.sin(th)], np.float32)
    right = np.array([1, 0, 0], np.float32)
    fwd = np.cross(right, down)
    Mw = np.stack([right, -down, fwd])

    def to_world(X):
        return (X @ Mw.T) + np.array([0, c0, 0], np.float32)

    Vw = to_world(V)
    Kw = to_world(K)
    pads = []
    for p in range(P):
        R = None
        if masks is not None:
            try:
                R = SL.fit_paddle(K[p], masks[p], f, W, H)
            except Exception:
                R = None
        if R is None:
            pads.append(None)
            continue
        Gw = to_world(R["G"].astype(np.float32))
        Aw = R["A"].astype(np.float32) @ Mw.T
        Nw = R["N"].astype(np.float32) @ Mw.T
        pads.append(dict(Gw=Gw, Aw=Aw, Nw=Nw, measured=R["measured"]))
    shots = {}
    sj = os.path.join(folder, "shots.json")
    if os.path.exists(sj):
        try:
            for e in json.load(open(sj)).get("events", []):
                if e.get("event") == "hit":
                    shots[int(e["frame"])] = e
        except Exception:
            shots = {}
    hitter = 0
    if shots:
        # shots.json stores a colour name; the nearest player box to the ball is stabler here.
        hitter = 0
    if ball is not None:
        hits = [e for e in shots]
        if hits:
            fr = hits[0]
            if np.isfinite(ball[min(fr, len(ball) - 1), 0]):
                bx, by = ball[min(fr, len(ball) - 1)]
                dist = [np.hypot((boxes[p, min(fr, T - 1), 0] + boxes[p, min(fr, T - 1), 2]) / 2 - bx,
                                 (boxes[p, min(fr, T - 1), 1] + boxes[p, min(fr, T - 1), 3]) / 2 - by)
                        for p in range(P)]
                hitter = int(np.argmin(dist))
    return dict(folder=folder, clip=clip, W=W, H=H, f=f, faces=faces, Vw=Vw, Kw=Kw, pads=pads,
                ball=ball, boxes=boxes, T=T, P=P, shots=shots, hitter=hitter, to_world=to_world, Mw=Mw)


def _basis(scene, i):
    p = scene["hitter"]
    K = scene["Kw"][p, i]
    # SAM 3D Body keypoints: 5/6 shoulders, 9/10 hips in the pipeline's indexing used by render.py.
    sh = (K[5] + K[6]) / 2 if K.shape[0] > 10 else K[0]
    hip = (K[9] + K[10]) / 2 if K.shape[0] > 10 else sh + np.array([0, -0.4, 0], np.float32)
    up = sh - hip
    if np.linalg.norm(up) < 1e-4:
        up = np.array([0, 1, 0], np.float32)
    up = up / np.linalg.norm(up)
    across = K[6] - K[5] if K.shape[0] > 6 else np.array([1, 0, 0], np.float32)
    across = across - up * np.dot(across, up)
    if np.linalg.norm(across) < 1e-4:
        across = np.array([1, 0, 0], np.float32)
    across = across / np.linalg.norm(across)
    forward = np.cross(across, up)
    forward = forward / (np.linalg.norm(forward) + 1e-9)
    # Face the camera toward the chest. Nose is keypoint 0; flip if the chest points away.
    nose = K[0] - sh
    if np.dot(nose, forward) < 0:
        forward = -forward
    return sh, forward, across, up


def camera_for(scene):
    mid = scene["T"] // 2
    V = scene["Vw"][scene["hitter"]]
    lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
    centre = (lo + hi) / 2
    height = float(max(0.8, hi[1] - lo[1]))
    sh, forward, across, _ = _basis(scene, mid)
    # Keep the camera on the ground plane's up axis so a tilted floor fit cannot roll the reel.
    fwd = forward.copy(); fwd[1] = 0
    if np.linalg.norm(fwd) < 1e-4:
        fwd = np.array([0, 0, -1], np.float32)
    fwd = fwd / np.linalg.norm(fwd)
    side = np.cross(np.array([0, 1, 0], np.float32), fwd)
    side = side / (np.linalg.norm(side) + 1e-9)
    target = np.array([centre[0], lo[1] + height * 0.52, centre[2]], np.float32)
    dist = max(3.1, height * 2.45)
    eye = target + fwd * dist + side * dist * 0.52 + np.array([0, -0.22, 0], np.float32)
    eye[1] = max(float(eye[1]), float(lo[1] + 0.35))
    return eye.astype(np.float32), target.astype(np.float32)


def _project(pts, eye, target, W, H, fov=32.0):
    fw = target - eye
    fw = fw / np.linalg.norm(fw)
    rt = np.cross(np.array([0, 1, 0], np.float32), fw)
    if np.linalg.norm(rt) < 1e-5:
        rt = np.array([1, 0, 0], np.float32)
    rt = rt / np.linalg.norm(rt)
    up = np.cross(fw, rt)
    d = pts - eye
    z = d @ fw
    fl = (0.5 * H) / np.tan(np.radians(fov) / 2)
    uv = np.stack([W / 2 + fl * (d @ rt) / np.maximum(z, 1e-4),
                   H / 2 - fl * (d @ up) / np.maximum(z, 1e-4)], -1)
    return uv, z, fw


def _background():
    img = np.zeros((H_OUT, W_OUT, 3), np.uint8)
    for y in range(H_OUT):
        t = y / (H_OUT - 1)
        if t < 0.52:
            c = NAVY_TOP * (1 - t / 0.52) + NAVY_MID * (t / 0.52)
        else:
            u = (t - 0.52) / 0.48
            c = NAVY_MID * (1 - u) + COURT * u
        img[y] = c
    return img


def _draw_net(img, eye, target):
    # Net sits in front of the hitter, across the lower half of the teaching frame.
    xs = np.linspace(-1.7, 1.7, 18)
    zs = 0.95
    # Build net in world space in front of the look target, toward the camera.
    fw = target - eye
    fw = fw / np.linalg.norm(fw)
    rt = np.cross(np.array([0, 1, 0], np.float32), fw)
    rt = rt / (np.linalg.norm(rt) + 1e-9)
    origin = target.copy()
    origin[1] = 0.0
    to_cam = eye - target
    to_cam[1] = 0
    to_cam = to_cam / (np.linalg.norm(to_cam) + 1e-9)
    def P(x, y):
        return origin + rt * x + np.array([0, y, 0], np.float32) + to_cam * 0.95
    cols = []
    for x in xs:
        a, za, _ = _project(P(x, 0.02)[None], eye, target, W_OUT, H_OUT)
        b, zb, _ = _project(P(x, 0.86)[None], eye, target, W_OUT, H_OUT)
        if za[0] > 0.1 and zb[0] > 0.1:
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(b[0]).astype(int)), (70, 48, 28), 2, cv2.LINE_AA)
    for y in np.linspace(0.04, 0.84, 10):
        a, za, _ = _project(P(-1.7, y)[None], eye, target, W_OUT, H_OUT)
        b, zb, _ = _project(P(1.7, y)[None], eye, target, W_OUT, H_OUT)
        if za[0] > 0.1 and zb[0] > 0.1:
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(b[0]).astype(int)), (70, 48, 28), 2, cv2.LINE_AA)
    tape_a, _, _ = _project(P(-1.75, 0.88)[None], eye, target, W_OUT, H_OUT)
    tape_b, _, _ = _project(P(1.75, 0.88)[None], eye, target, W_OUT, H_OUT)
    cv2.line(img, tuple(np.round(tape_a[0]).astype(int)), tuple(np.round(tape_b[0]).astype(int)), (245, 246, 248), 8, cv2.LINE_AA)
    return img


def _paint_body(img, V, faces, eye, target):
    uv, z, fw = _project(V, eye, target, W_OUT, H_OUT)
    tri = V[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    facing = -(n @ fw)
    light = np.array([0.25, 0.75, -0.45], np.float32)
    light /= np.linalg.norm(light)
    shade = np.clip(np.abs(n @ light) * 0.45 + np.clip(facing, 0, 1) * 0.30 + 0.38, 0.35, 1.0)
    cols = np.tile(CHARCOAL, (len(faces), 1))
    SL.paint(img, uv, z, faces, cols, shade, facing, np.zeros(len(faces), bool))
    # Fine white grid: front-facing triangle edges.
    keep = (facing > 0.02) & (z[faces].min(1) > 0.08)
    edges = set()
    for a, b, c in faces[keep]:
        edges.add((min(a, b), max(a, b)))
        edges.add((min(b, c), max(b, c)))
        edges.add((min(c, a), max(c, a)))
    for a, b in edges:
        if z[a] < 0.08 or z[b] < 0.08:
            continue
        if np.linalg.norm(uv[a] - uv[b]) < 3.0:
            continue
        pa = tuple(np.round(uv[a]).astype(int))
        pb = tuple(np.round(uv[b]).astype(int))
        cv2.line(img, pa, pb, GRID, 1, cv2.LINE_AA)
    return img


def _paint_paddle(img, pad, i, eye, target):
    if pad is None:
        return None
    G, A, N = pad["Gw"][i], pad["Aw"][i], pad["Nw"][i]
    verts, tris, cols, face = SL.paddle_tris(G, A, N, color=(18, 106, 255))
    cols = cols.copy()
    # Recolour the face orange and leave the handle dark.
    cols[: max(0, len(cols) - 2)] = ORANGE
    uv, z, fw = _project(verts, eye, target, W_OUT, H_OUT)
    tri = verts[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    facing = -(n @ fw)
    SL.paint(img, uv, z, tris, cols, np.ones(len(tris), np.float32), facing, np.ones(len(tris), bool))
    fuv, fz, _ = _project(face, eye, target, W_OUT, H_OUT)
    if np.all(fz > 0.08):
        cv2.polylines(img, [np.round(fuv).astype(np.int32)], True, ORANGE_EDGE, 2, cv2.LINE_AA)
    centre = face.mean(0)
    return centre


def _paint_ball(img, scene, i, eye, target, paddle_centre):
    ball = scene["ball"]
    if ball is None or i >= len(ball) or not np.isfinite(ball[i, 0]):
        if paddle_centre is None:
            return
        # No tracked ball: keep a yellow ball just off the paddle face so the teaching reel still reads.
        pos = paddle_centre + np.array([0.02, 0.04, 0.06], np.float32)
    else:
        # Lift the picture ball onto the paddle depth when the paddle is known.
        if paddle_centre is not None:
            pos = paddle_centre + np.array([0.0, 0.05, 0.0], np.float32)
        else:
            return
    uv, z, _ = _project(pos[None], eye, target, W_OUT, H_OUT)
    if z[0] < 0.08:
        return
    r = max(14, int(0.055 * H_OUT / max(z[0], 0.4) * 0.7))
    c = tuple(np.round(uv[0]).astype(int))
    cv2.circle(img, c, r, BALL, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, (20, 160, 210), 1, cv2.LINE_AA)
    for k in range(6):
        ang = k * 1.1
        cv2.circle(img, (int(c[0] + np.cos(ang) * r * 0.45), int(c[1] + np.sin(ang) * r * 0.45)), max(1, r // 7), (20, 150, 190), -1, cv2.LINE_AA)


def _caption_lines(scene, i):
    shots = scene["shots"]
    hit = None
    if shots:
        hit = shots[min(shots, key=lambda q: abs(q - i))]
        if abs(min(shots, key=lambda q: abs(q - i)) - i) > 18:
            hit = None
    lines = []
    if hit:
        wing = hit.get("wing") or ""
        shot = hit.get("shot") or "hit"
        title = " ".join(x for x in (wing if "unclear" not in wing else "", shot) if x).strip() or "Hit"
        lines.append(("head", title[:42]))
        bits = []
        if hit.get("speed_mph") is not None:
            bits.append(f"{int(hit['speed_mph'])} mph")
        if hit.get("contact_height"):
            bits.append(hit["contact_height"])
        if bits:
            lines.append(("sub", " · ".join(bits)))
    else:
        lines.append(("head", "Hit breakdown"))
    return lines


def _draw_text(img, lines):
    font = _font()
    y = 56
    if font:
        from PIL import Image, ImageDraw, ImageFont
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for kind, text in lines:
            size = 64 if kind == "head" else 40
            face = ImageFont.truetype(font, size)
            fill = (247, 248, 251) if kind == "head" else (244, 210, 58)
            draw.text((48, y), text, font=face, fill=fill)
            y += size + 10
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    else:
        for kind, text in lines:
            cv2.putText(img, text, (48, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if kind == "head" else 1.0,
                        WHITE if kind == "head" else YELLOW, 2, cv2.LINE_AA)
            y += 56
    return img


def render_frame(scene, i, eye=None, target=None):
    if eye is None or target is None:
        eye, target = camera_for(scene)
    img = _background()
    p = scene["hitter"]
    _paint_body(img, scene["Vw"][p, i], scene["faces"], eye, target)
    centre = _paint_paddle(img, scene["pads"][p], i, eye, target)
    if centre is None:
        centre = _fallback_paddle(img, scene, i, eye, target)
    _paint_ball(img, scene, i, eye, target, centre)
    _draw_net(img, eye, target)
    _draw_text(img, _caption_lines(scene, i))
    return img


def _fallback_paddle(img, scene, i, eye, target):
    """When no paddle outline was fitted, hang an orange paddle from the hitter's right wrist."""
    K = scene["Kw"][scene["hitter"], i]
    if K.shape[0] < 42:
        return None
    wrist = K[41]
    G = wrist
    A = np.array([0.15, -0.85, 0.25], np.float32); A /= np.linalg.norm(A)
    N = np.array([0.2, 0.1, 1.0], np.float32); N = N - A * np.dot(N, A); N /= np.linalg.norm(N) + 1e-9
    return _paint_paddle(img, dict(Gw=np.repeat(G[None], scene["T"], 0),
                                  Aw=np.repeat(A[None], scene["T"], 0),
                                  Nw=np.repeat(N[None], scene["T"], 0)), i, eye, target)


def render_video(folder, clip=None, out=None):
    scene = load_clip(folder, clip)
    out = out or os.path.join(folder, "teach.mp4")
    eye, target = camera_for(scene)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W_OUT}x{H_OUT}", "-framerate", "30", "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    stills = {}
    pick = {0, scene["T"] // 2, scene["T"] - 1}
    if scene["shots"]:
        pick.add(min(scene["shots"]))
    for i in range(scene["T"]):
        frame = render_frame(scene, i, eye, target)
        proc.stdin.write(frame.tobytes())
        if i in pick:
            stills[i] = frame
    proc.stdin.close()
    proc.wait()
    if stills:
        keys = sorted(stills)
        sheet = np.hstack([cv2.resize(stills[k], (270, 480)) for k in keys])
        cv2.imwrite(os.path.join(folder, "teach_still.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    clip = sys.argv[2] if len(sys.argv) > 2 else None
    out = sys.argv[3] if len(sys.argv) > 3 else None
    print(render_video(folder, clip, out))
