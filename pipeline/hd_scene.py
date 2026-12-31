"""Load a Modal hit (shot.npz) into the arrays the HD reel draws.

Reads the SAM 3D Body mesh already saved for the hit. Does not refit the body
and does not change the measured pose except for the drawing smooth in hd_smooth.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ball_track as BT
import shotlib as SL
from hd_smooth import lift_ball, prepare_motion


def _npz_path(folder):
    for p in (os.path.join(folder, "shot.npz"), os.path.join(folder, "out", "shot.npz")):
        if os.path.exists(p):
            return p
    return None


def world_from_feet(V, K=None):
    """Floor from foot contacts, y up. A lunge puts a hand near the floor, so
    the lowest mesh points alone can tilt the plane and make the player lean.

    Foot contacts are the ankle keypoints, plus the lowest vertices near those
    ankles. If that up disagrees with the body's own up (head over ankles) by
    more than 25 degrees, the body up is used and the player is stood upright.
    """
    P, T = V.shape[0], V.shape[1]
    feet = []
    if K is not None:
        for p in range(P):
            for i in range(T):
                for ank in (13, 14):
                    a = K[p, i, ank]
                    d = np.linalg.norm(V[p, i] - a, axis=1)
                    near = V[p, i][d < 0.12]
                    if len(near):
                        feet.append(near[np.argmax(near[:, 1])])  # camera y down: larger y is lower
                    else:
                        feet.append(a)
        feet = np.asarray(feet, np.float32)
    else:
        feet = np.concatenate([
            np.stack([v[np.argsort(-v[:, 1])[:40]].mean(0) for v in V[p]]) for p in range(P)
        ])
    best = None
    for th in np.radians(np.arange(-60, 60.5, 1.0)):
        d = feet[:, 1] * np.cos(th) + feet[:, 2] * np.sin(th)
        c = np.median(d)
        e = np.median(np.abs(d - c))
        if best is None or e < best[0] - 1e-5 or (abs(e - best[0]) <= 1e-5 and abs(th) < abs(best[1])):
            best = (e, th, c)
    _, th, c0 = best
    down = np.array([0, np.cos(th), np.sin(th)], np.float32)
    if K is not None:
        up_body = K[:, :, 0] - 0.5 * (K[:, :, 13] + K[:, :, 14])
        up_body = up_body / np.maximum(np.linalg.norm(up_body, axis=-1, keepdims=True), 1e-9)
        ub = np.median(up_body.reshape(-1, 3), axis=0)
        ub = ub / (np.linalg.norm(ub) + 1e-9)
        # Court was not found on this clip. Stand the player on the body's own
        # up and put the foot contacts on the floor. A lunge that reaches a
        # hand toward the floor otherwise tilts the plane and the figure leans.
        down = (-ub).astype(np.float32)
        c0 = float(np.median(feet @ down))
    right = np.array([1, 0, 0], np.float32)
    fwd = np.cross(right, down)
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.array([0, 0, 1], np.float32)
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(down, fwd)
    right = right / (np.linalg.norm(right) + 1e-9)
    Mw = np.stack([right, -down, fwd])

    def to_world(X):
        Y = (X @ Mw.T) + np.array([0, c0, 0], np.float32)
        return Y

    return to_world, Mw, float(c0)


def _hit_row(folder):
    path = os.path.join(folder, "shots.json")
    if not os.path.exists(path):
        return None
    try:
        events = json.load(open(path)).get("events", [])
    except Exception:
        return None
    hits = [e for e in events if e.get("event") == "hit"]
    return hits[0] if hits else None


def _hand_from_keys(K, p_unused=None):
    """Paddle hand: prefer the right wrist unless the left wrist travels farther."""
    rw = K[:, 41]
    lw = K[:, 62]
    if np.linalg.norm(np.diff(lw, axis=0), axis=1).sum() > np.linalg.norm(np.diff(rw, axis=0), axis=1).sum() * 1.15:
        return lw, "left"
    return rw, "right"


def _scene_ready(path):
    return bool(path) and os.path.exists(os.path.join(path, "game_scene.npz")) and os.path.exists(os.path.join(path, "gs_Vw.npy"))


def find_study_scene(folder):
    """The scene render.py already wrote for the study and the own-angle viewer."""
    for cand in (
        os.path.join(folder, "study_scene"),
        os.path.join(folder, "hd_scene"),
        folder,
        os.environ.get("GROUNDIES_TMP", ""),
    ):
        if _scene_ready(cand):
            return cand
    return None


def save_study_scene(scratch, dest):
    """Keep the renderer's scene beside the hit so the HD reel can read the same one later."""
    import shutil
    if not _scene_ready(scratch):
        return None
    os.makedirs(dest, exist_ok=True)
    for name in ("game_scene.npz", "gs_V.npy", "gs_Vw.npy", "gs_masks.npy"):
        src = os.path.join(scratch, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, name))
    src_gfr = os.path.join(scratch, "gfr")
    dst_gfr = os.path.join(dest, "gfr")
    if os.path.isdir(src_gfr):
        if os.path.isdir(dst_gfr):
            shutil.rmtree(dst_gfr)
        shutil.copytree(src_gfr, dst_gfr)
    return dest


def ensure_study_scene(folder, clip=None):
    """Build the same scratch scene render.py leaves for the 3D study and own-angle viewer."""
    import subprocess
    found = find_study_scene(folder)
    if found:
        return found
    clip = clip or os.path.join(folder, "clip.mp4")
    scratch = os.path.join(folder, "study_scene")
    if not os.path.exists(clip):
        raise FileNotFoundError(f"{folder}: HD reel needs clip.mp4 to build the study scene")
    os.makedirs(scratch, exist_ok=True)
    env = os.environ.copy()
    env["GROUNDIES_TMP"] = scratch
    r = subprocess.run(
        [os.environ.get("GROUNDIES_PYTHON", "python3"), os.path.join(HERE, "render.py"),
         folder, clip, os.path.join(scratch, "breakdown_hd.mp4"), "30"],
        capture_output=True, text=True, env=env, cwd=folder)
    if not _scene_ready(scratch):
        raise RuntimeError((r.stderr or r.stdout or "study scene was not written")[-2000:])
    return scratch


def _cam_point(S, uv, z):
    x = (float(uv[0]) - S.W / 2.0) * z / S.f
    y = (float(uv[1]) - S.H / 2.0) * z / S.f
    cam_pt = np.array([x, y, z], float)
    return (cam_pt @ S.M + S.cam_eye).astype(np.float32)


def _depth_for_height(S, uv, height, z_hint):
    """Camera depth that puts this picture point at world height `height`."""
    best = None
    for z in np.linspace(max(0.6, z_hint - 3.0), z_hint + 4.0, 80):
        w = _cam_point(S, uv, float(z))
        err = abs(float(w[1]) - height)
        if best is None or err < best[0]:
            best = (err, float(z), w)
    return best[1]


def _ball_from_scene(S):
    """The study scene's picture ball, placed in the scene world with the scene camera.

    The scene stores the ball in the picture (`ballS`), not as a second 3D fit.
    Depth comes from the same scene: the paddle's camera depth while the ball is
    at the paddle, and the floor on the scene's bounce frames. The ball is not
    moved off that picture path.
    """
    T = S.T
    out = np.full((T, 3), np.nan, np.float32)
    if S.ball is None:
        return out
    depth = np.full(T, np.nan, np.float32)
    bounce = set(int(v) for v in (S.bounces or []))
    reach = 140.0 * (S.W / 1280.0)
    for i in range(min(T, len(S.ball))):
        if not np.isfinite(S.ball[i, 0]):
            continue
        paddle_c = S.to_cam(S.G[i])
        z_pad = float(paddle_c[2]) if np.isfinite(paddle_c[2]) and paddle_c[2] > 0.2 else 4.0
        puv, _ = study_project(S, S.G[i])
        near = np.isfinite(puv[0]) and np.hypot(puv[0] - S.ball[i, 0], puv[1] - S.ball[i, 1]) < reach
        on_floor = False
        if S.Kw is not None:
            feet = S.Kw[i, [13, 14]]
            fuv = [study_project(S, feet[k])[0] for k in (0, 1)]
            fy = [uv[1] for uv in fuv if np.isfinite(uv[1])]
            if fy and S.ball[i, 1] > min(fy) - 18.0 * (S.H / 720.0):
                on_floor = True
        if near and not on_floor:
            depth[i] = z_pad
        elif on_floor or i in bounce:
            depth[i] = _depth_for_height(S, S.ball[i], 0.037, z_pad)
        elif near:
            depth[i] = z_pad
    known = np.where(np.isfinite(depth))[0]
    if len(known) == 0:
        for i in range(min(T, len(S.ball))):
            if np.isfinite(S.ball[i, 0]):
                z = float(S.to_cam(S.G[i])[2])
                depth[i] = z if np.isfinite(z) and z > 0.2 else 4.0
        known = np.where(np.isfinite(depth))[0]
    if len(known) >= 1:
        idx = np.arange(T)
        filled = np.interp(idx, known, depth[known])
        for i in range(min(T, len(S.ball))):
            if np.isfinite(S.ball[i, 0]):
                out[i] = _cam_point(S, S.ball[i], float(filled[i]))
    return out


def study_project(S, X):
    cam = S.to_cam(np.asarray(X, float).reshape(1, 3))[0]
    if not np.isfinite(cam[2]) or cam[2] <= 0.05:
        return np.array([np.nan, np.nan]), cam[2]
    uv = np.array([S.f * cam[0] / cam[2] + S.W / 2.0, S.f * cam[1] / cam[2] + S.H / 2.0])
    return uv, float(cam[2])


def _sole_y(V, K):
    ys = []
    for ank in (13, 14):
        d = np.linalg.norm(V - K[ank], axis=1)
        near = V[d < 0.16]
        if len(near):
            ys.append(float(near[:, 1].min()))
    return min(ys) if ys else float(V[:, 1].min())


def _plant_on_floor(verts, keys, Gw, ball):
    """Put the lower shoe on the scene floor without changing the pose."""
    verts = np.asarray(verts, np.float32).copy()
    keys = np.asarray(keys, np.float32).copy()
    Gw = np.asarray(Gw, np.float32).copy()
    ball = np.asarray(ball, np.float32).copy()
    for i in range(len(verts)):
        dy = -_sole_y(verts[i], keys[i])
        if abs(dy) < 0.004:
            continue
        verts[i, :, 1] += dy
        keys[i, :, 1] += dy
        Gw[i, 1] += dy
        if np.isfinite(ball[i, 1]):
            # A ball already on the floor stays on the floor. An airborne ball
            # stays with the paddle.
            if ball[i, 1] <= 0.06:
                ball[i, 1] = 0.037
            else:
                ball[i, 1] += dy
    return verts, keys, Gw, ball


def load_hit(folder, clip=None, src_fps=30.0, slow=2.0):
    """HD motion comes from the study / own-angle scene, not a second body fit."""
    import study
    clip = clip or os.path.join(folder, "clip.mp4")
    scratch = find_study_scene(folder)
    if scratch is None:
        scratch = ensure_study_scene(folder, clip)
    try:
        S = study.Scene(scratch)
    except SystemExit as e:
        raise RuntimeError(str(e)) from e
    T = S.T
    verts = np.stack([np.asarray(S.body(i), np.float32) for i in range(T)])
    if S.Kw is not None:
        keys = np.asarray(S.Kw, np.float32)
    else:
        keys = np.zeros((T, 70, 3), np.float32)
    Gw = np.asarray(S.G, np.float32)
    Aw = np.asarray(S.A, np.float32)
    Nw = np.asarray(S.N, np.float32)
    ball_w = _ball_from_scene(S)
    contact = int(S.fh)
    # The scene floor is y = 0, but this clip's mesh can sit through it, and the
    # studio court then hides the shoes. Shift each frame so the lower sole rests
    # on that floor. The pose, the paddle and the ball move together.
    verts, keys, Gw, ball_w = _plant_on_floor(verts, keys, Gw, ball_w)
    cols = np.asarray(S.cols, np.float32)
    if cols.max() > 1.5:
        cols = cols / 255.0
    # skin() stores BGR from OpenCV frames.
    cols = cols[:, ::-1].copy()
    hit = _hit_row(folder)
    # Contact is the study scene's hit. The paddle stays the scene paddle, including
    # frames the outline fit did not confirm: those poses are already the hand.
    motion = prepare_motion(
        verts, keys,
        dict(Gw=Gw, Aw=Aw, Nw=Nw, measured=np.asarray(S.measured, bool), hand=np.asarray(S.hand, np.float32)),
        ball_w, contact, src_fps, slow=slow, scene_paddle=True,
    )
    return dict(
        folder=folder, faces=np.asarray(S.faces, np.int32), T=T, src_fps=src_fps, contact=contact,
        hitter=int(S.p), hand="right" if S.hand_side > 0 else "left", hit=hit,
        two_handed=bool(S.two_handed), W=S.W, H=S.H, f=S.f, motion=motion,
        Mw=np.eye(3, dtype=np.float32), verts_src=verts, keypoints_src=keys,
        cols=cols.astype(np.float32), cam_eye=np.asarray(S.cam_eye, np.float32),
        centre=np.asarray(S.centre, np.float32), scene_dir=scratch,
    )


def load_hit_legacy(folder, clip=None, src_fps=30.0, slow=2.0):
    npz = _npz_path(folder)
    if not npz:
        raise FileNotFoundError(f"{folder}: no shot.npz")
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

    to_world, Mw, _ = world_from_feet(V, K)
    Vw = to_world(V)
    Kw = to_world(K)

    hit = _hit_row(folder)
    contact = int(hit["frame"]) if hit and "frame" in hit else T // 2
    contact = int(np.clip(contact, 0, T - 1))

    # Hitter: tallest box at contact, or the only player.
    hitter = 0
    if P > 1:
        heights = [boxes[p, contact, 3] - boxes[p, contact, 1] for p in range(P)]
        hitter = int(np.argmax(heights))

    hand_cam, hand_side = _hand_from_keys(K[hitter])
    pad = None
    paddle_side = os.path.join(folder, "hd_paddle.npz")
    if os.path.exists(paddle_side):
        Pz = np.load(paddle_side)
        pad = dict(G=Pz["G"], A=Pz["A"], N=Pz["N"], measured=Pz["measured"] if "measured" in Pz.files else np.ones(T, bool))
    elif masks is not None:
        try:
            pad = SL.fit_paddle(K[hitter], masks[hitter], f, W, H)
        except Exception:
            pad = None
    if pad is None:
        pad = SL.hand_paddle(K[hitter], hand_side)
        G = pad["G"].astype(np.float32)
        A = pad["A"].astype(np.float32)
        N = pad["N"].astype(np.float32)
        measured = pad["measured"].astype(bool)
    else:
        G = pad["G"].astype(np.float32)
        A = pad["A"].astype(np.float32)
        N = pad["N"].astype(np.float32)
        measured = pad["measured"].astype(bool)

    Gw = to_world(G)
    Aw = A @ Mw.T
    Nw = N @ Mw.T
    hand_w = to_world(hand_cam)

    ball_xy = None
    sidecar = os.path.join(folder, "hd_ball.npy")
    ball3 = os.path.join(folder, "hd_ball3d.npy")
    if os.path.exists(sidecar):
        ball_xy = np.load(sidecar)
    clip = clip or os.path.join(folder, "clip.mp4")
    if ball_xy is None and os.path.exists(clip):
        try:
            _, ball_xy, _, _, _ = BT.run(clip, npz)
        except Exception:
            ball_xy = None
    ball_cam = lift_ball(ball_xy if ball_xy is not None else np.full((T, 2), np.nan),
                         G, f, W, H, contact)
    # to_world on NaN rows: keep NaN
    ball_w = np.full((T, 3), np.nan, np.float32)
    if os.path.exists(ball3):
        ball_w = to_world(np.load(ball3).astype(np.float32))
    else:
        ok = np.isfinite(ball_cam[:, 0])
        if ok.any():
            ball_w[ok] = to_world(ball_cam[ok])
        # A lifted ball that lands under the floor still has a usable picture
        # sighting: sit it on the court rather than dropping the frame.
        low = np.isfinite(ball_w[:, 1]) & (ball_w[:, 1] < 0.037)
        ball_w[low, 1] = 0.037
        # At contact, if the picture ball is near the paddle, sit the ball on the face.
        # Face centre of a 16 in paddle with a 5 in handle is about 0.27 m along the shaft.
        face_along = 0.27
        if 0 <= contact < T and not np.isfinite(ball_w[contact, 0]):
            face = Gw[contact] + Aw[contact] * face_along + Nw[contact] * 0.04
            ball_w[contact] = face
    # Keep a tracked ball from sitting inside the paddle: push it to the nearer face.
    if 0 <= contact < T and np.isfinite(ball_w[contact, 0]):
        face = Gw[contact] + Aw[contact] * 0.27
        side = ball_w[contact] - face
        if np.linalg.norm(side) < 0.14:
            n = Nw[contact] / (np.linalg.norm(Nw[contact]) + 1e-9)
            # Prefer the side toward the filming camera (world z is away).
            if n[2] > 0:
                n = -n
            ball_w[contact] = face + n * 0.055

    motion = prepare_motion(
        Vw[hitter], Kw[hitter],
        dict(Gw=Gw, Aw=Aw, Nw=Nw, measured=measured, hand=hand_w),
        ball_w, contact, src_fps, slow=slow,
    )
    two = bool(hit and "two-handed" in str(hit.get("wing") or ""))
    return dict(
        folder=folder, faces=faces, T=T, src_fps=src_fps, contact=contact,
        hitter=hitter, hand=hand_side, hit=hit, two_handed=two,
        W=W, H=H, f=f, motion=motion, Mw=Mw,
        verts_src=Vw[hitter], keypoints_src=Kw[hitter],
    )


def blender_coords(X):
    """World y-up (x right, y up, z away) -> Blender z-up (x, -z, y)."""
    X = np.asarray(X, np.float32)
    out = np.empty_like(X)
    out[..., 0] = X[..., 0]
    out[..., 1] = -X[..., 2]
    out[..., 2] = X[..., 1]
    return out


def _dist_to_segment(P, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b - a
    l2 = float(np.dot(ab, ab)) + 1e-12
    t = np.clip(((P - a) @ ab) / l2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(P - proj, axis=1)


def classify_clothes(V_world, K_world):
    """Shirt / shorts / shoes / head from bones and height. World y is up.

    Height alone paints a hanging forearm as shorts. Bone distance keeps a
    T-shirt on the torso and short sleeves, and shoes on the feet, including
    on a crouched SAM 3D Body mesh.
    """
    V = np.asarray(V_world, np.float32)
    K = np.asarray(K_world, np.float32)
    y = V[:, 1]
    sh = 0.5 * (K[5, 1] + K[6, 1])
    hip = 0.5 * (K[9, 1] + K[10, 1])
    knee = 0.5 * (K[11, 1] + K[12, 1])
    ank = 0.5 * (K[13, 1] + K[14, 1])
    head_y = K[0, 1]
    head = (y > (sh + head_y) * 0.5) | (np.linalg.norm(V - K[0], axis=1) < 0.12)
    hand = np.zeros(len(V), bool)
    if len(K) > 62:
        hand = (np.linalg.norm(V - K[41], axis=1) < 0.09) | (np.linalg.norm(V - K[62], axis=1) < 0.09)
    torso = _dist_to_segment(V, 0.5 * (K[5] + K[6]), 0.5 * (K[9] + K[10]))
    upper_r = _dist_to_segment(V, K[6], 0.55 * K[6] + 0.45 * K[8])
    upper_l = _dist_to_segment(V, K[5], 0.55 * K[5] + 0.45 * K[7])
    shirt = ((torso < 0.22) | (upper_r < 0.09) | (upper_l < 0.09)) & (y <= sh + 0.05) & (y >= hip - 0.03) & ~head & ~hand
    shoes = (y <= ank + 0.07) & (
        (np.linalg.norm(V - K[13], axis=1) < 0.17) | (np.linalg.norm(V - K[14], axis=1) < 0.17)
    )
    shorts = (y < hip + 0.03) & (y >= (hip + knee) * 0.5 - 0.02) & ~shoes & ~hand & ~shirt
    return dict(head=head, shirt=shirt, shorts=shorts, shoes=shoes)


def flatten_face(V, K):
    """Pull head vertices toward a fitted ellipsoid so the mannequin reads as faceless.

    The body pose is unchanged. Only vertices near the head keypoint move, and
    only toward the ellipsoid fitted to those same vertices.
    """
    V = np.asarray(V, np.float32).copy()
    head = K[0]
    d = np.linalg.norm(V - head, axis=1)
    sel = d < 0.16
    if sel.sum() < 12:
        return V
    P = V[sel]
    c = P.mean(0)
    Q = P - c
    try:
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
    except np.linalg.LinAlgError:
        return V
    axes = vt
    local = Q @ axes.T
    radii = np.maximum(np.percentile(np.abs(local), 90, axis=0), 0.04)
    # Project each head vertex onto the ellipsoid, then blend most of the way.
    loc = (V[sel] - c) @ axes.T
    scaled = loc / radii
    n = np.linalg.norm(scaled, axis=1, keepdims=True)
    on = (scaled / np.maximum(n, 1e-6)) * radii
    target = on @ axes + c
    V[sel] = (0.25 * V[sel] + 0.75 * target).astype(np.float32)
    return V


def inflate_clothes(V, faces, masks, amount=0.016):
    """Push shirt, shorts and shoes out along the vertex normal so they read as garments."""
    V = np.asarray(V, np.float32).copy()
    N = np.zeros_like(V)
    # SAM faces may be triangles or quads.
    faces = np.asarray(faces, np.int32)
    if faces.ndim == 2 and faces.shape[1] >= 3:
        tri = V[faces[:, :3]]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for k in range(3):
            np.add.at(N, faces[:, k], fn)
    lens = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(lens, 1e-9)
    V[masks["shirt"]] = V[masks["shirt"]] + N[masks["shirt"]] * amount
    V[masks["shorts"]] = V[masks["shorts"]] + N[masks["shorts"]] * (amount * 0.85)
    V[masks["shoes"]] = V[masks["shoes"]] + N[masks["shoes"]] * 0.008
    return V
