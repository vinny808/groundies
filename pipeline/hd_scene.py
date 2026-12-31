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


def world_from_feet(V):
    """Same floor fit as teach_render: y up, floor near 0."""
    P, T = V.shape[0], V.shape[1]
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
    right = np.array([1, 0, 0], np.float32)
    fwd = np.cross(right, down)
    Mw = np.stack([right, -down, fwd])

    def to_world(X):
        return (X @ Mw.T) + np.array([0, c0, 0], np.float32)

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


def load_hit(folder, clip=None, src_fps=30.0):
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

    to_world, Mw, _ = world_from_feet(V)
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
        G = hand_cam.copy()
        A = np.zeros_like(G)
        N = np.zeros_like(G)
        for i in range(T):
            A[i] = np.array([0.05, -0.2, 1.0], np.float32)
            N[i] = np.array([0.1, 1.0, 0.0], np.float32)
        measured = np.zeros(T, bool)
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
        # A lifted ball that lands under the floor is not a usable 3D point.
        low = np.isfinite(ball_w[:, 1]) & (ball_w[:, 1] < 0.02)
        ball_w[low] = np.nan
        # At contact, if the picture ball is near the paddle, sit the ball on the face.
        if 0 <= contact < T and not np.isfinite(ball_w[contact, 0]):
            face = Gw[contact] + Aw[contact] * 0.22 + Nw[contact] * 0.04
            ball_w[contact] = face
    # Keep a tracked ball from sitting inside the paddle: push it to the nearer face.
    if 0 <= contact < T and np.isfinite(ball_w[contact, 0]):
        face = Gw[contact] + Aw[contact] * 0.24
        side = ball_w[contact] - face
        if np.linalg.norm(side) < 0.12:
            n = Nw[contact] / (np.linalg.norm(Nw[contact]) + 1e-9)
            # Prefer the side toward the filming camera (world z is away).
            if n[2] > 0:
                n = -n
            ball_w[contact] = face + n * 0.055

    motion = prepare_motion(
        Vw[hitter], Kw[hitter],
        dict(Gw=Gw, Aw=Aw, Nw=Nw, measured=measured, hand=hand_w),
        ball_w, contact, src_fps, slow=2.0,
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


def classify_clothes(V_world, K_world):
    """Shirt / shorts / shoes / head from the posed mesh. World y is up."""
    y = V_world[:, 1]
    sh = 0.5 * (K_world[5, 1] + K_world[6, 1])
    hip = 0.5 * (K_world[9, 1] + K_world[10, 1])
    knee = 0.5 * (K_world[11, 1] + K_world[12, 1])
    ank = 0.5 * (K_world[13, 1] + K_world[14, 1])
    head_y = K_world[0, 1]
    head = y > (sh + head_y) * 0.5
    shirt = (y <= sh + 0.04) & (y >= hip - 0.02) & ~head
    shorts = (y < hip + 0.02) & (y >= (hip + knee) * 0.5)
    shoes = y <= ank + 0.06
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


def inflate_clothes(V, faces, masks, amount=0.008):
    """Push shirt and shorts out along the vertex normal so they read as garments."""
    V = np.asarray(V, np.float32).copy()
    N = np.zeros_like(V)
    tri = V[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(N, faces[:, k], fn)
    lens = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(lens, 1e-9)
    wear = masks["shirt"] | masks["shorts"] | masks["shoes"]
    V[wear] = V[wear] + N[wear] * amount
    V[masks["shoes"]] = V[masks["shoes"]] + N[masks["shoes"]] * 0.004
    return V
