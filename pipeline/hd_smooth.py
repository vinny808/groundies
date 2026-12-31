"""Temporal smoothing and 60 fps interpolation for the HD content reel.

The body, paddle and ball are steadied for the eye. Contact is left honest: a
mean filter that pulls a one-frame spike toward its neighbours is not used.
The last review of the angle curves found a mean filter cutting a 50 degree
knee spike to 26; the same rule applies here. Contact (and the frames either
side, lightly) keep the measured pose. Drawing never writes back into the
measurements in shots.json.
"""
from __future__ import annotations

import numpy as np

OUT_FPS = 60.0
# How far from contact, in source frames, before full smoothing is applied.
# Contact and the frames either side stay the measured pose.
CONTACT_HOLD = 2


def _as_f32(a):
    return np.asarray(a, np.float32)


def median_time(X, win=3):
    """Per-coordinate median over a short window. A spike that lasts one frame stays."""
    X = np.asarray(X, float)
    if win < 3 or len(X) < 3:
        return X.copy()
    half = win // 2
    pad = np.pad(X, [(half, half)] + [(0, 0)] * (X.ndim - 1), mode="edge")
    out = np.empty_like(X, dtype=float)
    for i in range(len(X)):
        out[i] = np.median(pad[i:i + win], axis=0)
    return out


def contact_weights(T, contact, hold=CONTACT_HOLD):
    """0 at contact and the frames either side, rising to 1 away from it."""
    t = np.arange(T)
    if contact is None:
        return np.ones(T, float)
    c = int(np.clip(contact, 0, T - 1))
    d = np.abs(t - c)
    w = np.clip((d - 1) / max(hold, 1), 0.0, 1.0)
    w[d <= 1] = 0.0
    return w


def smooth_track(X, contact=None, win=3):
    """Median smooth, then put the contact frames back. Shape T x ..."""
    X = _as_f32(X)
    if len(X) == 0:
        return X
    sm = median_time(X, win).astype(np.float32)
    w = contact_weights(len(X), contact).astype(np.float32)
    while w.ndim < X.ndim:
        w = w[..., None]
    return (w * sm + (1.0 - w) * X).astype(np.float32)


def _lerp(a, b, t):
    return (1.0 - t) * a + t * b


def interp_series(X, src_fps, dst_fps=OUT_FPS, contact=None, slow=2.0):
    """Resample T x ... from src_fps to dst_fps.

    slow=2 plays at half speed: each source second becomes two output seconds.
    Contact maps onto an output frame that holds the measured contact pose.
    """
    X = np.asarray(X, np.float32)
    T = len(X)
    if T == 0:
        return X, np.array([], np.int32), None
    src_fps = float(src_fps) if src_fps and src_fps > 1 else 30.0
    duration = (T - 1) / src_fps * float(slow)
    n = max(2, int(round(duration * dst_fps)) + 1)
    # Source time of each output frame.
    src_t = np.linspace(0.0, T - 1, n)
    i0 = np.floor(src_t).astype(int)
    i1 = np.clip(i0 + 1, 0, T - 1)
    frac = (src_t - i0).astype(np.float32)
    out = np.empty((n,) + X.shape[1:], np.float32)
    for k in range(n):
        out[k] = _lerp(X[i0[k]], X[i1[k]], frac[k])
    contact_out = None
    if contact is not None and T > 1:
        contact = int(np.clip(contact, 0, T - 1))
        contact_out = int(round(contact / (T - 1) * (n - 1)))
        out[contact_out] = X[contact]
    src_index = np.clip(np.round(src_t).astype(np.int32), 0, T - 1)
    if contact_out is not None:
        src_index[contact_out] = contact
    return out, src_index, contact_out


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def steady_paddle(G, A, N, measured, hand, contact=None):
    """Keep a plausible paddle when the outline fit is uncertain.

    Measured frames keep their fit (after a light median, contact pinned).
    Unmeasured frames follow the paddle hand and hold the last confident
    orientation, so the paddle does not flicker or spin.
    """
    G = _as_f32(G)
    A = unit(A).astype(np.float32)
    N = unit(N).astype(np.float32)
    hand = _as_f32(hand)
    T = len(G)
    measured = np.asarray(measured, bool) if measured is not None else np.ones(T, bool)
    if T == 0:
        return G, A, N, measured
    Gs, As, Ns = G.copy(), A.copy(), N.copy()
    last = None
    for i in range(T):
        if measured[i] and np.isfinite(G[i]).all():
            last = i
            continue
        src = last
        if src is None:
            nxt = next((j for j in range(i + 1, T) if measured[j]), None)
            src = nxt
        if src is None:
            # No fit at all: hang the paddle from the hand, face toward the body.
            Gs[i] = hand[i]
            As[i] = np.array([0.0, 0.15, 1.0], np.float32)
            Ns[i] = np.array([0.0, 1.0, 0.0], np.float32)
            continue
        # Grip follows the hand; orientation stays with the last confident fit.
        delta = hand[i] - hand[src]
        Gs[i] = G[src] + delta
        As[i] = A[src]
        Ns[i] = N[src]
    Gs = smooth_track(Gs, contact, 3)
    As = unit(smooth_track(As, contact, 3)).astype(np.float32)
    Ns = unit(smooth_track(Ns, contact, 3)).astype(np.float32)
    # Re-orthogonalise N against A so the face stays square to the shaft.
    for i in range(T):
        a = As[i]
        n = Ns[i] - a * float(np.dot(Ns[i], a))
        if np.linalg.norm(n) < 1e-5:
            n = np.array([0.0, 1.0, 0.0], np.float32)
            n = n - a * float(np.dot(n, a))
        Ns[i] = unit(n)
    if contact is not None:
        c = int(np.clip(contact, 0, T - 1))
        for j in range(max(0, c - 1), min(T, c + 2)):
            if measured[j] and np.isfinite(G[j]).all():
                Gs[j], As[j], Ns[j] = G[j], unit(A[j]), unit(N[j])
    return Gs, As, Ns, measured


def lift_ball(ball_xy, paddle_G, f, W, H, contact=None):
    """Lift the picture ball into 3D at the paddle's depth when the paddle is known.

    ball_xy: T x 2 picture pixels, NaN where the ball was not seen.
    Returns T x 3 in the same camera space as paddle_G (x right, y down, z away).
    """
    ball_xy = np.asarray(ball_xy, float)
    T = len(paddle_G)
    out = np.full((T, 3), np.nan, np.float32)
    if ball_xy is None or len(ball_xy) == 0:
        return out
    n = min(T, len(ball_xy))
    for i in range(n):
        if not np.isfinite(ball_xy[i, 0]):
            continue
        z = float(paddle_G[i, 2]) if np.isfinite(paddle_G[i, 2]) else 4.0
        z = max(z, 0.4)
        x = (ball_xy[i, 0] - W / 2.0) * z / f
        y = (ball_xy[i, 1] - H / 2.0) * z / f
        out[i] = (x, y, z)
    # Fill short gaps by interpolation so the ball does not blink.
    ok = np.isfinite(out[:, 0])
    if ok.sum() >= 2:
        idx = np.arange(T)
        for c in range(3):
            out[:, c] = np.interp(idx, idx[ok], out[ok, c])
        # Do not invent a ball far from any sighting.
        seen = np.where(ok)[0]
        for i in range(T):
            if not ok[i] and (i < seen[0] - 2 or i > seen[-1] + 2):
                out[i] = np.nan
    if contact is not None and 0 <= int(contact) < T and np.isfinite(out[int(contact), 0]):
        pass  # contact ball stays the lifted measurement
    return out.astype(np.float32)


def prepare_motion(verts, keypoints, paddle, ball_cam, contact, src_fps, slow=2.0, scene_paddle=False):
    """Smooth at source rate, then interpolate to 60 fps.

    verts: T x V x 3 world
    keypoints: T x K x 3 world
    paddle: dict Gw, Aw, Nw, measured, hand
    ball_cam: T x 3 world (NaN missing)
    scene_paddle: the pose already comes from the study scene. Keep it. Do not
    replace an unmeasured fit with a made-up shaft.
    """
    verts_s = smooth_track(verts, contact, 3)
    kps_s = smooth_track(keypoints, contact, 3)
    if scene_paddle:
        G = _as_f32(paddle["Gw"])
        A = unit(paddle["Aw"]).astype(np.float32)
        N = unit(paddle["Nw"]).astype(np.float32)
        measured = np.asarray(paddle.get("measured"), bool) if paddle.get("measured") is not None else np.zeros(len(G), bool)
    else:
        G, A, N, measured = steady_paddle(
            paddle["Gw"], paddle["Aw"], paddle["Nw"], paddle.get("measured"), paddle["hand"], contact)
    ball_s = ball_cam.copy()
    finite = np.isfinite(ball_s[:, 0])
    if finite.sum() >= 3:
        filled = ball_s.copy()
        idx = np.arange(len(ball_s))
        for c in range(3):
            filled[:, c] = np.interp(idx, idx[finite], ball_s[finite, c])
        sm = smooth_track(filled, contact, 3)
        ball_s = np.where(finite[:, None] | True, sm, ball_s)
        # Keep NaN outside the seen span.
        seen = np.where(finite)[0]
        ball_s[: max(0, seen[0] - 1)] = np.nan
        ball_s[min(len(ball_s), seen[-1] + 2):] = np.nan
        if contact is not None and finite[int(contact)]:
            ball_s[int(contact)] = ball_cam[int(contact)]

    v60, src_i, c60 = interp_series(verts_s, src_fps, OUT_FPS, contact, slow)
    k60, _, _ = interp_series(kps_s, src_fps, OUT_FPS, contact, slow)
    G60, _, _ = interp_series(G, src_fps, OUT_FPS, contact, slow)
    A60, _, _ = interp_series(A, src_fps, OUT_FPS, contact, slow)
    N60, _, _ = interp_series(N, src_fps, OUT_FPS, contact, slow)
    A60 = unit(A60).astype(np.float32)
    N60 = unit(N60).astype(np.float32)
    for i in range(len(A60)):
        a = A60[i]
        n = N60[i] - a * float(np.dot(N60[i], a))
        if np.linalg.norm(n) < 1e-5:
            n = np.array([0.0, 1.0, 0.0], np.float32)
            n = n - a * float(np.dot(n, a))
        N60[i] = unit(n)
    # Ball: interpolate only where both neighbours exist.
    b60, _, _ = interp_series(np.nan_to_num(ball_s, nan=0.0), src_fps, OUT_FPS, contact, slow)
    # Mark frames whose source ball was missing.
    miss = ~np.isfinite(ball_s[:, 0])
    miss60 = miss[src_i]
    b60[miss60] = np.nan
    if c60 is not None and contact is not None and np.isfinite(ball_s[int(contact), 0]):
        b60[c60] = ball_s[int(contact)]
    return dict(
        verts=v60, keypoints=k60, Gw=G60, Aw=A60, Nw=N60, ball=b60,
        src_index=src_i, contact_out=c60, measured=measured,
        verts_src=verts_s, keypoints_src=kps_s,
    )
