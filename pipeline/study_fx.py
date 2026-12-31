"""Overlays for the 3D study: teaching skeleton, angle arcs, kinetic-chain glow, callouts, PIP.

Drawn on CPU with OpenCV. A number is shown only when the angle series has a value on that frame.
"""
from __future__ import annotations

import cv2
import numpy as np

from joints import (
    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, HAND, at_frame,
)

# Bones of the teaching skeleton, and which highlight name uses them.
BONES = {
    "hip": [(R_SHOULDER, R_HIP), (R_HIP, R_KNEE), (L_HIP, R_HIP)],
    "knee": [(R_HIP, R_KNEE), (R_KNEE, R_ANKLE)],
    "elbow": [(R_SHOULDER, R_ELBOW), (R_ELBOW, 41)],
    "wrist": [(R_ELBOW, 41), (41, 28), (41, 40)],
    "arm": [(R_SHOULDER, R_ELBOW), (R_ELBOW, 41), (41, 28)],
    "shoulders": [(L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (R_SHOULDER, R_ELBOW)],
    "hips": [(L_HIP, R_HIP), (L_HIP, L_KNEE), (R_HIP, R_KNEE)],
}
CHAIN_JOINTS = {
    "feet": [L_ANKLE, R_ANKLE, 15, 16, 18, 19],
    "legs": [L_KNEE, R_KNEE, L_ANKLE, R_ANKLE],
    "hips": [L_HIP, R_HIP],
    "trunk": [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP],
    "shoulder": [R_SHOULDER, R_ELBOW],
    "elbow": [R_ELBOW, 41],
    "wrist": [41, 28, 40],
    "hand": [41, 28, 32, 40],
}
ANGLE_JOINTS = (
    ("knee_right_deg", R_HIP, R_KNEE, R_ANKLE, "R knee"),
    ("knee_left_deg", L_HIP, L_KNEE, L_ANKLE, "L knee"),
    ("hip_right_deg", R_SHOULDER, R_HIP, R_KNEE, "R hip"),
    ("hip_left_deg", L_SHOULDER, L_HIP, L_KNEE, "L hip"),
    ("elbow_bend_deg", R_SHOULDER, R_ELBOW, 41, "elbow"),
    ("wrist_extension_deg", R_ELBOW, 41, 28, "wrist"),
)


def _project(cam, X):
    uv, d = cam(np.asarray(X, float).reshape(-1, 3))
    return uv, d


def draw_skeleton(img, cam, Kw, highlight, hand_side=1.0):
    """White bones and orange joints on one body part."""
    if Kw is None or not highlight:
        return
    bones = BONES.get(highlight) or []
    # Mirror right-side bones onto the left when the paddle is in the left hand.
    if hand_side < 0:
        swap = {R_SHOULDER: L_SHOULDER, L_SHOULDER: R_SHOULDER, R_ELBOW: L_ELBOW, L_ELBOW: R_ELBOW,
                R_HIP: L_HIP, L_HIP: R_HIP, R_KNEE: L_KNEE, L_KNEE: R_KNEE, R_ANKLE: L_ANKLE, L_ANKLE: R_ANKLE,
                41: 62, 28: 49, 40: 61}
        bones = [(swap.get(a, a), swap.get(b, b)) for a, b in bones]
    uv, d = _project(cam, Kw)
    for a, b in bones:
        if d[a] < 0.2 or d[b] < 0.2:
            continue
        pa, pb = tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int))
        cv2.line(img, pa, pb, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(img, pa, 5, (40, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pb, 5, (40, 140, 255), -1, cv2.LINE_AA)


def draw_chain_glow(img, cam, Kw, chain, frame, hand_side=1.0):
    """Light the segment that is at its peak turn, in the legend colour."""
    if Kw is None or not chain:
        return
    import chain as CH
    key = CH.glow_at(chain, frame)
    if not key:
        return
    col = next((c for k, _l, c in CH.SEGMENTS if k == key), (200, 200, 200))
    ids = list(CHAIN_JOINTS.get(key) or [])
    if hand_side < 0 and key in ("shoulder", "elbow", "wrist", "hand"):
        swap = {R_SHOULDER: L_SHOULDER, R_ELBOW: L_ELBOW, 41: 62, 28: 49, 40: 61, 32: 53}
        ids = [swap.get(i, i) for i in ids]
    uv, d = _project(cam, Kw)
    pts = [tuple(np.round(uv[i]).astype(int)) for i in ids if d[i] > 0.2]
    for p in pts:
        cv2.circle(img, p, 11, col, 2, cv2.LINE_AA)
        cv2.circle(img, p, 5, col, -1, cv2.LINE_AA)
    if len(pts) >= 2:
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, col, 3, cv2.LINE_AA)


def draw_legend(img, chain, x, y):
    """BODY KINETIC CHAIN legend."""
    import chain as CH
    cv2.putText(img, "BODY KINETIC CHAIN", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    yy = y + 16
    glowing = None
    for key, lab, col in CH.SEGMENTS:
        cv2.circle(img, (x + 6, yy - 4), 4, col, -1, cv2.LINE_AA)
        cv2.putText(img, lab, (x + 16, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        yy += 14
    if chain and not chain.get("in_order", True):
        cv2.putText(img, "order out of sequence", (x, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 80, 240), 1, cv2.LINE_AA)


def _arc(img, p0, p1, p2, colour):
    """A small arc at p1 between rays to p0 and p2."""
    v1, v2 = p0 - p1, p2 - p1
    a1 = np.degrees(np.arctan2(v1[1], v1[0])); a2 = np.degrees(np.arctan2(v2[1], v2[0]))
    r = 18
    cv2.ellipse(img, tuple(np.round(p1).astype(int)), (r, r), 0, a1, a2, colour, 2, cv2.LINE_AA)


def draw_angles(img, cam, Kw, series, frame, hand_side=1.0):
    """Arc plus degree number at each joint that has a trusted reading."""
    if Kw is None or not series:
        return
    row = at_frame(series, frame)
    if not row:
        return
    uv, d = _project(cam, Kw)
    swap = {}
    if hand_side < 0:
        swap = {R_SHOULDER: L_SHOULDER, R_ELBOW: L_ELBOW, R_HIP: L_HIP, R_KNEE: L_KNEE, R_ANKLE: L_ANKLE, 41: 62, 28: 49}
    conf = series.get("confidence") or {}
    for key, a, b, c, lab in ANGLE_JOINTS:
        val = row.get(key)
        if val is None or conf.get(key) == "withheld":
            continue
        ia, ib, ic = swap.get(a, a), swap.get(b, b), swap.get(c, c)
        if min(d[ia], d[ib], d[ic]) < 0.2:
            continue
        p0, p1, p2 = uv[ia], uv[ib], uv[ic]
        _arc(img, p0, p1, p2, (80, 220, 255))
        tag = f"{val:.0f}"
        if conf.get(key) in ("rough", "low"):
            tag = "~" + tag
        cv2.putText(img, tag, (int(p1[0]) + 10, int(p1[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 255), 1, cv2.LINE_AA)
    # Side bend: a small mark at the mid-trunk.
    sb = row.get("side_bend_deg")
    if sb is not None and conf.get("side_bend_deg") != "withheld":
        mid = 0.5 * (uv[L_SHOULDER] + uv[R_SHOULDER])
        cv2.putText(img, f"side {sb:.0f}", (int(mid[0]) + 8, int(mid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 220, 255), 1, cv2.LINE_AA)


def draw_speed_labels(img, cam, S, k, hold):
    """Tip and peak speed, reference format '35.6 mph - 15.9 m/s'."""
    MPH = 2.237
    if S.tip_mps is None and getattr(S, "peak_mps", None) is None:
        return
    if hold and S.tip_mps is not None:
        uv, d = cam(S.path[S.fh][None]); u = uv[0]
        if d[0] > 0.2:
            v = S.tip_mps
            lab = f"{v * MPH:.1f} mph - {v:.1f} m/s"
            cv2.putText(img, "Tip  " + lab, (12, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 230, 255), 1, cv2.LINE_AA)
    if getattr(S, "peak_mps", None) is not None and k >= getattr(S, "peak_frame", S.fh):
        v = S.peak_mps
        cv2.putText(img, f"Peak  {v * MPH:.1f} mph - {v:.1f} m/s", (12, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 160, 255), 1, cv2.LINE_AA)


def draw_face_and_height(img, cam, S, hold):
    """Face-tilt line and contact-height line at contact, only when the reading is trusted."""
    if not hold:
        return
    # Contact height from the paddle hand above the floor.
    if S.Kw is not None:
        hand = 41 if S.hand_side > 0 else 62
        p = S.Kw[S.fh, hand]
        base = np.array([p[0], 0.0, p[2]])
        uv, d = cam(np.stack([base, p]))
        if d.min() > 0.2:
            a, b = tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int))
            cv2.line(img, a, b, (40, 220, 240), 2, cv2.LINE_AA)
            cm = float(p[1]) * 100.0
            inches = cm / 2.54
            cv2.putText(img, f"+{inches:.0f} in / {cm:.0f} cm", (b[0] + 8, b[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 220, 240), 1, cv2.LINE_AA)
    # Face tilt: only if shots later filled S.face. Scene may not have it; skip quietly.
    face = getattr(S, "face", None)
    if face and face.get("face_confidence") in ("good", "likely") and face.get("face_deg") is not None:
        G, A, N = S.G[S.fh], S.A[S.fh], S.N[S.fh]
        tip = G + A * 0.22
        uv, d = cam(np.stack([G, tip, G + N * 0.12]))
        if d.min() > 0.2:
            cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[2]).astype(int)), (40, 40, 230), 2, cv2.LINE_AA)
            word = face.get("face_word") or ""
            cv2.putText(img, f"Face tilt = {face['face_deg']:.0f} {word}", (12, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 230), 1, cv2.LINE_AA)
    elif hold:
        cv2.putText(img, "Face angle not clear on this shot", (12, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


def draw_callouts(img, S):
    calls = getattr(S, "calls", None)
    if not calls:
        return
    y = 168
    for lab in calls.get("labels") or []:
        cv2.putText(img, lab, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
        y += 18


def draw_pip_frame(img, S, k):
    """Picture-in-picture of the real clip, kept in sync. Falls back to the old cut-out."""
    fr = S.frame(k)
    if fr is None:
        return False
    ih, iw = 150, 200
    pip = cv2.resize(fr, (iw, ih), interpolation=cv2.INTER_AREA)
    y0, x0 = img.shape[0] - ih - 28, 10
    img[y0:y0 + ih, x0:x0 + iw] = pip
    cv2.rectangle(img, (x0, y0), (x0 + iw, y0 + ih), (200, 200, 200), 1)
    # Timing / footwork tags on the PIP.
    foot = getattr(S, "foot", None)
    if foot:
        import footwork
        tag = footwork.tag_on(foot, k)
        if tag:
            cv2.putText(img, tag["label"], (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 220, 240), 1, cv2.LINE_AA)
        # Tracking line: ball to head, when both are known in the picture.
        if S.K2 is not None and S.ball is not None and 0 <= k < len(S.ball) and np.isfinite(S.ball[k, 0]):
            H, W = fr.shape[:2]
            sx, sy = iw / W, ih / H
            bx, by = S.ball[k, 0] * sx + x0, S.ball[k, 1] * sy + y0
            hx, hy = S.K2[k, 0, 0] * sx + x0, S.K2[k, 0, 1] * sy + y0
            cv2.line(img, (int(bx), int(by)), (int(hx), int(hy)), (80, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "from the video", (x0, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 215, 215), 1, cv2.LINE_AA)
    return True


def draw_forearms(img, cam, Kw, two_handed, hand_side=1.0):
    """Colour each forearm when both hands are on the paddle."""
    if Kw is None or not two_handed:
        return
    uv, d = _project(cam, Kw)
    for el, wr, col in ((R_ELBOW, 41, (40, 160, 255)), (L_ELBOW, 62, (255, 180, 60))):
        if d[el] > 0.2 and d[wr] > 0.2:
            cv2.line(img, tuple(np.round(uv[el]).astype(int)), tuple(np.round(uv[wr]).astype(int)), col, 4, cv2.LINE_AA)
