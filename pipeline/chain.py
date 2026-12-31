"""Kinetic chain: the order and timing of each body's peak turn, from the 3D joints.

The teaching idea is that each part starts before the last one stops: feet, then legs, hips, trunk,
shoulder, elbow, wrist, hand. This module measures that from the body already fitted, as peak
angular speed of each segment, and says when the measured order is not that sequence.

Camera space: x right, y down, z away. Speeds use the real frame rate when it is known.

None of these peaks has been checked against a lab motion-capture system. Depth toward the camera
is the weak axis, so a turn that happens mostly toward or away from the lens is marked low confidence.
"""
from __future__ import annotations

import numpy as np

from joints import (
    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_HIP, R_HIP, L_KNEE, R_KNEE,
    L_ANKLE, R_ANKLE, HAND, unit,
)

# Drawing colours, BGR, matching the reference legend as closely as a name allows.
# HAND yellow, WRIST orange, ELBOW red, SHOULDER pink, TRUNK green, HIPS teal, LEGS blue, FEET purple.
SEGMENTS = (
    ("feet", "FEET", (220, 80, 180)),
    ("legs", "LEGS", (230, 140, 50)),
    ("hips", "HIPS", (200, 190, 40)),
    ("trunk", "TRUNK", (70, 190, 70)),
    ("shoulder", "SHOULDER", (180, 120, 230)),
    ("elbow", "ELBOW", (50, 50, 220)),
    ("wrist", "WRIST", (40, 140, 240)),
    ("hand", "HAND", (40, 220, 240)),
)
ORDER = [s[0] for s in SEGMENTS]
L_TOE, R_TOE = 15, 18          # first toe joint of each foot in MHR70 (see mechanics.L_TOES / R_TOES)


def _dir(a, b):
    return unit(np.asarray(b, float) - np.asarray(a, float))


def _ang_speed(dirs, fps):
    """Degrees a second between consecutive unit directions. First frame copies the second."""
    dirs = np.asarray(dirs, float)
    T = len(dirs)
    out = np.zeros(T)
    for i in range(1, T):
        c = float(np.clip(dirs[i] @ dirs[i - 1], -1, 1))
        out[i] = np.degrees(np.arccos(c)) * fps
    if T > 1:
        out[0] = out[1]
    return out


def _smooth(v, n=5):
    if len(v) < 3:
        return v
    k = np.ones(n) / n
    return np.convolve(np.pad(v, n // 2, mode="edge"), k, mode="valid")


def segment_dirs(K, hand="right"):
    """Unit direction of each chain segment, every frame. K: T x 70 x 3."""
    K = np.asarray(K, float)
    H = HAND[hand if hand in HAND else "right"]
    other = "left" if hand == "right" else "right"
    Ho = HAND[other]
    feet, legs, hips, trunk, shoulder, elbow, wrist, hand_d = [], [], [], [], [], [], [], []
    for k in K:
        feet.append(unit(_dir(k[L_ANKLE], k[L_TOE]) + _dir(k[R_ANKLE], k[R_TOE])))
        legs.append(unit(_dir(k[L_HIP], k[L_KNEE]) + _dir(k[R_HIP], k[R_KNEE])))
        hips.append(_dir(k[L_HIP], k[R_HIP]))
        trunk.append(_dir(0.5 * (k[L_HIP] + k[R_HIP]), 0.5 * (k[L_SHOULDER] + k[R_SHOULDER])))
        shoulder.append(_dir(k[H["sh"]], k[H["el"]]))
        elbow.append(_dir(k[H["el"]], k[H["wr"]]))
        wrist.append(_dir(k[H["wr"]], 0.5 * (k[H["idx"]] + k[H["pky"]])))
        # Hand: wrist to the middle fingertip, so it is not the same direction as the wrist-to-knuckle reading.
        hd = _dir(k[H["wr"]], k[H["mid"]])
        if np.linalg.norm(k[H["wr"]] - k[Ho["wr"]]) < 0.28:
            hd = unit(hd + _dir(k[Ho["wr"]], k[Ho["mid"]]))
        hand_d.append(hd)
    return dict(feet=np.array(feet), legs=np.array(legs), hips=np.array(hips), trunk=np.array(trunk),
                shoulder=np.array(shoulder), elbow=np.array(elbow), wrist=np.array(wrist), hand=np.array(hand_d))


def measure(K, fps=30.0, hand="right", contact=None, a0=None, a1=None):
    """Peak angular speed of each segment, the order they peak, gaps in ms, and whether the order holds."""
    K = np.asarray(K, float)
    T = len(K)
    fps = float(fps) if fps else 30.0
    contact = int(np.clip(0 if contact is None else contact, 0, T - 1))
    a0 = max(0, contact - 20) if a0 is None else int(a0)
    a1 = min(T - 1, contact + 12) if a1 is None else int(a1)
    if len(K) >= 3:
        ker = np.array([1.0, 2.0, 1.0]) / 4
        Ks = K.copy()
        for c in range(3):
            Ks[:, :, c] = np.stack([np.convolve(np.pad(K[:, j, c], 1, mode="edge"), ker, mode="valid") for j in range(K.shape[1])], 1)
        K = Ks
    dirs = segment_dirs(K, hand)
    peaks = []
    curves = {}
    for key, label, _col in SEGMENTS:
        spd = _smooth(_ang_speed(dirs[key], fps))
        curves[key] = [round(float(v), 1) for v in spd[a0:a1 + 1]]
        window = spd[a0:a1 + 1]
        # 4 mm of joint jitter on a still body used to clear 20 deg/s and invent an order.
        floor = max(60.0, 2.5 * float(np.median(window)) + 20.0) if len(window) else 60.0
        if not len(window) or float(window.max()) < floor:
            peaks.append(dict(segment=key, label=label, frame=None, deg_s=None, t_ms=None, weak=True))
            continue
        j = int(np.argmax(window))
        fr = a0 + j
        peaks.append(dict(segment=key, label=label, frame=fr, deg_s=round(float(window[j]), 1),
                          t_ms=round((fr - contact) * 1000.0 / fps, 1), weak=False))
    timed = [p for p in peaks if p["frame"] is not None]
    sequence = sorted(timed, key=lambda p: (p["frame"], ORDER.index(p["segment"])))
    gaps = []
    for a, b in zip(sequence, sequence[1:]):
        gaps.append(dict(after=a["segment"], before=b["segment"],
                         gap_ms=round((b["frame"] - a["frame"]) * 1000.0 / fps, 1)))
    measured_order = [p["segment"] for p in sequence]
    expected = [s for s in ORDER if s in measured_order]
    # Too few confident peaks: do not call the order wrong.
    in_order = True if len(measured_order) < 3 else measured_order == expected
    out_of = []
    if not in_order:
        rank = {s: i for i, s in enumerate(ORDER)}
        for a, b in zip(measured_order, measured_order[1:]):
            if rank[b] < rank[a]:
                out_of.append(f"{b} peaked before {a}")
    return dict(
        segments=[dict(key=k, label=lab, colour=list(col)) for k, lab, col in SEGMENTS],
        peaks=peaks,
        sequence=measured_order,
        expected=ORDER,
        in_order=in_order,
        out_of_sequence=out_of,
        gaps_ms=gaps,
        curves=curves,
        frames=list(range(a0, a1 + 1)),
        contact=contact,
        fps=fps,
        note="Peak turn of each part, from one camera. Order is flagged when a later part peaks before an earlier one. Not a lab measurement.",
    )


def glow_at(chain, frame, hold=2):
    """Which segment is glowing on this frame: the one whose peak is nearest, within `hold` frames."""
    best = None
    for p in chain.get("peaks") or []:
        if p.get("frame") is None:
            continue
        d = abs(int(p["frame"]) - int(frame))
        if d <= hold and (best is None or d < best[0]):
            best = (d, p["segment"])
    return None if best is None else best[1]
