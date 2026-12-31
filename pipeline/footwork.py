"""Footwork and timing tags from the 3D feet, the paddle hand, and the ball's bounce.

Steps are found from the feet: a foot that travels and then stops is a step. A long travel is a
BIG STEP, a short one a SMALL STEP. READY is the last quiet stance before the swing. Paddle-back
is the frame the paddle hand starts going back, compared with the bounce.

These are coaching tags from one camera, not a force-plate reading. Depth toward the lens is weak,
so a step straight toward or away from the camera can be missed or look small.
"""
from __future__ import annotations

import numpy as np

from joints import L_ANKLE, R_ANKLE, HAND, unit

L_HEEL, R_HEEL = 17, 20

STEP_MIN_M = 0.12          # a foot must travel this far to count as a step
BIG_STEP_M = 0.40          # at or above this, the step is big
QUIET_MPS = 0.35
READY_LOOKBACK = 25
PADDLE_BACK_M = 0.08       # hand moved this far back from its ready place


def _feet(K):
    K = np.asarray(K, float)
    return 0.5 * (K[:, L_ANKLE] + K[:, L_HEEL]), 0.5 * (K[:, R_ANKLE] + K[:, R_HEEL])


def _speed(P, fps):
    if len(P) < 2:
        return np.zeros(len(P))
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) * fps
    return np.r_[v[:1], v]


def steps(K, fps=30.0, a0=0, a1=None):
    """Steps in the window: [{foot, start, end, travel_m, kind, label}]."""
    K = np.asarray(K, float)
    T = len(K)
    a1 = T - 1 if a1 is None else int(a1)
    a0 = int(np.clip(a0, 0, T - 1)); a1 = int(np.clip(a1, a0, T - 1))
    fps = float(fps) if fps else 30.0
    left, right = _feet(K)
    out = []
    small_n = 0
    for name, P in (("left", left), ("right", right)):
        spd = _speed(P, fps)
        i = a0
        while i <= a1:
            if spd[i] < QUIET_MPS:
                i += 1
                continue
            j = i
            while j <= a1 and spd[j] >= QUIET_MPS * 0.6:
                j += 1
            travel = float(np.linalg.norm(P[min(j, a1)] - P[i]))
            if travel >= STEP_MIN_M:
                kind = "big" if travel >= BIG_STEP_M else "small"
                if kind == "small":
                    small_n += 1
                    label = f"SMALL STEP {small_n}"
                else:
                    label = "BIG STEP"
                out.append(dict(foot=name, start=int(i), end=int(min(j, a1)), travel_m=round(travel, 3),
                                kind=kind, label=label))
            i = max(j, i + 1)
    out.sort(key=lambda s: s["start"])
    # Relabel small steps in time order, not per foot.
    n = 0
    for s in out:
        if s["kind"] == "small":
            n += 1
            s["label"] = f"SMALL STEP {n}"
    return out


def ready_frame(K, fps, contact, a0):
    """Last quiet stance before the swing, or the start of the window."""
    left, right = _feet(K)
    fps = float(fps) if fps else 30.0
    quiet = (_speed(left, fps) < QUIET_MPS) & (_speed(right, fps) < QUIET_MPS)
    lo = max(a0, contact - READY_LOOKBACK)
    # READY is the last quiet stance before the swing starts, not the last quiet frame before contact
    # (a player who plants at the hit would otherwise be tagged READY on the contact frame).
    first_move = None
    for i in range(lo, contact):
        if not quiet[i]:
            first_move = i
            break
    last = a0
    end = contact if first_move is None else first_move
    for i in range(lo, end):
        if quiet[i]:
            last = i
    return int(last)


def paddle_back_frame(K, hand, ready, contact, forward=None):
    """First frame after ready where the paddle hand has gone back from its ready place."""
    wr = HAND[hand if hand in HAND else "right"]["wr"]
    H = np.asarray(K, float)[:, wr]
    base = H[ready]
    for i in range(ready, contact + 1):
        d = H[i] - base
        if forward is not None:
            back = -float(d @ unit(forward))
        else:
            back = float(np.linalg.norm(d))
        if back >= PADDLE_BACK_M:
            return int(i)
    return None


def bounce_before(contact, bounces):
    """The last bounce strictly before contact, or None."""
    prev = [int(b) for b in (bounces or []) if int(b) < int(contact)]
    return max(prev) if prev else None


def measure(K, fps=30.0, hand="right", contact=None, bounces=None, forward=None, a0=None, a1=None):
    """Timing and footwork for one hit."""
    K = np.asarray(K, float)
    T = len(K)
    fps = float(fps) if fps else 30.0
    contact = int(np.clip(0 if contact is None else contact, 0, T - 1))
    a0 = max(0, contact - 20) if a0 is None else int(a0)
    a1 = min(T - 1, contact + 12) if a1 is None else int(a1)
    ready = ready_frame(K, fps, contact, a0)
    back = paddle_back_frame(K, hand, ready, contact, forward)
    bounce = bounce_before(contact, bounces)
    paddle_before_bounce = None
    paddle_back_vs_bounce_ms = None
    if back is not None and bounce is not None:
        paddle_back_vs_bounce_ms = round((back - bounce) * 1000.0 / fps, 1)
        paddle_before_bounce = bool(back < bounce)
    tags = [dict(frame=ready, label="READY", kind="ready")]
    if bounce is not None:
        tags.append(dict(frame=bounce, label="BOUNCE", kind="bounce"))
    st = steps(K, fps, a0, a1)
    for s in st:
        tags.append(dict(frame=s["start"], label=s["label"], kind="step", foot=s["foot"]))
    return dict(
        ready_frame=ready,
        bounce_frame=bounce,
        paddle_back_frame=back,
        paddle_back_before_bounce=paddle_before_bounce,
        paddle_back_vs_bounce_ms=paddle_back_vs_bounce_ms,
        steps=st,
        tags=tags,
        note="Steps and timing from the 3D feet and paddle hand, one camera. A step toward the lens is the weak case.",
    )


def tag_on(footwork, frame, hold=3):
    """The tag to show on this frame, if any."""
    best = None
    for t in footwork.get("tags") or []:
        d = abs(int(t["frame"]) - int(frame))
        if d <= hold and (best is None or d < best[0]):
            best = (d, t)
    return None if best is None else best[1]
