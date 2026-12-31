"""Numbered teaching steps: real video on the left, 3D on the right, dark blue ground.

    python3 breakdown.py OUT.mp4 SCENE_DIR

Uses the same scene as study.py. CPU only. A step is left out when the measurement it needs is missing.
"""
from __future__ import annotations

import os
import subprocess
import sys

import cv2
import numpy as np

import study

W, H = 1280, 720
LEFT = 640
NAVY = (48, 28, 12)          # BGR dark blue
HOLD = 18


STEPS = (
    ("01", "PADDLE BACK BEFORE THE BOUNCE", "Find the paddle as the ball bounces"),
    ("02", "THE UNIT TURN", "Turn the chest with both hands"),
    ("03", "TWO-HANDED GRIP", "Trace each forearm into the grip"),
    ("04", "FOOTWORK AND SPACING", "One big step, then two small steps"),
    ("05", "KINETIC CHAIN", "Each part peaks after the one before"),
    ("06", "CONTACT", "Face, height, and the angles at the hit"),
)


def _blank():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = NAVY
    return img


def _title(img, num, title, sub):
    cv2.putText(img, f"{num}  {title}", (LEFT + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (LEFT + 24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(img, (LEFT, 0), (LEFT, H), (20, 20, 20), 2)


def _left(S, k, tag=None):
    fr = S.frame(k)
    canvas = np.zeros((H, LEFT, 3), np.uint8)
    canvas[:] = NAVY
    if fr is None:
        return canvas
    h, w = fr.shape[:2]
    scale = min(LEFT / w, (H - 40) / h)
    nw, nh = int(w * scale), int(h * scale)
    pic = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = 20 + (H - 40 - nh) // 2, (LEFT - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = pic
    if tag:
        cv2.putText(canvas, tag, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 240), 2, cv2.LINE_AA)
    # Tracking line from the ball to the head, when both are in the picture.
    if S.K2 is not None and S.ball is not None and 0 <= k < len(S.ball) and np.isfinite(S.ball[k, 0]):
        bx = int(S.ball[k, 0] * scale + x0); by = int(S.ball[k, 1] * scale + y0)
        hx = int(S.K2[k, 0, 0] * scale + x0); hy = int(S.K2[k, 0, 1] * scale + y0)
        cv2.line(canvas, (bx, by), (hx, hy), (80, 220, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 6, (60, 220, 80), 2, cv2.LINE_AA)
    # Footwork tags near the feet.
    foot = getattr(S, "foot", None)
    if foot and S.K2 is not None:
        import footwork
        t = footwork.tag_on(foot, k, hold=2)
        if t and t.get("kind") == "step":
            ankle = 14 if t.get("foot") == "right" else 13
            fx = int(S.K2[k, ankle, 0] * scale + x0); fy = int(S.K2[k, ankle, 1] * scale + y0)
            cv2.putText(canvas, t["label"], (fx + 8, fy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 240), 2, cv2.LINE_AA)
        elif t:
            cv2.putText(canvas, t["label"], (16, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 240), 2, cv2.LINE_AA)
    return canvas


def _right(S, k, view_name="Front"):
    view = next((v for v in study.VIEWS if v[0] == view_name), study.VIEWS[1])
    panel = study.panel(S, view, k, hold=(k == S.fh))
    return cv2.resize(panel, (W - LEFT, H), interpolation=cv2.INTER_AREA)


def frames_for(S):
    """(step index, clip frame, hold?) for the teaching reel."""
    out = []
    for si, _st in enumerate(STEPS):
        if si == 2 and not getattr(S, "two_handed", False):
            continue
        for o in range(-(S.fh - S.a0), S.a1 - S.fh + 1):
            k = S.fh + o
            out.append((si, k, False))
            if o == 0:
                out.extend([(si, k, True)] * HOLD)
    return out


def render_frame(S, si, k, hold):
    num, title, sub = STEPS[si]
    img = _blank()
    tag = None
    foot = getattr(S, "foot", None)
    if foot:
        import footwork
        t = footwork.tag_on(foot, k, hold=2)
        if t:
            tag = t["label"]
    left = _left(S, k, tag)
    view = "Grip close-up" if si == 2 else ("Overhead" if si == 4 else "Front")
    right = _right(S, k, view)
    img[:, :LEFT] = left
    img[:, LEFT:] = right
    _title(img, num, title, sub)
    if si == 1 and getattr(S, "angles", None):
        row = None
        try:
            import joints
            row = joints.at_frame(S.angles, k)
        except Exception:
            row = None
        if row and row.get("separation_deg") is not None:
            cv2.putText(img, f"Chest-hip separation  {row['separation_deg']:.0f} deg", (LEFT + 24, H - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 255), 1, cv2.LINE_AA)
    if si == 4 and getattr(S, "chain", None):
        ch = S.chain
        msg = "in order" if ch.get("in_order") else "OUT OF SEQUENCE: " + "; ".join(ch.get("out_of_sequence") or [])
        cv2.putText(img, msg, (LEFT + 24, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (80, 220, 120) if ch.get("in_order") else (60, 60, 230), 1, cv2.LINE_AA)
        gaps = ch.get("gaps_ms") or []
        if gaps:
            bits = [f"{g['after']}->{g['before']} {g['gap_ms']:.0f} ms" for g in gaps[:4]]
            cv2.putText(img, "  ".join(bits), (LEFT + 24, H - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    if hold:
        cv2.putText(img, "CONTACT", (W // 2 - 50, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 200, 255), 2, cv2.LINE_AA)
    return img


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out, scene = argv[0], argv[1]
    S = study.Scene(scene)
    plan = frames_for(S)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", "-g", "6", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for si, k, hold in plan:
        enc.stdin.write(render_frame(S, si, k, hold).tobytes())
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0 or not os.path.exists(out) or os.path.getsize(out) < 1000:
        raise SystemExit("the teaching steps video could not be written")
    print(f"steps {len(plan)} frames")
    return len(plan)


if __name__ == "__main__":
    main()
