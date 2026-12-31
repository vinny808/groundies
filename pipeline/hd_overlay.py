"""Dinkcue-style callouts on the HD reel: kicker, title, joint ring, leader, pill.

Labels come from the hit's own measurements. A phrase is drawn only when the
shot table actually holds that reading. Nothing here invents a number.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

W_OUT, H_OUT = 1080, 1920
LIME = (80, 255, 196)          # BGR of the reference lime
LIME_RGB = (196, 255, 80)
WHITE = (247, 248, 251)
INK = (18, 20, 22)
PILL_BG = (236, 255, 210)
PILL_BG_DIM = (245, 246, 248)


def _font_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (
        os.path.join(here, "..", "fonts", "BarlowCondensed-SemiBold.ttf"),
        os.path.join(here, "..", "fonts", "BarlowCondensed-Medium.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(p):
            return p
    return None


def _pil():
    from PIL import Image, ImageDraw, ImageFont
    return Image, ImageDraw, ImageFont


def project_points(pts, cam):
    """Project world points with the camera Blender wrote (y-up world)."""
    pts = np.asarray(pts, float)
    eye = np.asarray(cam["eye"], float)
    target = np.asarray(cam["target"], float)
    W, H = int(cam["W"]), int(cam["H"])
    fov = float(cam.get("fov", 32.0))
    fw = target - eye
    fw = fw / (np.linalg.norm(fw) + 1e-9)
    up_w = np.array([0.0, 1.0, 0.0])
    rt = np.cross(up_w, fw)
    if np.linalg.norm(rt) < 1e-6:
        rt = np.array([1.0, 0.0, 0.0])
    rt = rt / np.linalg.norm(rt)
    up = np.cross(fw, rt)
    d = pts - eye
    z = d @ fw
    fl = (0.5 * H) / np.tan(np.radians(fov) / 2.0)
    u = W / 2.0 + fl * (d @ rt) / np.maximum(z, 1e-4)
    v = H / 2.0 - fl * (d @ up) / np.maximum(z, 1e-4)
    return np.stack([u, v], -1), z


def callout_plan(hit, two_handed=False, contact=None):
    """Pick a kicker, title, joint and pill from real measurements on this hit."""
    hit = hit or {}
    angles = hit.get("angles") or {}
    curves = angles.get("curves") or {}
    # The reel is built around the study scene's hit. A shots.json contact from a
    # later swing must not move the callout off that frame.
    if contact is None:
        contact = angles.get("contact")
    shoulder = None
    if contact is not None and curves.get("shoulder_turn_deg"):
        frames = angles.get("frames") or []
        if contact in frames:
            shoulder = curves["shoulder_turn_deg"][frames.index(contact)]
        elif curves["shoulder_turn_deg"]:
            shoulder = curves["shoulder_turn_deg"][min(len(curves["shoulder_turn_deg"]) - 1, contact)]

    wing = str(hit.get("wing") or "")
    two = two_handed or ("two-handed" in wing)
    zone = hit.get("contact_zone_label") or ""
    zone_ok = hit.get("contact_zone_confidence") == "ok"
    knee = hit.get("knee_label") or ""
    knee_ok = hit.get("knee_confidence") == "ok"

    # Default: contact, the thing this product is for. Pills quote a reading
    # already on the hit. Coaching slogans such as LONGER REACH or STEADIER
    # PADDLE are not measurements, so they are not drawn.
    plan = dict(
        kicker="AT THE BALL",
        title="THE CONTACT",
        joint="wrist",
        pill="CONTACT",
        side="TWO-HANDED" if two else "ONE-HANDED",
        why="contact frame",
        half_speed=True,
    )
    if shoulder is not None and abs(float(shoulder)) >= 25:
        plan.update(kicker="SHOULDERS FIRST", title="THE TURN", joint="shoulder",
                    pill="FULL TURN", why=f"shoulder turn {abs(float(shoulder)):.0f} deg")
    elif zone_ok and zone:
        plan.update(kicker="AT THE BALL", title="THE CONTACT", joint="wrist",
                    pill=zone.upper()[:22], why=zone)
    elif knee_ok and knee:
        plan.update(kicker="FROM THE GROUND", title="THE LOAD", joint="knee",
                    pill=knee.upper()[:22], why=knee)
    if two:
        plan["side"] = "TWO-HANDED"
    return plan


def _draw_round_rect(draw, box, r, fill):
    draw.rounded_rectangle(box, radius=r, fill=fill)


def chrome_layer(plan, W=W_OUT, H=H_OUT):
    """Kicker, title and HALF SPEED as a BGRA stamp, drawn once per reel."""
    Image, ImageDraw, ImageFont = _pil()
    font = _font_path()
    pil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil)
    cx = W // 2
    if font:
        kicker_f = ImageFont.truetype(font, 34)
        title_f = ImageFont.truetype(font, 78)
        note_f = ImageFont.truetype(font, 28)
    else:
        kicker_f = title_f = note_f = ImageFont.load_default()
    kicker = plan.get("kicker", "")
    title = plan.get("title", "")
    if kicker:
        bb = draw.textbbox((0, 0), kicker, font=kicker_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, 48), kicker, font=kicker_f, fill=(*LIME_RGB, 255))
    if title:
        bb = draw.textbbox((0, 0), title, font=title_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, 92), title, font=title_f, fill=(247, 248, 251, 255))
    if plan.get("half_speed"):
        note = "HALF SPEED"
        bb = draw.textbbox((0, 0), note, font=note_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, H - 64), note, font=note_f, fill=(196, 255, 80, 255))
    rgba = np.array(pil)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    return bgra


def stamp_bgra(img, layer):
    """Alpha-composite a BGRA stamp onto a BGR frame, in place."""
    if layer is None:
        return img
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    img[:] = (layer[:, :, :3].astype(np.float32) * a + img.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return img


def draw_chrome(img, plan, panel=None):
    """Kicker + title at the top. panel is (x0, x1) for a side-by-side half."""
    if panel is None and img.shape[0] == H_OUT and img.shape[1] == W_OUT:
        return stamp_bgra(img, chrome_layer(plan, img.shape[1], img.shape[0]))
    Image, ImageDraw, ImageFont = _pil()
    font = _font_path()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    x0, x1 = (0, img.shape[1]) if panel is None else panel
    cx = (x0 + x1) // 2
    if font:
        kicker_f = ImageFont.truetype(font, 34 if panel is None else 26)
        title_f = ImageFont.truetype(font, 78 if panel is None else 48)
    else:
        kicker_f = title_f = ImageFont.load_default()
    kicker = plan.get("kicker", "")
    title = plan.get("title", "")
    if kicker:
        bb = draw.textbbox((0, 0), kicker, font=kicker_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, 48), kicker, font=kicker_f, fill=LIME_RGB)
    if title:
        bb = draw.textbbox((0, 0), title, font=title_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, 92), title, font=title_f, fill=(247, 248, 251))
    if plan.get("half_speed") and panel is None:
        note_f = ImageFont.truetype(font, 28) if font else ImageFont.load_default()
        note = "HALF SPEED"
        bb = draw.textbbox((0, 0), note, font=note_f)
        tw = bb[2] - bb[0]
        draw.text((cx - tw / 2, img.shape[0] - 64), note, font=note_f, fill=(196, 255, 80))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def draw_side_label(img, text, active, panel):
    Image, ImageDraw, ImageFont = _pil()
    font = _font_path()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    x0, x1 = panel
    face = ImageFont.truetype(font, 28) if font else ImageFont.load_default()
    bb = draw.textbbox((0, 0), text, font=face)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    cx = (x0 + x1) // 2
    pad_x, pad_y = 18, 8
    top = 200
    box = [cx - tw / 2 - pad_x, top, cx + tw / 2 + pad_x, top + th + pad_y * 2]
    fill = LIME_RGB if active else (236, 238, 240)
    ink = (18, 20, 22)
    _draw_round_rect(draw, box, 18, fill)
    draw.text((cx - tw / 2, top + pad_y - 2), text, font=face, fill=ink)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def draw_joint_callout(img, uv, pill, active=True):
    """Lime ring, thin leader, pill with a check. uv is the joint in pixels."""
    if uv is None or not np.isfinite(uv).all():
        return img
    x, y = int(round(uv[0])), int(round(uv[1]))
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return img
    color = LIME if active else (220, 220, 220)
    cv2.circle(img, (x, y), 46, color, 3, cv2.LINE_AA)
    cv2.circle(img, (x, y), 52, color, 1, cv2.LINE_AA)
    # Leader down to a pill near the lower third of the figure.
    pill_y = min(h - 80, max(y + 120, int(h * 0.72)))
    pill_x = int(np.clip(x, 90, w - 90))
    cv2.line(img, (x, y + 52), (x, pill_y - 22), color, 2, cv2.LINE_AA)

    label = str(pill)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.72, 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    pad_x, pad_y = 16, 10
    check_w = 22 if active else 0
    x0 = int(pill_x - (tw + check_w) / 2 - pad_x)
    x1 = int(pill_x + (tw + check_w) / 2 + pad_x)
    y0 = int(pill_y - th / 2 - pad_y)
    y1 = int(pill_y + th / 2 + pad_y)
    fill = (80, 255, 196) if active else (240, 238, 236)
    cv2.rectangle(img, (x0 + 12, y0), (x1 - 12, y1), fill, -1, cv2.LINE_AA)
    cv2.circle(img, (x0 + 12, (y0 + y1) // 2), (y1 - y0) // 2, fill, -1, cv2.LINE_AA)
    cv2.circle(img, (x1 - 12, (y0 + y1) // 2), (y1 - y0) // 2, fill, -1, cv2.LINE_AA)
    tx = int(pill_x - (tw + check_w) / 2)
    if active:
        cv2.line(img, (tx, pill_y), (tx + 5, pill_y + 6), (18, 20, 22), 2, cv2.LINE_AA)
        cv2.line(img, (tx + 5, pill_y + 6), (tx + 14, pill_y - 6), (18, 20, 22), 2, cv2.LINE_AA)
        tx += check_w
    cv2.putText(img, label, (tx, pill_y + th // 2), font, scale, (18, 20, 22), thick, cv2.LINE_AA)
    return img


JOINT_INDEX = {
    # MHR70 / SAM 3D Body, same numbering as joints.py and shotlib.py
    "shoulder": 6,     # right shoulder; caller may swap
    "knee": 12,
    "wrist": 41,
    "hip": 10,
    "elbow": 8,
}


def joint_uv(keypoints_world, cam, joint, hand="right"):
    idx = JOINT_INDEX.get(joint, 41)
    if joint == "shoulder":
        idx = 6 if hand != "left" else 5
    elif joint == "knee":
        idx = 12 if hand != "left" else 11
    elif joint == "wrist":
        idx = 41 if hand != "left" else 62
    elif joint == "elbow":
        idx = 8 if hand != "left" else 7
    elif joint == "hip":
        idx = 10 if hand != "left" else 9
    if keypoints_world is None or idx >= len(keypoints_world):
        return None
    uv, z = project_points(keypoints_world[idx][None], cam)
    if z[0] < 0.05:
        return None
    return uv[0]


def apply_single(img, plan, keypoints_world, cam, hand="right", show_callout=True):
    draw_chrome(img, plan)
    if show_callout:
        uv = joint_uv(keypoints_world, cam, plan.get("joint", "wrist"), hand)
        draw_joint_callout(img, uv, plan.get("pill", "CONTACT"), active=True)
    return img


def compose_compare(left, right, plan_l, plan_r, title_plan):
    """Two 540x1920 panels inside 1080x1920, with shared kicker and title."""
    canvas = np.zeros((H_OUT, W_OUT, 3), np.uint8)
    canvas[:] = (12, 12, 14)
    L = cv2.resize(left, (540, 1920), interpolation=cv2.INTER_AREA)
    R = cv2.resize(right, (540, 1920), interpolation=cv2.INTER_AREA)
    canvas[:, :540] = L
    canvas[:, 540:] = R
    canvas[:, 538:542] = (8, 8, 10)
    draw_chrome(canvas, title_plan)
    draw_side_label(canvas, plan_l.get("side", "HIT A"), active=False, panel=(0, 540))
    draw_side_label(canvas, plan_r.get("side", "HIT B"), active=True, panel=(540, 1080))
    return canvas
