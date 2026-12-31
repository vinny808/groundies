"""Per-hit body mechanics from SAM 3D Body joints.

A coach's short list: be stable, move into the ball, meet it in a useful contact
zone. These numbers are read from the 70 body joints already stored in shot.npz,
in a short window around each detected contact frame.

Camera frame matches the rest of the pipeline: x right, y down, z away from the
camera. Distances are metres. See MECHANICS.md for what each field means and
where a single camera is weak.

Usage:
  python pipeline/mechanics.py <clip folder> [real frames per second]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# MHR-70 indices used by SAM 3D Body (sam_3d_body/metadata/mhr70.py).
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 9, 10
L_KNEE, R_KNEE = 11, 12
L_ANKLE, R_ANKLE = 13, 14
L_HEEL, R_HEEL = 17, 20
L_TOES = (15, 16)
R_TOES = (18, 19)
RIGHT_HAND = list(range(21, 41))
LEFT_HAND = list(range(42, 62))
LEFT_FOOT = (13, 15, 16, 17)
RIGHT_FOOT = (14, 18, 19, 20)
LEFT_SOLE = (15, 16, 17)
RIGHT_SOLE = (18, 19, 20)

WINDOW_S = 0.15          # feet / COM look-back before contact
HEAD_HALF_S = 0.10       # head window either side of contact
FEET_SET_MPS = 0.35
HEAD_STILL_M = 0.04
HEAD_STILL_MPS = 0.45
KNEE_BENT_DEG = 15.0     # flexion from straight; 0 = straight leg. 15–30 is a typical athletic bend.
FORWARD_MPS = 0.25
CONTACT_FRONT_M = 0.08
CONTACT_BEHIND_M = -0.05
DEPTH_ALIGN = 0.65       # |axis · camera-z| above this → low confidence


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v, dtype=np.float64)


def _mid(k, a, b):
    return 0.5 * (k[a] + k[b])


def _angle_deg(a, b, c):
    """Interior angle at b, degrees. 180 is a straight line."""
    u, v = _unit(a - b), _unit(c - b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def _smooth(X, k=5):
    if len(X) < 3:
        return X.astype(np.float64)
    pad = k // 2
    ker = np.ones(k) / k
    out = np.empty_like(X, dtype=np.float64)
    for c in range(X.shape[-1]):
        col = X[..., c]
        flat = col.reshape(len(X), -1)
        sm = np.stack([np.convolve(np.pad(flat[:, j], pad, mode="edge"), ker, mode="valid")
                       for j in range(flat.shape[1])], 1)
        out[..., c] = sm.reshape(col.shape)
    return out


def _speed(P, fps):
    if len(P) < 2:
        return np.zeros(len(P))
    v = np.gradient(P, axis=0) * float(fps)
    return np.linalg.norm(v, axis=-1)


def _up_and_ground(K):
    """Ground plane from the feet, up toward the head. Body lean must not tilt this plane."""
    feet = np.concatenate([K[:, i] for i in LEFT_SOLE + RIGHT_SOLE], 0)
    origin = np.median(feet, axis=0)
    centred = feet - origin
    try:
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        up = _unit(vt[-1])
    except np.linalg.LinAlgError:
        up = np.zeros(3)
    ank = 0.5 * (K[:, L_ANKLE] + K[:, R_ANKLE])
    head_up = _unit(np.median(K[:, NOSE] - ank, axis=0))
    if np.linalg.norm(up) < 0.5:
        up = head_up if np.linalg.norm(head_up) > 0.5 else np.array([0.0, -1.0, 0.0])
    elif float(up @ head_up) < 0:
        up = -up
    return up, origin


def _project_ground(P, up, origin):
    P = np.asarray(P, dtype=np.float64)
    rel = P - origin
    return P - np.outer(rel @ up, up) if P.ndim == 2 else P - up * float(rel @ up)


def _ground_basis(up):
    helper = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = _unit(np.cross(up, helper))
    e2 = _unit(np.cross(up, e1))
    return e1, e2


def _to_2d(P, origin, e1, e2):
    rel = np.asarray(P, dtype=np.float64) - origin
    if rel.ndim == 1:
        return np.array([rel @ e1, rel @ e2])
    return np.stack([rel @ e1, rel @ e2], 1)


def _convex_hull(pts):
    pts = np.unique(np.round(np.asarray(pts, dtype=np.float64), 6), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _point_in_hull(p, hull):
    if len(hull) == 0:
        return False, -1.0
    if len(hull) == 1:
        d = float(np.linalg.norm(p - hull[0]))
        return d < 0.04, 0.04 - d
    if len(hull) == 2:
        a, b = hull
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0, 1))
        d = float(np.linalg.norm(p - (a + t * ab)))
        return d < 0.06, 0.06 - d
    # Winding: inside if all edge crosses have the same sign. Margin = min distance to edges, signed.
    signs = []
    dists = []
    n = len(hull)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        cr = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        signs.append(cr)
        el = np.linalg.norm(e) + 1e-12
        dists.append(cr / el)  # left-positive if hull is CCW
    inside = all(s >= -1e-9 for s in signs) or all(s <= 1e-9 for s in signs)
    if all(s >= -1e-9 for s in signs):
        margin = float(min(dists))
    elif all(s <= 1e-9 for s in signs):
        margin = float(-max(dists))
    else:
        # outside: negative distance to closest edge/vertex
        margin = -_dist_to_hull(p, hull)
    return inside, margin


def _dist_to_hull(p, hull):
    n = len(hull)
    best = 1e9
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0, 1))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def _com(k):
    pelvis = _mid(k, L_HIP, R_HIP)
    chest = _mid(k, L_SHOULDER, R_SHOULDER)
    return 0.6 * pelvis + 0.4 * chest


def _foot_center(k, ids):
    return np.mean(k[list(ids)], axis=0)


def _hand_center(k, hand):
    idx = RIGHT_HAND if hand == "right" else LEFT_HAND
    return k[idx].mean(0)


def _forward_from_chest(k, up):
    hip_line = k[R_HIP] - k[L_HIP]
    hip_line = hip_line - up * float(hip_line @ up)
    # Player's right is left hip → right hip. Forward = right × up, then flipped to the chest.
    right = _unit(hip_line)
    fwd = _unit(np.cross(right, up))
    chest = _mid(k, L_SHOULDER, R_SHOULDER)
    nose = k[NOSE]
    if float((nose - chest) @ fwd) < 0:
        fwd = -fwd
    return fwd, right


def _camera_z():
    return np.array([0.0, 0.0, 1.0])


def _depth_heavy(axis):
    axis = _unit(np.asarray(axis, dtype=np.float64))
    return abs(float(axis @ _camera_z())) >= DEPTH_ALIGN


def _view_from_axes(forward, right):
    fz, rz = abs(float(_unit(forward) @ _camera_z())), abs(float(_unit(right) @ _camera_z()))
    if fz >= DEPTH_ALIGN:
        return "front or back"
    if rz >= DEPTH_ALIGN:
        return "side-on"
    return "angled"


def _conf(low):
    return "low" if low else "ok"


def _window(n, fps, seconds):
    return max(1, int(round(seconds * float(fps))))


def _joint_angles(Ks, f, up, hand, k2, hand_share=None):
    """Each knee, side bend, elbow, wrist and forearm rotation at contact (joints.py). Never lets a hit go unmeasured."""
    try:
        import joints
        out = joints.at_contact(Ks, f, up, hand if hand in ("left", "right") else "right", k2, hand_share)
        try:
            out["angles"] = joints.series(Ks, up, hand if hand in ("left", "right") else "right", k2, hand_share, contact=f)
        except Exception as e:
            out["angles_error"] = str(e)[:120]
        return out
    except Exception as e:
        return dict(joint_angles_error=str(e)[:120])


def measure_hit(K, frame, fps=30.0, hand="right", ball_v_after=None, k2=None, focal=None, picture_wh=None, hand_share=None):
    """Measure one hit.

    K: T x 70 x 3 joints in camera space (metres), already including camera translation.
    frame: contact index.
    hand: 'right' or 'left' paddle hand.
    ball_v_after: optional picture velocity of the ball after contact, pixels/frame.
    k2: optional T x 70 x 2 picture joints, used only to align forward with ball travel.
    """
    K = np.asarray(K, dtype=np.float64)
    T = K.shape[0]
    f = int(np.clip(frame, 0, T - 1))
    fps = float(fps) if fps else 30.0
    Ks = _smooth(K)
    up, origin = _up_and_ground(Ks)
    e1, e2 = _ground_basis(up)
    kf = Ks[f]
    fwd, right = _forward_from_chest(kf, up)

    if ball_v_after is not None and k2 is not None and focal:
        # Flip chest-forward if the ball leaves the other way in the picture.
        chest2 = 0.5 * (k2[f, L_SHOULDER] + k2[f, R_SHOULDER])
        # Picture direction of 3D forward: a small step along fwd, projected with a pinhole.
        step = kf[NOSE] + fwd * 0.25
        z0 = max(float(kf[NOSE][2]), 0.2)
        z1 = max(float(step[2]), 0.2)
        W = picture_wh[0] if picture_wh else 0.0
        H = picture_wh[1] if picture_wh else 0.0
        p0 = np.array([focal * kf[NOSE][0] / z0 + W / 2, focal * kf[NOSE][1] / z0 + H / 2])
        p1 = np.array([focal * step[0] / z1 + W / 2, focal * step[1] / z1 + H / 2])
        pic_fwd = p1 - p0
        bv = np.asarray(ball_v_after, dtype=np.float64)
        if np.linalg.norm(pic_fwd) > 1e-6 and np.linalg.norm(bv) > 1e-6:
            if float(pic_fwd @ bv) < 0:
                fwd = -fwd
                right = -right

    n_back = _window(T, fps, WINDOW_S)
    n_head = _window(T, fps, HEAD_HALF_S)
    a = max(0, f - n_back)
    h0, h1 = max(0, f - n_head), min(T - 1, f + n_head)

    # --- stability: feet ---
    feet_ids = LEFT_FOOT + RIGHT_FOOT
    foot_speed = []
    for i in feet_ids:
        sp = _speed(Ks[a:f + 1, i], fps)
        foot_speed.append(float(np.mean(sp)) if len(sp) else 0.0)
    feet_speed = float(np.mean(foot_speed)) if foot_speed else 0.0
    feet_label = "feet set" if feet_speed < FEET_SET_MPS else "feet moving"
    # Foot motion along camera depth is the weak part of this speed.
    foot_disp = Ks[f, list(feet_ids)].mean(0) - Ks[a, list(feet_ids)].mean(0)
    feet_low = _depth_heavy(foot_disp) if np.linalg.norm(foot_disp) > 0.01 else False

    # --- stability: head ---
    pelvis = np.stack([_mid(Ks[i], L_HIP, R_HIP) for i in range(T)])
    head_rel = Ks[:, NOSE] - pelvis
    head_seg = head_rel[h0:h1 + 1]
    head_disp = float(np.linalg.norm(head_seg - head_seg[0], axis=1).max()) if len(head_seg) else 0.0
    head_speed = float(np.mean(_speed(Ks[h0:h1 + 1, NOSE], fps))) if h1 > h0 else 0.0
    head_label = "head still" if head_disp < HEAD_STILL_M and head_speed < HEAD_STILL_MPS else "head moving"
    head_move = Ks[h1, NOSE] - Ks[h0, NOSE]
    head_low = _depth_heavy(head_move) if np.linalg.norm(head_move) > 0.01 else False

    # --- stability: knees ---
    l_int = _angle_deg(kf[L_HIP], kf[L_KNEE], kf[L_ANKLE])
    r_int = _angle_deg(kf[R_HIP], kf[R_KNEE], kf[R_ANKLE])
    l_flex = 180.0 - l_int
    r_flex = 180.0 - r_int
    knee_flex = 0.5 * (l_flex + r_flex)
    knee_label = "knees bent" if knee_flex >= KNEE_BENT_DEG else "knees straight"
    # Knee angle is a 3D joint angle; depth error still moves it, but it is not a pure depth measure.
    knee_low = False

    # --- stability: COM in base of support ---
    com = _com(kf)
    com_g = _project_ground(com, up, origin)
    foot_pts = [_project_ground(kf[i], up, origin) for i in LEFT_FOOT + RIGHT_FOOT]
    hull = _convex_hull([_to_2d(p, origin, e1, e2) for p in foot_pts])
    com2 = _to_2d(com_g, origin, e1, e2)
    inside, margin = _point_in_hull(com2, hull)
    base_label = "COM inside base" if inside else "COM outside base"
    # Base of support uses both ground axes; low if the stance itself lies along depth.
    stance = _foot_center(kf, RIGHT_FOOT) - _foot_center(kf, LEFT_FOOT)
    stance = stance - up * float(stance @ up)
    base_low = False  # hull uses the better of the two ground axes as well
    view = _view_from_axes(fwd, right)

    # --- moving into the ball ---
    com_series = np.stack([_com(Ks[i]) for i in range(T)])
    com_vel = np.gradient(com_series, axis=0) * fps
    com_fwd = float(com_vel[f] @ fwd)
    if com_fwd > FORWARD_MPS:
        move_label = "moving forward"
    elif com_fwd < -FORWARD_MPS:
        move_label = "falling back"
    else:
        move_label = "flat"
    move_low = _depth_heavy(fwd)

    left_c = _project_ground(_foot_center(kf, LEFT_FOOT), up, origin)
    right_c = _project_ground(_foot_center(kf, RIGHT_FOOT), up, origin)
    # Front foot is the one farther toward the target. Weight is measured along that forward axis,
    # even when the feet are square and the left-right line is a different direction.
    if float((left_c - right_c) @ fwd) >= 0:
        front_c, back_c = left_c, right_c
        front_side = "left"
    else:
        front_c, back_c = right_c, left_c
        front_side = "right"
    span = front_c - back_c
    span_fwd = float(span @ fwd)
    if abs(span_fwd) < 0.04:
        # Square stance: still read COM along forward, using a nominal 30 cm base.
        span_fwd = 0.30
        back_f = float((0.5 * (front_c + back_c) - origin) @ fwd) - 0.15
    else:
        back_f = float((back_c - origin) @ fwd)
    share = float(((com_g - origin) @ fwd) - back_f) / span_fwd
    com_prev = _project_ground(_com(Ks[a]), up, origin)
    share_prev = float(((com_prev - origin) @ fwd) - back_f) / span_fwd
    shift = share - share_prev
    if share >= 0.58:
        weight_label = "weight on front foot"
    elif share <= 0.42:
        weight_label = "weight on back foot"
    else:
        weight_label = "weight centered"
    if shift > 0.06:
        weight_label = weight_label + ", shifting forward"
    elif shift < -0.06:
        weight_label = weight_label + ", shifting back"
    weight_low = _depth_heavy(fwd)

    # --- contact zone ---
    contact = _hand_center(kf, hand if hand in ("left", "right") else "right")
    front_hip = kf[L_HIP] if front_side == "left" else kf[R_HIP]
    in_front = float((contact - front_hip) @ fwd)
    if in_front >= CONTACT_FRONT_M:
        zone_label = "in front"
    elif in_front <= CONTACT_BEHIND_M:
        zone_label = "behind"
    else:
        zone_label = "beside"
    torso = _com(kf)
    lateral = float((contact - torso) @ right)
    height = float((contact - origin) @ up)
    knee_h = float((0.5 * (kf[L_KNEE] + kf[R_KNEE]) - origin) @ up)
    waist_h = float((_mid(kf, L_HIP, R_HIP) - origin) @ up)
    shoulder_h = float((_mid(kf, L_SHOULDER, R_SHOULDER) - origin) @ up)
    if height < knee_h:
        height_label = "below knee"
    elif height < waist_h:
        height_label = "knee to waist"
    elif height < shoulder_h:
        height_label = "waist to shoulder"
    else:
        height_label = "above shoulder"
    zone_low = _depth_heavy(fwd)
    lateral_low = _depth_heavy(right)
    height_low = False  # height is mostly camera-y / body-up, the stronger axis

    def cm(x):
        return round(float(x) * 100.0, 1)

    def mps(x):
        return round(float(x), 2)

    out = dict(
        mechanics_window_s=WINDOW_S,
        camera_view=view,
        feet_speed_mps=mps(feet_speed),
        feet_label=feet_label,
        feet_confidence=_conf(feet_low),
        head_speed_mps=mps(head_speed),
        head_displacement_cm=cm(head_disp),
        head_label=head_label,
        head_confidence=_conf(head_low),
        knee_flexion_deg=round(float(knee_flex), 1),
        **_joint_angles(Ks, f, up, hand, k2, hand_share),
        left_knee_flexion_deg=round(float(l_flex), 1),
        right_knee_flexion_deg=round(float(r_flex), 1),
        knee_label=knee_label,
        knee_confidence=_conf(knee_low),
        com_inside_base=bool(inside),
        com_base_margin_cm=cm(margin),
        base_label=base_label,
        base_confidence=_conf(base_low),
        com_forward_mps=mps(com_fwd),
        move_label=move_label,
        move_confidence=_conf(move_low),
        weight_front_share=round(float(share), 2),
        weight_shift=round(float(shift), 2),
        weight_label=weight_label,
        weight_confidence=_conf(weight_low),
        contact_in_front_cm=cm(in_front),
        contact_zone_label=zone_label,
        contact_zone_confidence=_conf(zone_low),
        contact_height_cm=cm(height),
        contact_height_label=height_label,
        contact_height_confidence=_conf(height_low),
        contact_lateral_cm=cm(lateral),
        contact_lateral_confidence=_conf(lateral_low),
        mechanics_note="single-camera 3D; depth toward/away from the camera is the weak axis",
    )
    lows = [k for k, v in out.items() if k.endswith("_confidence") and v == "low"]
    out["mechanics_confidence"] = "low" if lows else "ok"
    out["mechanics_low_confidence"] = lows
    return out


def caption_bits(hit):
    """Short phrases for a content-pack caption. Only metrics marked confident."""
    bits = []
    pairs = (
        ("feet_label", "feet_confidence"),
        ("head_label", "head_confidence"),
        ("knee_label", "knee_confidence"),
        ("base_label", "base_confidence"),
        ("move_label", "move_confidence"),
        ("contact_zone_label", "contact_zone_confidence"),
        ("contact_height_label", "contact_height_confidence"),
    )
    for lab, conf in pairs:
        if hit.get(lab) and hit.get(conf) == "ok":
            bits.append(str(hit[lab]))
    if hit.get("weight_label") and hit.get("weight_confidence") == "ok":
        bits.append(str(hit["weight_label"]))
    return bits


def _load_joints(folder):
    npz = os.path.join(folder, "shot.npz")
    if not os.path.exists(npz):
        npz = os.path.join(folder, "out", "shot.npz")
    Z = np.load(npz)
    K = Z["pred_keypoints_3d"].astype(np.float32)
    if "pred_cam_t" in Z.files:
        K = K + Z["pred_cam_t"].astype(np.float32)[:, :, None, :]
    K2 = Z["pred_keypoints_2d"].astype(np.float32) if "pred_keypoints_2d" in Z.files else None
    focal = float(np.median(Z["focal_length"])) if "focal_length" in Z.files else None
    wh = tuple(int(v) for v in Z["WH"]) if "WH" in Z.files else None
    return K, K2, focal, wh


def attach_to_events(folder, events, fps=30.0, speeds_are_real=False, ball_events=None):
    """Add mechanics fields onto hit rows already built for shots.json."""
    try:
        K, K2, focal, wh = _load_joints(folder)
    except Exception as e:
        for row in events:
            if row.get("event") == "hit":
                row["mechanics_error"] = str(e)[:160]
        return events
    names = ["Blue", "Orange", "Green", "Pink"]
    by_frame = {}
    if ball_events:
        for e in ball_events:
            if e.get("kind") == "hit" or e.get("event") == "hit":
                by_frame[int(e["frame"])] = e
    P = K.shape[0]
    for row in events:
        if row.get("event") != "hit":
            continue
        try:
            p = names.index(row["player"]) if row.get("player") in names else 0
            p = min(p, P - 1)
            src = by_frame.get(int(row["frame"]), {})
            rec = measure_hit(
                K[p], int(row["frame"]), fps=fps or 30.0,
                hand=row.get("hand") or "right",
                ball_v_after=src.get("v_after"),
                k2=None if K2 is None else K2[p],
                focal=focal, picture_wh=wh,
                hand_share=row.get("hand_share"),      # how sure the choice of hand was: a coin toss withholds the arm's angles
            )
            rec["mechanics_fps"] = round(float(fps or 30.0), 2)
            rec["mechanics_speeds_are_real"] = bool(speeds_are_real)
            try:
                import chain, footwork
                bounces = [int(e["frame"]) for e in (ball_events or []) if e.get("kind") == "bounce" or e.get("event") == "bounce"]
                rec["chain"] = chain.measure(K[p], fps=fps or 30.0, hand=row.get("hand") or "right", contact=int(row["frame"]))
                rec["footwork"] = footwork.measure(K[p], fps=fps or 30.0, hand=row.get("hand") or "right",
                                                   contact=int(row["frame"]), bounces=bounces)
            except Exception as e:
                rec["chain_error"] = str(e)[:120]
            row.update(rec)
        except Exception as e:
            row["mechanics_error"] = str(e)[:160]
    return events


def refresh_shots_json(folder, fps=None):
    """Recompute mechanics on an existing shots.json, using a known real frame rate when given."""
    path = os.path.join(folder, "shots.json")
    if not os.path.exists(path):
        return None
    data = json.load(open(path))
    events = data.get("events") or []
    use_fps = float(fps) if fps else 30.0
    attach_to_events(folder, events, fps=use_fps, speeds_are_real=bool(fps))
    data["events"] = events
    json.dump(data, open(path, "w"), indent=1)
    return events


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    fps = float(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = refresh_shots_json(folder, fps)
    print(json.dumps(rows, indent=1))
