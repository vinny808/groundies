"""Joint angles at contact from the body model's 3D keypoints (MHR70 numbering, as in mechanics.py and shotlib.py).

What is measured, and how far to trust it:
  knee bend            0 = straight leg. From hip, knee and ankle: big joints, the most reliable number here.
  side bend            how far the trunk (mid-hips to mid-shoulders) leans to the player's left or right of upright,
                       measured across the hips, so leaning forward does not count. This is a lean from the vertical,
                       not the spine's bend relative to the pelvis. It needs a good "up", and the one it is given (a
                       floor fitted to one player's feet) is often bad: on four real hits it was tilted sideways in the
                       picture by 9, 13, 31 and 50 degrees, which a level camera cannot be. So the sideways tilt is
                       taken out (the camera is assumed level), and when it was over UP_ROLL_MAX_DEG the floor is not
                       believed at all and side bend is withheld.
  elbow bend           0 = straight arm.
  wrist extension      + bent back (knuckles toward the forearm's top), - flexed (palm toward the forearm).
  wrist deviation      + toward the thumb (radial), - toward the little finger (ulnar).
  forearm rotation     + pronated (palm turning down), - supinated (palm turning up), from the neutral "handshake"
                       position. Undefined when the arm is nearly straight, so it is withheld under 25 deg of elbow bend.
The wrist and forearm numbers hang on the hand's pose, which the body model guesses from a hand that is often only a
few dozen pixels across. None of these has been checked against a measured angle. What is withheld, and why:
  - forearm rotation when the hand is under ROUGH_HAND_PX in the picture. On four real swings with hands of 29 to 35
    pixels (706 frames, both arms, an overhead smash and a forehand among them) the model's forearm never left -32 to
    +7 degrees, where a real swing turns through far more: at that size it is the model's resting pose, not a reading.
    Whether it is any better on a bigger hand is not known.
  - wrist and forearm when the hand is behind the body as the camera sees it (hand_hidden): the model is guessing.
  - elbow, wrist and forearm when which hand holds the paddle was close to a coin toss (hand_share between
    HAND_SHARE_UNSURE): the numbers would be the other arm's as often as not.
Wrist extension is kept on a small hand and marked rough: read it as a direction (bent back or not), not to the degree.
Signs were checked in the camera's own space (y down) on made-up arms placed by hand (test_joints.CameraSpace) and on
the real hands' own anatomy (hand_anatomy_ok: fingers curl to the palm side, the thumb sits on the thumb side).
"""
import numpy as np

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
HAND = {"left": dict(wr=62, idx=49, pky=61, mid=53, sh=L_SHOULDER, el=L_ELBOW), "right": dict(wr=41, idx=28, pky=40, mid=32, sh=R_SHOULDER, el=R_ELBOW)}
ROUGH_HAND_PX = 45.0        # the hand's length in picture pixels, below which wrist and forearm numbers are rough
HAND_M = 0.19               # wrist to fingertip, metres
STRAIGHT_ARM_DEG = 25.0
UP_ROLL_MAX_DEG = 10.0      # "up" tilted sideways in the picture by more than this: the floor fit is not believed
UP_PITCH_MAX_DEG = 50.0     # nor when it leans toward or away from the camera by more than this
HAND_SHARE_UNSURE = (0.3, 0.7)   # share of the votes for the right hand between these: which hand is not known
HIDDEN_BEHIND_M = 0.15      # a hand this much farther from the camera than the trunk, and over it in the picture, is hidden


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def bend(a, b, c):
    """Bend at b, 0 = straight line a-b-c."""
    u, w = unit(a - b), unit(c - b)
    return float(180.0 - np.degrees(np.arccos(np.clip(u @ w, -1, 1))))


def side_bend(k, up):
    """Degrees the trunk leans to the player's own right (+) or left (-), measured across the hips."""
    across = k[R_HIP] - k[L_HIP]; across = unit(across - up * (across @ up))          # level line through the hips, toward the player's right
    trunk = 0.5 * (k[L_SHOULDER] + k[R_SHOULDER]) - 0.5 * (k[L_HIP] + k[R_HIP])
    return float(np.degrees(np.arctan2(trunk @ across, trunk @ up)))


def level_up(up):
    """(up with its sideways tilt in the picture removed, the tilt in degrees, whether the floor fit is believable).
    A camera on a tripod or held to film is level to a few degrees, so real "up" has almost no left-right part."""
    up = unit(np.asarray(up, float)); roll = float(np.degrees(np.arcsin(np.clip(up[0], -1, 1))))
    ok = abs(roll) <= UP_ROLL_MAX_DEG and abs(up[1]) >= np.cos(np.radians(UP_PITCH_MAX_DEG))
    return unit(np.array([0.0, up[1], up[2]])), roll, bool(ok)


def hand_hidden(k, q, hand):
    """True when the hand is behind the trunk as the camera sees it: its wrist lies over the trunk in the picture
    (or within a small margin of it; the body is wider than its joints) and is farther from the camera than the trunk.
    k: 70 x 3 in camera space (z away from the camera). q: 70 x 2 picture points."""
    q = np.asarray(q, float); poly = [q[j] for j in (L_SHOULDER, R_SHOULDER, R_HIP, L_HIP)]; p = q[HAND[hand]["wr"]]
    inside = False; near = np.inf
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0, 1); near = min(near, float(np.linalg.norm(p - a - t * (b - a))))
    trunk_px = float(np.linalg.norm(0.5 * (q[L_SHOULDER] + q[R_SHOULDER]) - 0.5 * (q[L_HIP] + q[R_HIP])))
    over = inside or near < 0.15 * trunk_px
    behind = k[HAND[hand]["wr"]][2] - np.mean([k[j][2] for j in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)]) > HIDDEN_BEHIND_M
    return bool(over and behind)


def hand_anatomy_ok(k, hand):
    """A check of this module's left/right and palm/back conventions against the hand itself, using nothing but how
    hands are built: fingers curl toward the palm, never the back of the hand, and the thumb grows from the thumb
    side. Returns (fingers on the palm side, thumb on the thumb side). Both should be True on any real hand that is
    not flat; if they are not, the joint numbering or a sign here is wrong. MHR70 fingers run tip to base in fours:
    thumb, index, middle, ring, little, then the wrist."""
    H = HAND[hand]; side = 1.0 if hand == "right" else -1.0; w0 = H["wr"] - 20        # the thumb's tip
    wr = k[H["wr"]]; h = unit(0.5 * (k[H["idx"]] + k[H["pky"]]) - wr); across = k[H["idx"]] - k[H["pky"]]
    r = unit(across - h * (across @ h)); back = np.cross(h, r) * side
    curl = np.mean([(k[w0 + t] - k[w0 + t + 3]) @ back for t in (4, 8, 12, 16)])   # fingertip minus its knuckle
    return bool(curl < 0), bool((k[w0 + 3] - wr) @ r > 0)


def arm(k, hand):
    """Elbow bend, wrist extension, wrist deviation and forearm rotation of one arm (see the module notes)."""
    H = HAND[hand]; sh, el, wr = k[H["sh"]], k[H["el"]], k[H["wr"]]
    f = unit(wr - el)                                         # along the forearm, toward the hand
    h = unit(0.5 * (k[H["idx"]] + k[H["pky"]]) - wr)          # along the hand
    across = k[H["idx"]] - k[H["pky"]]                        # across the knuckles, toward the thumb side
    r = unit(across - f * (across @ f))                       # the forearm's thumb side
    side = 1.0 if hand == "right" else -1.0
    d = np.cross(f, r) * side                                 # the forearm's top (back-of-hand side). Right arm in the handshake position:
    #                                                           forearm forward, thumb up, back of the hand to the player's right
    out = dict(elbow_bend_deg=round(bend(sh, el, wr), 1),
               wrist_extension_deg=round(float(np.degrees(np.arctan2(h @ d, h @ f))), 1),
               wrist_deviation_deg=round(float(np.degrees(np.arctan2(h @ r, h @ f))), 1))
    u = unit(el - sh)
    if out["elbow_bend_deg"] >= STRAIGHT_ARM_DEG:
        ref = unit(-(u - f * (u @ f)))                        # thumb side in the neutral, "handshake" position
        ang = float(np.degrees(np.arctan2(np.cross(ref, r) @ f, ref @ r)))
        out["forearm_rotation_deg"] = round(-side * ang, 1)
    else:
        out["forearm_rotation_deg"] = None
    return out


def at_contact(K, frame, up, hand="right", k2=None, hand_share=None):
    """The angles at a hit: the middle value of the frames either side of contact, which steadies single-frame jitter.
    K: frames x 70 x 3 in camera space (x right, y down, z away). up: the up direction in the same space.
    k2: frames x 70 x 2 picture points, to judge the hand's size and whether it is hidden.
    hand_share: the share of the votes that put the paddle in the right hand, if known (shots.py)."""
    up, up_roll, floor_ok = level_up(up)
    fr = [i for i in (frame - 1, frame, frame + 1) if 0 <= i < len(K)]
    rows = []
    for i in fr:
        k = K[i].astype(float)
        row = dict(knee_left_deg=bend(k[L_HIP], k[L_KNEE], k[L_ANKLE]), knee_right_deg=bend(k[R_HIP], k[R_KNEE], k[R_ANKLE]), side_bend_deg=side_bend(k, up))
        row.update(arm(k, hand)); rows.append(row)
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = round(float(np.median(vals)), 1) if len(vals) == len(rows) else None
    out["up_sideways_tilt_deg"] = round(up_roll, 1)
    if not floor_ok:
        out["side_bend_deg"] = None
    sb = out["side_bend_deg"]
    out["side_bend"] = "floor too unclear to tell" if sb is None else ("upright" if abs(sb) < 5 else f"{abs(sb):.0f} deg to the {'right' if sb > 0 else 'left'}")
    px = None
    if k2 is not None:
        # How big the hand is in the picture, whichever way it points: a hand is about 0.19 m long, and the picture's
        # scale at the player comes from the body's own segments (the least foreshortened one).
        k = K[frame].astype(float); q = np.asarray(k2[frame], float)
        segs = ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, L_KNEE), (R_HIP, R_KNEE), (L_SHOULDER, R_SHOULDER), (L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE))
        scale = max(float(np.linalg.norm(q[a] - q[b]) / (np.linalg.norm(k[a] - k[b]) + 1e-9)) for a, b in segs)
        px = HAND_M * scale
    out["hand_px"] = None if px is None else round(px, 1)
    rough = bool(px is None or px < ROUGH_HAND_PX); out["wrist_forearm_rough"] = rough; out["arm_hand"] = hand
    unsure = hand_share is not None and not (float(hand_share) < HAND_SHARE_UNSURE[0] or float(hand_share) > HAND_SHARE_UNSURE[1])     # NaN (no paddle outline seen at all) is unsure too
    hidden = k2 is not None and sum(hand_hidden(K[i].astype(float), k2[i], hand) for i in fr) * 2 > len(fr)
    why = "hitting hand not clear" if unsure else ("hand hidden by the body" if hidden else None)
    out["arm_withheld"] = why
    if why:
        for key in ("wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg") + (("elbow_bend_deg",) if unsure else ()):
            out[key] = None
        out["wrist"] = out["forearm"] = why
    else:
        we = out["wrist_extension_deg"]; out["wrist"] = "neutral" if abs(we) < 8 else f"{abs(we):.0f} deg {'extended (bent back)' if we > 0 else 'flexed'}"
        fr_ = out["forearm_rotation_deg"]
        if fr_ is None:
            out["forearm"] = "arm too straight to tell"
        elif rough:
            out["forearm_rotation_deg"] = None; out["forearm"] = "hand too small to tell"
        else:
            out["forearm"] = "neutral" if abs(fr_) < 15 else f"{abs(fr_):.0f} deg {'pronated (palm down)' if fr_ > 0 else 'supinated (palm up)'}"
    lo = max(0, frame - 15); ks = [max(bend(K[i][L_HIP].astype(float), K[i][L_KNEE].astype(float), K[i][L_ANKLE].astype(float)),
                                       bend(K[i][R_HIP].astype(float), K[i][R_KNEE].astype(float), K[i][R_ANKLE].astype(float))) for i in range(lo, min(len(K), frame + 1))]
    if ks:
        out["knee_deepest_deg"] = round(float(max(ks)), 1)          # the deeper knee at its most bent in the half second before contact
    return out


# --- through the whole swing ----------------------------------------------------------------
# The same angles as at_contact, now on every frame from setup to finish. A reading that cannot be
# trusted on a frame is left blank on that frame, the same rule as at contact. Curves are smoothed
# for the eye; the number shown at a marked frame is the smoothed value, still labelled "about".

SERIES_KEYS = (
    "knee_left_deg", "knee_right_deg", "hip_left_deg", "hip_right_deg", "side_bend_deg",
    "elbow_bend_deg", "wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg",
    "shoulder_turn_deg", "hip_turn_deg", "separation_deg",
)
# How much to trust each angle from one camera. Knees and elbows use big joints. Wrist and forearm
# hang on a small hand. Turn around the vertical is weaker when that turn is mostly toward the camera.
CONF_NOTE = {
    "knee_left_deg": "ok", "knee_right_deg": "ok",
    "hip_left_deg": "ok", "hip_right_deg": "ok",
    "elbow_bend_deg": "ok",
    "side_bend_deg": "low",          # needs a trustworthy "up"; withheld when the floor is tilted
    "wrist_extension_deg": "rough",
    "wrist_deviation_deg": "rough",
    "forearm_rotation_deg": "rough",
    "shoulder_turn_deg": "low",
    "hip_turn_deg": "low",
    "separation_deg": "low",         # chest turn minus hip turn: the unit-turn / X-factor reading
}
DEPTH_TURN = 0.65                   # |across · camera-z| above this: the turn is mostly depth, so low confidence
BEFORE_SWING, AFTER_SWING = 20, 12  # frames either side of contact, matching the 3D study window


def hip_bend(k, side):
    """Bend at one hip, 0 = thigh in line with the trunk (a standing player)."""
    sh = L_SHOULDER if side == "left" else R_SHOULDER
    hip = L_HIP if side == "left" else R_HIP
    kn = L_KNEE if side == "left" else R_KNEE
    return bend(k[sh], k[hip], k[kn])


def _across(k, left, right, up):
    v = k[right] - k[left]
    v = v - up * (v @ up)
    return unit(v)


def turn_deg_up(now, setup, up):
    """Signed turn from setup to now, around `up`. + = toward the player's right (the across vector turns that way)."""
    c = float(np.clip(now @ setup, -1, 1))
    s = float(np.cross(setup, now) @ up)
    # Camera space is y-down, so the raw cross-product sign is opposite the player's own right.
    return float(-np.degrees(np.arctan2(s, c)))


def hand_px(K, k2, frame):
    """Hand length in picture pixels, or None."""
    if k2 is None:
        return None
    k = K[frame].astype(float); q = np.asarray(k2[frame], float)
    segs = ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, L_KNEE), (R_HIP, R_KNEE), (L_SHOULDER, R_SHOULDER), (L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE))
    scale = max(float(np.linalg.norm(q[a] - q[b]) / (np.linalg.norm(k[a] - k[b]) + 1e-9)) for a, b in segs)
    return HAND_M * scale


def frame_row(k, up, hand, floor_ok, hide, rough, unsure):
    """Angles on one frame, with the same withholding rules as at_contact. k: 70 x 3 camera space."""
    row = dict(
        knee_left_deg=bend(k[L_HIP], k[L_KNEE], k[L_ANKLE]),
        knee_right_deg=bend(k[R_HIP], k[R_KNEE], k[R_ANKLE]),
        hip_left_deg=hip_bend(k, "left"),
        hip_right_deg=hip_bend(k, "right"),
        side_bend_deg=side_bend(k, up) if floor_ok else None,
    )
    row.update(arm(k, hand))
    if unsure:
        for key in ("wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg", "elbow_bend_deg"):
            row[key] = None
    else:
        if hide:
            row["wrist_extension_deg"] = row["wrist_deviation_deg"] = row["forearm_rotation_deg"] = None
        elif rough:
            row["forearm_rotation_deg"] = None
        if row.get("elbow_bend_deg") is not None and row["elbow_bend_deg"] < STRAIGHT_ARM_DEG:
            row["forearm_rotation_deg"] = None
    return row


def _smooth_series(vals, n=5):
    """Running mean that skips blanks. A blank stays blank. Ends use the frames that exist."""
    vals = list(vals); T = len(vals); out = [None] * T; half = n // 2
    for i in range(T):
        if vals[i] is None:
            continue
        win = [vals[j] for j in range(max(0, i - half), min(T, i + half + 1)) if vals[j] is not None]
        out[i] = round(float(sum(win) / len(win)), 1) if win else None
    return out


def phases(path, contact, a0, a1, forward=None):
    """Setup, backswing top, contact, finish as frame indices.

    path: T x 3 of the paddle tip or the paddle hand.
    Backswing top is the frame before contact where the path is farthest back along -forward
    (or farthest from the contact point, if forward is unknown). Setup is the start of the window
    (or the last nearly-still frame before the backswing). Finish is the end of the window.
    """
    path = np.asarray(path, float); T = len(path)
    contact = int(np.clip(contact, 0, T - 1)); a0 = int(np.clip(a0, 0, contact)); a1 = int(np.clip(a1, contact, T - 1))
    setup, finish = a0, a1
    if contact <= a0:
        return dict(setup=setup, backswing_top=contact, contact=contact, finish=finish)
    sl = slice(a0, contact + 1)
    if forward is not None:
        fw = unit(np.asarray(forward, float)); back = -(path[sl] - path[contact]) @ fw
        top = a0 + int(np.argmax(back))
    else:
        d = np.linalg.norm(path[sl] - path[contact], axis=1)
        top = a0 + int(np.argmax(d))
    # Setup: the last nearly still frame before the backswing, else the start of the window.
    if T > 1:
        spd = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)]
        quiet = 0.012
        for i in range(top, a0 - 1, -1):
            if spd[i] <= quiet:
                setup = i
                break
    return dict(setup=int(setup), backswing_top=int(top), contact=int(contact), finish=int(finish))


def series(K, up, hand="right", k2=None, hand_share=None, contact=None, path=None, forward=None, a0=None, a1=None):
    """Per-frame angles through the swing, smoothed, with phases and a confidence per angle.

    K: T x 70 x 3 camera space. Returns a dict ready for shots.json.
    """
    K = np.asarray(K, float); T = len(K)
    contact = int(np.clip(0 if contact is None else contact, 0, T - 1))
    a0 = max(0, contact - BEFORE_SWING) if a0 is None else int(a0)
    a1 = min(T - 1, contact + AFTER_SWING) if a1 is None else int(a1)
    up_lvl, up_roll, floor_ok = level_up(up)
    unsure = hand_share is not None and not (float(hand_share) < HAND_SHARE_UNSURE[0] or float(hand_share) > HAND_SHARE_UNSURE[1])
    px = hand_px(K, k2, contact)
    rough = bool(px is None or px < ROUGH_HAND_PX)
    hide_n = 0
    if k2 is not None:
        hide_n = sum(hand_hidden(K[i], k2[i], hand) for i in range(a0, a1 + 1))
    hidden_swing = k2 is not None and hide_n * 2 > (a1 - a0 + 1)

    raw = {key: [] for key in SERIES_KEYS}
    sh0 = hip0 = None
    frames = list(range(a0, a1 + 1))
    for i in frames:
        k = K[i]
        hide = bool(k2 is not None and hand_hidden(k, k2[i], hand))
        row = frame_row(k, up_lvl, hand, floor_ok, hide, rough, unsure)
        across_sh = _across(k, L_SHOULDER, R_SHOULDER, up_lvl)
        across_hip = _across(k, L_HIP, R_HIP, up_lvl)
        if sh0 is None:
            sh0, hip0 = across_sh, across_hip
        row["shoulder_turn_deg"] = turn_deg_up(across_sh, sh0, up_lvl)
        row["hip_turn_deg"] = turn_deg_up(across_hip, hip0, up_lvl)
        row["separation_deg"] = round(row["shoulder_turn_deg"] - row["hip_turn_deg"], 1)
        for key in SERIES_KEYS:
            raw[key].append(row.get(key))

    curves = {key: _smooth_series(raw[key]) for key in SERIES_KEYS}
    why = {}
    if not floor_ok:
        why["side_bend_deg"] = "floor too unclear to tell"
    if unsure:
        why["elbow_bend_deg"] = why["wrist_extension_deg"] = why["wrist_deviation_deg"] = why["forearm_rotation_deg"] = "hitting hand not clear"
    elif hidden_swing:
        why["wrist_extension_deg"] = why["wrist_deviation_deg"] = why["forearm_rotation_deg"] = "hand hidden by the body"
    elif rough:
        why["forearm_rotation_deg"] = "hand too small to tell"
        why["wrist_extension_deg"] = "hand small: read the direction, not the degree"
        why["wrist_deviation_deg"] = "hand small: read the direction, not the degree"

    conf = dict(CONF_NOTE)
    if not floor_ok:
        conf["side_bend_deg"] = "withheld"
    if unsure:
        for key in ("elbow_bend_deg", "wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg"):
            conf[key] = "withheld"
    elif hidden_swing:
        for key in ("wrist_extension_deg", "wrist_deviation_deg", "forearm_rotation_deg"):
            conf[key] = "withheld"
    elif rough:
        conf["forearm_rotation_deg"] = "withheld"
        conf["wrist_extension_deg"] = conf["wrist_deviation_deg"] = "rough"
    # Turn: weaker when the shoulder line lies along camera depth (z).
    mid = K[contact]
    sh_across = mid[R_SHOULDER] - mid[L_SHOULDER]
    if abs(unit(sh_across)[2]) > DEPTH_TURN:
        conf["shoulder_turn_deg"] = "low"
        why["shoulder_turn_deg"] = "weaker from this camera angle: the shoulders turn toward or away from the lens"
    hip_across = mid[R_HIP] - mid[L_HIP]
    if abs(unit(hip_across)[2]) > DEPTH_TURN:
        conf["hip_turn_deg"] = "low"
        why["hip_turn_deg"] = "weaker from this camera angle: the hips turn toward or away from the lens"
    if conf.get("shoulder_turn_deg") == "low" or conf.get("hip_turn_deg") == "low":
        conf["separation_deg"] = "low"
        why["separation_deg"] = "weaker from this camera angle: chest and hip turn both use depth"

    ph = phases(path if path is not None else K[:, HAND[hand]["wr"]], contact, a0, a1, forward)
    # A 5-frame mean smears a contact spike (a 50 deg knee read 26). Keep the marked frames on the raw reading.
    for mark in (ph["setup"], ph["backswing_top"], ph["contact"], ph["finish"]):
        if mark in frames:
            i = frames.index(mark)
            for key in SERIES_KEYS:
                if raw[key][i] is not None:
                    curves[key][i] = round(float(raw[key][i]), 1)
    # Pack curves as lists aligned with `frames` (window only), plus the full-clip index of each sample.
    return dict(
        frames=frames,
        setup=ph["setup"], backswing_top=ph["backswing_top"], contact=ph["contact"], finish=ph["finish"],
        curves=curves,
        confidence=conf,
        withheld=why,
        hand=hand,
        hand_px=None if px is None else round(float(px), 1),
        up_sideways_tilt_deg=round(float(up_roll), 1),
        note="Single-camera 3D. Depth toward or away from the lens is the weak axis. Degrees are about, not lab measurements.",
    )


def at_frame(series_dict, frame):
    """The smoothed angles at one clip frame, or None if that frame is outside the window."""
    frames = series_dict.get("frames") or []
    if frame not in frames:
        return None
    i = frames.index(frame)
    out = {}
    for key, curve in (series_dict.get("curves") or {}).items():
        out[key] = curve[i] if i < len(curve) else None
    return out


def compare_series(a, b):
    """Angle differences at contact, and the largest gap through the overlapping swing. a, b: series dicts."""
    out = dict(at_contact={}, peak_gap={})
    fa, fb = a.get("frames") or [], b.get("frames") or []
    ia = fa.index(a["contact"]) if a.get("contact") in fa else None
    ib = fb.index(b["contact"]) if b.get("contact") in fb else None
    for key in SERIES_KEYS:
        ca, cb = (a.get("curves") or {}).get(key) or [], (b.get("curves") or {}).get(key) or []
        va = ca[ia] if ia is not None and ia < len(ca) else None
        vb = cb[ib] if ib is not None and ib < len(cb) else None
        out["at_contact"][key] = None if va is None or vb is None else round(float(va) - float(vb), 1)
        # Align both curves at contact and compare the overlapping offsets.
        gaps = []
        if ia is not None and ib is not None:
            for d in range(-BEFORE_SWING, AFTER_SWING + 1):
                ja, jb = ia + d, ib + d
                if 0 <= ja < len(ca) and 0 <= jb < len(cb) and ca[ja] is not None and cb[jb] is not None:
                    gaps.append(abs(ca[ja] - cb[jb]))
        out["peak_gap"][key] = round(float(max(gaps)), 1) if gaps else None
    return out
