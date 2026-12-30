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
