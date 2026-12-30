"""Joint angles at contact from the body model's 3D keypoints (MHR70 numbering, as in mechanics.py and shotlib.py).

What is measured, and how far to trust it:
  knee bend            0 = straight leg. From hip, knee and ankle: big joints, the most reliable number here.
  side bend            how far the trunk (mid-hips to mid-shoulders) leans to the player's left or right of upright,
                       measured across the hips, so leaning forward does not count. Needs a good "up".
  elbow bend           0 = straight arm.
  wrist extension      + bent back (knuckles toward the forearm's top), - flexed (palm toward the forearm).
  wrist deviation      + toward the thumb (radial), - toward the little finger (ulnar).
  forearm rotation     + pronated (palm turning down), - supinated (palm turning up), from the neutral "handshake"
                       position. Undefined when the arm is nearly straight, so it is withheld under 25 deg of elbow bend.
The wrist and forearm numbers hang on the hand's pose, which the body model guesses from a hand that is often only a
few dozen pixels across. They are marked "rough" when the hand is under ROUGH_HAND_PX in the picture and should be read
as a direction (bent back or not, palm up or down), not to the degree. None of these has been checked against a
measured angle.
"""
import numpy as np

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
HAND = {"left": dict(wr=62, idx=49, pky=61, mid=53, sh=L_SHOULDER, el=L_ELBOW), "right": dict(wr=41, idx=28, pky=40, mid=32, sh=R_SHOULDER, el=R_ELBOW)}
ROUGH_HAND_PX = 45.0        # the hand's length in picture pixels, below which wrist and forearm numbers are rough
HAND_M = 0.19               # wrist to fingertip, metres
STRAIGHT_ARM_DEG = 25.0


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


def at_contact(K, frame, up, hand="right", k2=None):
    """The angles at a hit: the middle value of the frames either side of contact, which steadies single-frame jitter.
    K: frames x 70 x 3. up: the up direction in the same space. k2: frames x 70 x 2 picture points, to judge hand size."""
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
    sb = out["side_bend_deg"]; out["side_bend"] = "upright" if abs(sb) < 4 else f"{abs(sb):.0f} deg to the {'right' if sb > 0 else 'left'}"
    we = out["wrist_extension_deg"]; out["wrist"] = "neutral" if abs(we) < 8 else f"{abs(we):.0f} deg {'extended (bent back)' if we > 0 else 'flexed'}"
    fr_ = out["forearm_rotation_deg"]
    out["forearm"] = "arm too straight to tell" if fr_ is None else ("neutral" if abs(fr_) < 15 else f"{abs(fr_):.0f} deg {'pronated (palm down)' if fr_ > 0 else 'supinated (palm up)'}")
    px = None
    if k2 is not None:
        # How big the hand is in the picture, whichever way it points: a hand is about 0.19 m long, and the picture's
        # scale at the player comes from the body's own segments (the least foreshortened one).
        k = K[frame].astype(float); q = np.asarray(k2[frame], float)
        segs = ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, L_KNEE), (R_HIP, R_KNEE), (L_SHOULDER, R_SHOULDER), (L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE))
        scale = max(float(np.linalg.norm(q[a] - q[b]) / (np.linalg.norm(k[a] - k[b]) + 1e-9)) for a, b in segs)
        px = HAND_M * scale
    out["hand_px"] = None if px is None else round(px, 1)
    out["wrist_forearm_rough"] = bool(px is None or px < ROUGH_HAND_PX)
    lo = max(0, frame - 15); ks = [max(bend(K[i][L_HIP].astype(float), K[i][L_KNEE].astype(float), K[i][L_ANKLE].astype(float)),
                                       bend(K[i][R_HIP].astype(float), K[i][R_KNEE].astype(float), K[i][R_ANKLE].astype(float))) for i in range(lo, min(len(K), frame + 1))]
    if ks:
        out["knee_deepest_deg"] = round(float(max(ks)), 1)          # the deeper knee at its most bent in the half second before contact
    return out
