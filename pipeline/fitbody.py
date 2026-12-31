"""One standard athletic body for every player: the pose the video gave, on a body that is the same for all.

Why: the studio reel should show a clean, fit model, not a copy of the player's own build, and one body means
one set of clothes fits every clip. SAM 3D Body gives the pose and the bone lengths separately from the body's
build ("shape"), so the build is swapped and everything else kept. Bone lengths stay the player's, so the hands and
feet stay exactly where they were measured: the paddle still sits in the hand and the feet still meet the floor.
"""
import numpy as np

# The body model's build settings. Setting 0 runs heavy (+) to lean (-); setting 1 runs narrow (+) to broad (-).
# Chosen by eye from a sheet of the model's own builds: lean and athletic, neither bulky nor thin.
FIT_SHAPE = {0: -1.5, 1: -0.4}
N_SHAPE = 45


def fit_shape(n=N_SHAPE):
    s = np.zeros(n, np.float32)
    for k, v in FIT_SHAPE.items():
        s[k] = v
    return s


# A hand closed round a paddle handle, in the body model's own hand settings (54 numbers for one hand; the same
# numbers close the other hand as its mirror image). Found by search on the model itself: from the open hand, the
# settings were moved until the four fingertips lay 3.5 to 4 cm from the middle of the palm and the thumb closed
# over the index finger, which is a fist round a 3 cm handle. At the size hands have in most video the model gives
# both hands much the same half-open pose whether or not they hold anything, so the handle passed through an open
# palm. This is drawing, not measuring: it is used only in the studio reel, only on a hand the paddle's outline
# reaches, and no reading (wrist, forearm) is taken from it.
GRIP = np.array([-0.3438, 0.5829, -0.6091, 0.0198, -0.0581, -0.3398, 0.6355, -0.4639, 0.4269, -0.1438, -0.5849, 0.5831, -0.1045, -0.0005, 0.0, -0.0471, 0.6476, -0.6892, 0.4067, -0.1201, -0.7199, 0.6401, 0.2259, -0.1295, -0.0501, 0.2383, 0.7103, -0.6793, 0.4178, -0.1712, -0.6244, 0.4578, 0.6181, -0.2743, -0.1911, 0.4374, 0.6512, -0.5116, 0.3699, -0.1256, -0.3679, 0.0189, 0.1195, -0.0348, -0.0405, 0.1271, -0.0882, -0.011, 0.0031, 0.0058, 0.1093, -0.175, 0.0844, 0.0033], np.float32)
GRIP_SHARE = 0.85            # how far towards the grip the holding hand is moved; the rest stays the model's own


def with_grip(hand_pose, left=False, right=False, share=GRIP_SHARE):
    """hand_pose: the model's 108 hand settings (left hand's 54, then the right's). The holding hand(s) moved to the grip."""
    h = np.array(hand_pose, np.float32).copy()
    if left:
        h[:54] = (1 - share) * h[:54] + share * GRIP
    if right:
        h[54:] = (1 - share) * h[54:] + share * GRIP
    return h


def fit_vertices(head, r, left=False, right=False):
    """The fit body in the pose of one SAM 3D Body result `r`, in the same camera space as r['pred_vertices']
    (before the camera offset is added). head: the model's pose head (model.head_pose). left/right: which hands
    hold the paddle on this frame (see with_grip). Returns points x 3, float32."""
    import torch
    dev = next(head.parameters()).device
    t = lambda k: torch.as_tensor(np.asarray(r[k], np.float32), device=dev)[None]
    with torch.no_grad():
        g = t("global_rot")
        v = head.mhr_forward(global_trans=g * 0, global_rot=g, body_pose_params=t("body_pose_params"),
                             hand_pose_params=torch.as_tensor(with_grip(r["hand_pose_params"], left, right), device=dev)[None], scale_params=t("scale_params"),
                             shape_params=torch.as_tensor(fit_shape(), device=dev)[None],
                             expr_params=torch.zeros(1, 72, device=dev))
        v = v[0] if isinstance(v, (tuple, list)) else v
        v = v[0].clone(); v[..., [1, 2]] *= -1               # the model's own change to camera space
    return v.cpu().numpy().astype(np.float32)


POSE_KEYS = ("global_rot", "body_pose_params", "hand_pose_params", "scale_params")     # what fit_vertices needs from a result


# ---- clothes: which part of the body each point belongs to, worked out once on the model's standing pose ----------

LEG_L, LEG_R = (2, 3, 13, 14, 15, 16, 17, 9, 10, 11, 12), (18, 19, 29, 30, 31, 32, 33, 25, 26, 27, 28)
FOOT = (4, 5, 6, 7, 8, 20, 21, 22, 23, 24)
ARM_R_UP, ARM_L_UP = (39, 69, 70, 71, 72, 73), (75, 105, 106, 107, 108, 109)


EDGE = 0.04                                                  # half the width of a garment's edge ramp, metres


def garments(rest, skin_joint, joints):
    """How much of each garment covers each point, 0 to 1: dict(shirt, shorts, shoe, sock, sole). The edge of a garment
    is where its value crosses one half. Each value climbs through that edge in a straight ramp EDGE either side, far
    wider than the body's triangles, so the crossing drawn inside a triangle is a clean line; a narrow ramp left every
    point at 0 or 1 and the hems followed the triangles' zigzag. The renderer sharpens the ramp back to a crisp edge.
    rest: points x 3 in the standing pose (y up, metres); skin_joint: each point's main joint; joints: 127 x 3."""
    y = rest[:, 1]; ramp = lambda v, at, half=EDGE: np.clip((v - at) / (2 * half) + 0.5, 0, 1)
    j = np.asarray(skin_joint); isin = lambda g: np.isin(j, g)
    leg = isin(LEG_L + LEG_R); foot = isin(FOOT); arm_up = isin(ARM_R_UP + ARM_L_UP)
    arm = ((j >= 39) & (j < 74)) | ((j >= 75) & (j < 110)); head = j >= 110          # 38 and 74 are the collar bones: torso
    hip_y = float(joints[2, 1]); knee_y = float(joints[3, 1]); ank_y = float(joints[4, 1]); sho_y = float(joints[39, 1])
    hem = knee_y + 0.42 * (hip_y - knee_y); waist = hip_y + 0.085
    torso = ~leg & ~foot & ~arm & ~head
    shorts = np.where(leg | torso, np.minimum(ramp(y, hem), 1 - ramp(y, waist)), 0.0)
    # sleeves: how far down the upper arm, 0 at the shoulder to 1 at the elbow
    along = np.zeros(len(rest)); arm_len = 1.0
    for sh, el in ((39, 40), (75, 76)):
        a, b = joints[sh], joints[el]; arm_len = float(np.linalg.norm(b - a)); d = (b - a) / arm_len ** 2
        m = isin(ARM_R_UP if sh == 39 else ARM_L_UP); along[m] = (rest[m] - a) @ d
    # a round neck: bare inside a ball about the base of the neck (a level cut left the tops of the shoulders bare)
    neck = np.array([0.0, sho_y + 0.045, float(joints[37, 2]) + 0.03]); collar = ramp(np.linalg.norm(rest - neck, axis=1), 0.105)
    shirt = np.where(torso | leg | head, np.minimum(ramp(y, waist - 0.014), collar), 0.0)
    shirt = np.where(head, np.minimum(shirt, 1 - ramp(y, sho_y + 0.05, 0.02)), shirt)               # the head and the neck above the collar stay bare
    shirt = np.where(arm_up, np.minimum(1 - ramp(along, 0.52, EDGE / arm_len), collar), shirt)
    shoe = np.where(foot | leg, 1 - ramp(y, ank_y - 0.04, 0.02), 0.0)
    sock = np.where(leg | foot, 1 - ramp(y, ank_y + 0.03, 0.02), 0.0)         # a short sock showing above the shoe
    sole = np.where(foot, 1 - ramp(y, float(rest[:, 1].min()) + 0.012, 0.012), 0.0)
    return dict(shirt=shirt.astype(np.float32), shorts=shorts.astype(np.float32), shoe=shoe.astype(np.float32), sock=sock.astype(np.float32), sole=sole.astype(np.float32))


SOLE = 0.020                                                 # how far a shoe's sole stands below the bare foot, metres


def _hull(P):
    """Convex outline of 2D points, anticlockwise (Andrew's chain)."""
    P = sorted(map(tuple, np.round(P, 6))); cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cr(hi[-2], hi[-1], p) <= 0: hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1], float)


def _reach(H, c, d):
    """How far from c, along unit direction d, the convex outline H is."""
    a, b = H, np.roll(H, -1, 0); e = b - a; den = d[0] * e[:, 1] - d[1] * e[:, 0]; ok = np.abs(den) > 1e-12
    t = np.where(ok, ((a[:, 0] - c[0]) * e[:, 1] - (a[:, 1] - c[1]) * e[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, ((a[:, 0] - c[0]) * d[1] - (a[:, 1] - c[1]) * d[0]) / np.where(ok, den, 1), -1)
    t = t[(t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)]
    return float(t.min()) if len(t) else 0.0


def shoe_last(rest, faces, skin_joint, shoe):
    """A shoe for each foot, shaped once on the standing pose. Slice by slice from heel to toe, each point of the foot
    is pushed out to the convex outline of the foot at that slice (so the toes become one toe box and the arch is
    filled), plus the thickness of the upper; the underside is set down flat by SOLE as the sole. The renderer moves
    each shoe as one stiff piece with its foot.
    Returns dict(shoe_idx: the points of both shoes; shoe_last: where they sit in the standing pose; shoe_rest: where
    the bare foot's own points are; shoe_side: 0 or 1; shoe_grip: the points (heel and midfoot, not the toes) the
    renderer lines the shoe up with; shoe_sole: how much of each point is sole, as garments() gives the others)."""
    idx = np.where(shoe > 0.02)[0]; pos = {int(v): k for k, v in enumerate(idx)}; nb = [set() for _ in idx]
    for a, b, c in faces[np.isin(faces, idx).all(1)]:
        a, b, c = pos[int(a)], pos[int(b)], pos[int(c)]; nb[a] |= {b, c}; nb[b] |= {a, c}; nb[c] |= {a, b}
    rows = [sorted(n) or [k] for k, n in enumerate(nb)]
    P0 = rest[idx].astype(np.float64); side = (P0[:, 0] < 0).astype(np.uint8); w = np.clip((shoe[idx] - 0.15) / 0.5, 0, 1)   # the collar stays on the ankle
    j = np.asarray(skin_joint)[idx]; out = P0.copy(); sole = np.zeros(len(idx)); UPPER, SLICE = 0.006, 0.012
    for s in (0, 1):
        m = np.where(side == s)[0]; B = P0[m]; Q = B.copy(); y0 = B[:, 1].min(); z0, z1 = B[:, 2].min(), B[:, 2].max()
        low = B[B[:, 1] < y0 + 0.06]                            # the foot proper, not the ankle above it
        for k in range(len(B)):
            near = low[np.abs(low[:, 2] - B[k, 2]) < SLICE][:, :2]
            if len(near) < 6 or B[k, 1] > y0 + 0.075:
                continue
            H = _hull(np.r_[near, [[near[:, 0].min(), y0], [near[:, 0].max(), y0]]]); c = np.array([H[:, 0].mean(), y0 + 0.5 * (H[:, 1].max() - y0)])
            d = B[k, :2] - c; r = float(np.linalg.norm(d))
            if r < 1e-6:
                continue
            Q[k, :2] = c + d / r * max(r, _reach(H, c, d / r) + UPPER)
        Q[:, 2] = np.where(B[:, 2] > z1 - 0.03, B[:, 2] + UPPER * np.clip((B[:, 2] - (z1 - 0.03)) / 0.03, 0, 1), Q[:, 2])
        Q[:, 2] = np.where(B[:, 2] < z0 + 0.03, B[:, 2] - UPPER * np.clip((z0 + 0.03 - B[:, 2]) / 0.03, 0, 1), Q[:, 2])
        loc = {int(v): k for k, v in enumerate(m)}; nbr = [[loc[q] for q in rows[v] if q in loc] or [k] for k, v in enumerate(m)]
        for _ in range(6):                                      # take the kinks out
            Q = 0.5 * Q + 0.5 * np.stack([Q[r].mean(0) for r in nbr])
        h = Q[:, 1] - Q[:, 1].min(); band = 0.012               # the underside: set down flat as the sole, its wall upright
        Q[:, 1] = np.where(h < band, y0 - SOLE + h / band * (SOLE + band), y0 + h)
        sole[m] = np.clip(0.5 - (Q[:, 1] - (y0 + 0.003)) / 0.012, 0, 1)
        mix = w[m][:, None]; out[m] = B * (1 - mix) + Q * mix
    grip = np.isin(j, (6, 7, 22, 23))
    return dict(shoe_idx=idx.astype(np.int32), shoe_last=out.astype(np.float32), shoe_rest=P0.astype(np.float32), shoe_side=side, shoe_grip=grip, shoe_sole=sole.astype(np.float32))


def build_file(probe, out):
    """Write fit_garments.npz from a probe of the body model's standing pose (its template: no person in it)."""
    z = np.load(probe); n = len(z["v0"]); best = np.zeros(n); j = np.zeros(n, int)
    for v, s, w in zip(z["vert_indices_flattened"], z["skin_indices_flattened"], z["skin_weights_flattened"]):
        if w > best[v]:
            best[v] = w; j[v] = s
    G = garments(z["v0"], j, z["jc0"]); S = shoe_last(z["v0"], z["faces"].astype(np.int64), j, G["shoe"])
    G["sole"] = np.zeros(n, np.float32); G["sole"][S["shoe_idx"]] = S.pop("shoe_sole")
    np.savez_compressed(out, joint=j.astype(np.uint8), **{k: np.round(v * 255).astype(np.uint8) for k, v in G.items()}, **S)


if __name__ == "__main__":
    import sys
    build_file(sys.argv[1], sys.argv[2])
