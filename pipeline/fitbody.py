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


def fit_vertices(head, r):
    """The fit body in the pose of one SAM 3D Body result `r`, in the same camera space as r['pred_vertices']
    (before the camera offset is added). head: the model's pose head (model.head_pose). Returns points x 3, float32."""
    import torch
    dev = next(head.parameters()).device
    t = lambda k: torch.as_tensor(np.asarray(r[k], np.float32), device=dev)[None]
    with torch.no_grad():
        g = t("global_rot")
        v = head.mhr_forward(global_trans=g * 0, global_rot=g, body_pose_params=t("body_pose_params"),
                             hand_pose_params=t("hand_pose_params"), scale_params=t("scale_params"),
                             shape_params=torch.as_tensor(fit_shape(), device=dev)[None],
                             expr_params=torch.zeros(1, 72, device=dev))
        v = v[0] if isinstance(v, (tuple, list)) else v
        v = v[0].clone(); v[..., [1, 2]] *= -1               # the model's own change to camera space
    return v.cpu().numpy().astype(np.float32)


# ---- clothes: which part of the body each point belongs to, worked out once on the model's standing pose ----------

LEG_L, LEG_R = (2, 3, 13, 14, 15, 16, 17, 9, 10, 11, 12), (18, 19, 29, 30, 31, 32, 33, 25, 26, 27, 28)
FOOT = (4, 5, 6, 7, 8, 20, 21, 22, 23, 24)
ARM_R_UP, ARM_L_UP = (39, 69, 70, 71, 72, 73), (75, 105, 106, 107, 108, 109)


def garments(rest, skin_joint, joints):
    """How much of each garment covers each point, 0 to 1 with a soft edge: dict(shirt, shorts, shoe, sock, sole).
    rest: points x 3 in the standing pose (y up, metres); skin_joint: each point's main joint; joints: 127 x 3."""
    y = rest[:, 1]; ramp = lambda v, lo, hi: np.clip((v - lo) / (hi - lo), 0, 1)
    j = np.asarray(skin_joint); isin = lambda g: np.isin(j, g)
    leg = isin(LEG_L + LEG_R); foot = isin(FOOT); arm_up = isin(ARM_R_UP + ARM_L_UP)
    arm = ((j >= 39) & (j < 74)) | ((j >= 75) & (j < 110)); head = j >= 110          # 38 and 74 are the collar bones: torso
    hip_y = float(joints[2, 1]); knee_y = float(joints[3, 1]); ank_y = float(joints[4, 1]); sho_y = float(joints[39, 1])
    hem = knee_y + 0.42 * (hip_y - knee_y); waist = hip_y + 0.085
    torso = ~leg & ~foot & ~arm & ~head
    shorts = np.where(leg | torso, ramp(y, hem - 0.006, hem + 0.006) * (1 - ramp(y, waist - 0.006, waist + 0.006)), 0.0)
    # sleeves: how far down the upper arm, 0 at the shoulder to 1 at the elbow
    along = np.zeros(len(rest))
    for sh, el in ((39, 40), (75, 76)):
        a, b = joints[sh], joints[el]; d = (b - a) / (np.linalg.norm(b - a) ** 2)
        m = isin(ARM_R_UP if sh == 39 else ARM_L_UP); along[m] = (rest[m] - a) @ d
    collar = sho_y + 0.035
    shirt = np.where(torso, ramp(y, waist - 0.02, waist - 0.008) * (1 - ramp(y, collar - 0.006, collar + 0.006)), 0.0)
    shirt = np.where(arm_up, 1 - ramp(along, 0.50, 0.54), shirt)
    shirt = np.where(head, 1 - ramp(y, collar - 0.006, collar + 0.006), shirt)
    shoe = np.where(foot | leg, 1 - ramp(y, ank_y - 0.045, ank_y - 0.035), 0.0)
    sock = np.where(leg | foot, (1 - ramp(y, ank_y + 0.07, ank_y + 0.08)) * (1 - shoe), 0.0)
    sole = shoe * (1 - ramp(y, float(rest[:, 1].min()) + 0.022, float(rest[:, 1].min()) + 0.030))
    return dict(shirt=shirt.astype(np.float32), shorts=shorts.astype(np.float32), shoe=shoe.astype(np.float32), sock=sock.astype(np.float32), sole=sole.astype(np.float32))
