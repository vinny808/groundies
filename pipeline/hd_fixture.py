"""Made-up body, paddle and ball for HD tests and for sample stills when SAM 3D Body cannot run.

The production reel reads shot.npz from the Modal GPU. This fixture is a stand-in
mesh with the same arrays (vertices, faces, 70 keypoints) so the renderer, the
smoother and the overlays can be checked without footage or weights.

The mesh is a simple human: egg head, neck, tapered torso, short-sleeve shirt,
shorts, calves and sneakers. It is still not a SAM 3D Body mesh.
"""
from __future__ import annotations

import os

import numpy as np

# MHR70 indices used elsewhere in the pipeline.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_HIP, R_HIP = 9, 10
L_KNEE, R_KNEE = 11, 12
L_ANKLE, R_ANKLE = 13, 14
R_WRIST, L_WRIST = 41, 62


def _uv_sphere(centre, radii, n=10):
    V = [[0.0, 1.0, 0.0]]
    F = []
    for i in range(1, n):
        for j in range(2 * n):
            a, b = np.pi * i / n, np.pi * j / n
            V.append([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)])
    V.append([0.0, -1.0, 0.0])
    bot = len(V) - 1
    ring = lambda i, j: 1 + (i - 1) * 2 * n + (j % (2 * n))
    for j in range(2 * n):
        F.append([0, ring(1, j), ring(1, j + 1)])
        F.append([bot, ring(n - 1, j + 1), ring(n - 1, j)])
        for i in range(1, n - 1):
            F.append([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)])
            F.append([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)])
    V = np.asarray(V, float) * np.asarray(radii, float) + np.asarray(centre, float)
    return V, np.asarray(F, np.int32)


def _capsule(a, b, r, n=10, r2=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r2 = r if r2 is None else r2
    axis = b - a
    length = float(np.linalg.norm(axis)) + 1e-9
    z = axis / length
    tmp = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(z, tmp); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    V = []
    F = []
    rings = 5
    for i in range(rings + 1):
        t = i / rings
        c = a + axis * t
        rr = (1 - t) * r + t * r2
        for j in range(n):
            ang = 2 * np.pi * j / n
            V.append(c + rr * (np.cos(ang) * x + np.sin(ang) * y))
    for i in range(rings):
        for j in range(n):
            p = i * n + j
            q = i * n + (j + 1) % n
            F.append([p, p + n, q + n])
            F.append([p, q + n, q])
    base = len(V)
    Va, Fa = _uv_sphere(a, [r, r, r], n=7)
    Vb, Fb = _uv_sphere(b, [r2, r2, r2], n=7)
    V = np.vstack([np.asarray(V), Va, Vb])
    F = np.vstack([np.asarray(F, np.int32), Fa + base, Fb + base + len(Va)])
    return V, F.astype(np.int32)


def rest_keypoints():
    """A standing figure, camera space: x right, y down, z away. Metres."""
    K = np.zeros((70, 3), np.float32)
    K[NOSE] = [0.00, -1.62, 3.90]
    K[L_SHOULDER] = [0.19, -1.42, 4.00]
    K[R_SHOULDER] = [-0.19, -1.42, 4.00]
    K[L_ELBOW] = [0.27, -1.14, 4.02]
    K[R_ELBOW] = [-0.27, -1.14, 4.02]
    K[L_WRIST] = [0.29, -0.88, 4.04]
    K[R_WRIST] = [-0.29, -0.88, 4.04]
    K[L_HIP] = [0.10, -0.92, 4.00]
    K[R_HIP] = [-0.10, -0.92, 4.00]
    K[L_KNEE] = [0.11, -0.50, 4.02]
    K[R_KNEE] = [-0.11, -0.50, 4.02]
    K[L_ANKLE] = [0.11, -0.08, 4.04]
    K[R_ANKLE] = [-0.11, -0.08, 4.04]
    for i in range(70):
        if np.allclose(K[i], 0):
            K[i] = K[NOSE] + [0.0, 0.02 * (i % 5), 0.0]
    for i, off in enumerate(range(25, 42)):
        K[off] = K[R_WRIST] + [0.015 * ((i % 4) - 1.5), 0.025 + 0.008 * (i % 3), 0.015]
    for i, off in enumerate(range(46, 63)):
        K[off] = K[L_WRIST] + [0.015 * ((i % 4) - 1.5), 0.025 + 0.008 * (i % 3), 0.015]
    return K


def pose_swing(t, T, two_handed=False):
    """t in 0..1. Athletic forehand facing the camera (smaller z). Contact near 0.55."""
    phase = float(t)
    K = rest_keypoints()
    load = np.clip(phase / 0.35, 0, 1)
    swing = np.clip((phase - 0.35) / 0.30, 0, 1)
    finish = np.clip((phase - 0.65) / 0.35, 0, 1)
    bend = 0.12 + 0.06 * np.sin(np.pi * min(phase / 0.75, 1.0))
    K[L_KNEE] += [0.04, bend, -0.04]
    K[R_KNEE] += [-0.03, bend * 0.85, -0.02]
    K[L_HIP, 1] += bend * 0.35
    K[R_HIP, 1] += bend * 0.35
    K[L_ANKLE, 0] += 0.04
    K[R_ANKLE, 0] -= 0.03
    back = np.array([-0.22, 0.04, 0.10]) * load * (1.0 - swing)
    through = np.array([0.38, -0.06, -0.22]) * swing
    follow = np.array([0.08, -0.10, 0.02]) * finish
    delta = back + through + follow
    base_el = np.array([-0.34, -1.18, 3.78], np.float32)
    base_wr = np.array([-0.28, -0.98, 3.58], np.float32)
    K[R_ELBOW] = base_el + delta * 0.55
    K[R_WRIST] = base_wr + delta
    for off in range(25, 42):
        K[off] = K[R_WRIST] + (rest_keypoints()[off] - rest_keypoints()[R_WRIST])
    K[L_ELBOW] = [0.30, -1.16, 3.82]
    K[L_WRIST] = [0.26, -0.98, 3.68]
    if two_handed:
        K[L_ELBOW] = K[R_ELBOW] + [0.16, 0.02, 0.02]
        K[L_WRIST] = K[R_WRIST] + [0.10, 0.01, 0.02]
        for off in range(46, 63):
            K[off] = K[L_WRIST] + (rest_keypoints()[off] - rest_keypoints()[L_WRIST])
    else:
        for off in range(46, 63):
            K[off] = K[L_WRIST] + (rest_keypoints()[off] - rest_keypoints()[L_WRIST])
    K[R_SHOULDER, 2] -= 0.05 * swing
    K[L_SHOULDER, 2] += 0.04 * swing
    K[NOSE, 2] = 3.88 - 0.02 * swing
    # Slight hip turn with the swing.
    K[R_HIP, 2] -= 0.02 * swing
    K[L_HIP, 2] += 0.02 * swing
    return K.astype(np.float32)


def mesh_from_keypoints(K):
    """A human-shaped mannequin driven by the keypoints. Pose is the keypoints' pose."""
    parts_v, parts_f = [], []

    def add(V, F):
        off = sum(len(v) for v in parts_v)
        parts_v.append(V)
        parts_f.append(F + off)

    chest = 0.5 * (K[L_SHOULDER] + K[R_SHOULDER])
    pelvis = 0.5 * (K[L_HIP] + K[R_HIP])
    neck = chest + [0.0, -0.08, -0.01]
    head_c = K[NOSE] + [0.0, -0.07, -0.01]
    # Egg head, slightly taller than wide, no face.
    add(*_uv_sphere(head_c, [0.095, 0.118, 0.100], n=14))
    add(*_capsule(neck, chest + [0.0, 0.02, 0.0], 0.045, n=10))
    # Torso: chest wider than waist. y is down, so chest -> pelvis.
    add(*_capsule(chest + [0.0, 0.03, 0.0], pelvis + [0.0, -0.02, 0.0], 0.145, n=14, r2=0.118))
    # Shirt shell, a little larger, with a hem at the hip.
    add(*_capsule(chest + [0.0, 0.01, 0.0], pelvis + [0.0, 0.04, 0.0], 0.158, n=14, r2=0.132))
    add(*_capsule(K[L_SHOULDER], K[R_SHOULDER], 0.062, n=10))
    # Shorts: pelvis to mid-thigh.
    mid_l = 0.55 * K[L_HIP] + 0.45 * K[L_KNEE]
    mid_r = 0.55 * K[R_HIP] + 0.45 * K[R_KNEE]
    add(*_capsule(pelvis + [0.0, 0.01, 0.0], 0.5 * (mid_l + mid_r), 0.148, n=12, r2=0.130))
    add(*_capsule(K[L_HIP], mid_l, 0.078, n=10, r2=0.068))
    add(*_capsule(K[R_HIP], mid_r, 0.078, n=10, r2=0.068))
    # Short sleeves.
    sleeve_l = K[L_SHOULDER] + 0.45 * (K[L_ELBOW] - K[L_SHOULDER])
    sleeve_r = K[R_SHOULDER] + 0.45 * (K[R_ELBOW] - K[R_SHOULDER])
    add(*_capsule(K[L_SHOULDER], sleeve_l, 0.058, n=10, r2=0.050))
    add(*_capsule(K[R_SHOULDER], sleeve_r, 0.058, n=10, r2=0.050))
    # Bare upper/forearm.
    add(*_capsule(sleeve_l, K[L_ELBOW], 0.042, n=9, r2=0.038))
    add(*_capsule(K[L_ELBOW], K[L_WRIST], 0.036, n=9, r2=0.030))
    add(*_capsule(sleeve_r, K[R_ELBOW], 0.042, n=9, r2=0.038))
    add(*_capsule(K[R_ELBOW], K[R_WRIST], 0.036, n=9, r2=0.030))
    # Bare thighs below the shorts, then calves.
    add(*_capsule(mid_l, K[L_KNEE], 0.062, n=9, r2=0.052))
    add(*_capsule(K[L_KNEE], K[L_ANKLE], 0.048, n=9, r2=0.038))
    add(*_capsule(mid_r, K[R_KNEE], 0.062, n=9, r2=0.052))
    add(*_capsule(K[R_KNEE], K[R_ANKLE], 0.048, n=9, r2=0.038))
    # Hands.
    add(*_uv_sphere(K[L_WRIST] + [0.0, 0.03, -0.01], [0.038, 0.048, 0.028], n=8))
    add(*_uv_sphere(K[R_WRIST] + [0.0, 0.03, -0.01], [0.038, 0.048, 0.028], n=8))
    # Sneakers: elongated, sitting on the floor, with a thicker sole.
    for ank, sign in ((K[L_ANKLE], 1.0), (K[R_ANKLE], -1.0)):
        foot = ank + [0.01 * sign, 0.035, -0.04]
        add(*_uv_sphere(foot, [0.048, 0.032, 0.115], n=9))
        sole = foot + [0.0, 0.022, 0.0]
        add(*_uv_sphere(sole, [0.050, 0.014, 0.118], n=8))
    V = np.vstack(parts_v).astype(np.float32)
    F = np.vstack(parts_f).astype(np.int32)
    return V, F


def clothing_masks(V, K):
    """Shirt, shorts, shoes, head from vertex height relative to the posed joints. y is down."""
    y = V[:, 1]
    sh_y = 0.5 * (K[L_SHOULDER, 1] + K[R_SHOULDER, 1])
    hip_y = 0.5 * (K[L_HIP, 1] + K[R_HIP, 1])
    knee_y = 0.5 * (K[L_KNEE, 1] + K[R_KNEE, 1])
    ank_y = 0.5 * (K[L_ANKLE, 1] + K[R_ANKLE, 1])
    head = y < sh_y - 0.08
    shirt = (y >= sh_y - 0.08) & (y < hip_y + 0.04)
    shorts = (y >= hip_y + 0.02) & (y < knee_y - 0.02)
    shoes = y >= ank_y - 0.02
    return dict(head=head, shirt=shirt, shorts=shorts, shoes=shoes)


def build_clip(T=33, two_handed=False, fps=30.0):
    keys = []
    verts = []
    faces = None
    for i in range(T):
        K = pose_swing(i / max(T - 1, 1), T, two_handed=two_handed)
        V, F = mesh_from_keypoints(K)
        keys.append(K)
        verts.append(V)
        faces = F
    K = np.stack(keys)
    V = np.stack(verts)
    contact = int(round(0.55 * (T - 1)))
    G = K[:, R_WRIST].copy()
    tip_dir = np.zeros_like(G)
    for i in range(T):
        # Keep the shaft across the body and toward the camera so the 16 in
        # length reads in the sample stills. A real hit uses the fitted axis.
        phase = i / max(T - 1, 1)
        swing = np.clip((phase - 0.35) / 0.30, 0, 1)
        # Shaft mostly up, a little toward the camera, so the 16 in length reads.
        d = np.array([-0.12 - 0.20 * swing, -0.88, -0.28 + 0.10 * swing], np.float32)
        d = d / (np.linalg.norm(d) + 1e-9)
        tip_dir[i] = d
    A = tip_dir
    N = np.zeros_like(A)
    for i in range(T):
        a = A[i] / (np.linalg.norm(A[i]) + 1e-9)
        # Face toward the camera (camera looks +z, so toward camera is -z).
        n = np.array([0.05, -0.10, -1.0], np.float32)
        n = n - a * np.dot(n, a)
        n = n / (np.linalg.norm(n) + 1e-9)
        A[i], N[i] = a, n
    measured = np.ones(T, bool)
    ball = np.full((T, 2), np.nan, np.float32)
    f, W, H = 900.0, 1280, 720
    for i in range(T):
        u = 0.62 - 0.18 * (i / max(T - 1, 1))
        v = 0.58 + 0.04 * np.sin(i / 4)
        if i >= contact:
            u = 0.62 - 0.18 * (contact / max(T - 1, 1)) + 0.22 * ((i - contact) / max(T - 1, 1))
            v = 0.56 - 0.10 * ((i - contact) / max(T - 1, 1))
        ball[i] = [u * W, v * H]
    return dict(K=K, V=V, faces=faces, G=G.astype(np.float32), A=A.astype(np.float32),
                N=N.astype(np.float32), measured=measured, ball=ball, contact=contact,
                f=f, W=W, H=H, fps=fps)


def write_shot_npz(folder, clip, cam_t=None):
    """Write a shot.npz the HD loader and teach_render can read."""
    os.makedirs(folder, exist_ok=True)
    T = len(clip["V"])
    P = 1
    cam = np.zeros((P, T, 3), np.float32) if cam_t is None else cam_t
    np.savez_compressed(
        os.path.join(folder, "shot.npz"),
        faces=clip["faces"],
        boxes=np.array([[[400, 80, 880, 700]] * T], np.float32),
        WH=np.array([clip["W"], clip["H"]]),
        pred_vertices=clip["V"][None].astype(np.float16),
        pred_cam_t=cam,
        pred_keypoints_3d=clip["K"][None].astype(np.float32),
        pred_keypoints_2d=np.zeros((P, T, 70, 2), np.float32),
        focal_length=np.full((P, T), clip["f"], np.float32),
        masks=np.packbits(np.zeros((P, T, clip["H"] // 2, clip["W"] // 2), np.uint8), axis=-1),
        mshape=np.array([P, T, clip["H"] // 2, clip["W"] // 2]),
    )
    return os.path.join(folder, "shot.npz")
