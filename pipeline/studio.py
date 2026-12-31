"""Studio reel: one swing on the standard athletic body, clothed, with a real paddle model, in the Groundies look
(cobalt figure, off-white kit, lit court). Runs inside Blender's Python module (bpy); nothing here is used by the
breakdown itself, so a failure never changes a job's other results.

    python studio.py scene.bin fit_garments.npz out_dir [first last]      (frames are output frames, see SUB)

Reads a scene file written by study.export (the fit body if the clip has one, else the player's own body: the two
share one mesh layout, so the same clothes fit both). What is measured and what is not:
  - body pose: SAM 3D Body, lightly smoothed in time; in-between frames are interpolated, never invented poses;
  - paddle: where the breakdown's fit put it. In frames with no trusted fit it is carried rigidly with the hand from
    the nearest fitted frame, so it never floats; those frames are listed in meta.json as 'paddle_carried';
  - ball: direction from the video, distance assumed (see study.export). Shown only near contact.
"""
import json, math, os, struct, sys
import numpy as np

SUB = int(os.environ.get("STUDIO_SUB", "2"))                 # output frames per video frame (2 = half speed at the same fps)
RES = [int(v) for v in os.environ.get("STUDIO_RES", "1080x1920").split("x")]
SAMPLES = int(os.environ.get("STUDIO_SAMPLES", "28"))
COBALT = (0.045, 0.15, 0.52); KIT = (0.86, 0.85, 0.80); SHORTS = (0.012, 0.02, 0.05); SOLE = (1.0, 0.45, 0.08)
COURT = (0.012, 0.05, 0.17); APRON = (0.012, 0.035, 0.085); LINE = (0.9, 0.9, 0.86); BALL = (0.55, 0.78, 0.02)
HAND_R, HAND_L = (41, 65), (77, 101)                        # main-joint ranges of the right and left hand
PADDLE_C = 0.235                                             # grip point to the middle of the face, metres (as in study.paddle_tris)


def load(path):
    b = open(path, "rb").read(); n = struct.unpack("<I", b[:4])[0]; h = json.loads(b[4:4 + n]); o = 4 + n
    F, P, T = h["frames"], h["points"], h["triangles"]
    V = np.frombuffer(b, "<i2", F * P * 3, o).reshape(F, P, 3).astype(np.float32) * h["unit"]
    tri = np.frombuffer(b[-T * 12:], "<u4").reshape(T, 3).astype(np.int64)
    return h, V, tri


def bl(p):
    """Scene file (x right, y up, z away) to Blender (x right, y away, z up). Not a mirror."""
    p = np.asarray(p, np.float32); return np.stack([p[..., 0], p[..., 2], p[..., 1]], -1)


def smooth_time(V, hit, keep=1):
    """Light smoothing along time (1-2-1 twice), fading to none at contact so the measured pose there is untouched."""
    S = V.copy()
    for _ in range(2):
        S[1:-1] = 0.25 * S[:-2] + 0.5 * S[1:-1] + 0.25 * S[2:]
    w = np.clip(np.abs(np.arange(len(V)) - hit) / (keep + 2.0), 0, 1)[:, None, None]
    return S * w + V * (1 - w)


def catmull(X, t):
    """X: frames x ...; t: positions in frame units. Smooth curve through the frames (ends held)."""
    n = len(X); i = np.clip(np.floor(t).astype(int), 0, n - 1); f = (t - i).astype(np.float32)
    g = lambda k: X[np.clip(k, 0, n - 1)]
    p0, p1, p2, p3 = g(i - 1), g(i), g(i + 1), g(i + 2); f = f.reshape((-1,) + (1,) * (X.ndim - 1))
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def normals(V, tri):
    n = np.zeros_like(V); fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def kabsch(A, B):
    """Rigid motion taking points A onto B: R, t with B ~ A @ R.T + t."""
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - ca @ R.T


def paddle_poses(h, V, joint):
    """Grip point, long axis and face normal for every frame, in scene-file space, plus which frames were carried.
    None if the swing has no fitted frame at all."""
    F = len(V); poses = [None] * F
    if h.get("paddle_pose"):
        for i, p in enumerate(h["paddle_pose"]):
            if p:
                poses[i] = [np.array(v, np.float32) for v in p]
    elif h.get("paddle"):                                       # older scene files: recover the pose from the triangles
        for i, p in enumerate(h["paddle"]):
            if p:
                p = np.array(p, np.float32); grip = p[[0, 1]].mean(0); c = p[6]; a = (c - grip) / np.linalg.norm(c - grip)
                n = np.zeros(3, np.float32)
                for k in range(6, len(p) - 2, 3):
                    n += np.cross(p[k + 1] - c, p[k + 2] - c)
                n -= a * (n @ a); n /= np.linalg.norm(n) + 1e-9
                poses[i] = [c - a * PADDLE_C, a, n]
    have = [i for i in range(F) if poses[i] is not None]
    if not have:
        return None, []
    g = poses[have[len(have) // 2]][0]
    d = [np.linalg.norm(V[have[len(have) // 2]][(joint >= a_) & (joint < b_)] - g, axis=1).min() for a_, b_ in (HAND_R, HAND_L)]
    a_, b_ = (HAND_R, HAND_L)[int(np.argmin(d))]; hm = (joint >= a_) & (joint < b_)
    carried = []
    for i in range(F):
        if poses[i] is None:
            k = min(have, key=lambda q: abs(q - i)); R, t = kabsch(V[k][hm], V[i][hm]); G, a, n = poses[k]
            poses[i] = [G @ R.T + t, a @ R.T, n @ R.T]; carried.append(i)
    return np.array(poses, np.float32), carried


def view_azimuth(pose, V, hit):
    """Where to stand: on the paddle's side of the body, turned a little toward where the swing is going."""
    body = bl(V[hit]).mean(0); pc = bl(pose[hit][0] + pose[hit][1] * PADDLE_C) if pose is not None else body + [1, 0, 0]
    side = (pc - body)[:2]; side /= np.linalg.norm(side) + 1e-9
    return math.degrees(math.atan2(side[0], -side[1]))


def fill_gaps(balls, most=4):
    """The tracker loses the ball for a frame or two, most often right at the paddle. Gaps of up to `most` frames
    between two sightings are joined by a straight line, so the ball does not blink; longer gaps stay empty."""
    out = list(balls); seen = [i for i, b in enumerate(out) if b is not None]
    for a_, b_ in zip(seen[:-1], seen[1:]):
        if 1 < b_ - a_ <= most + 1:
            for i in range(a_ + 1, b_):
                f = (i - a_) / (b_ - a_); out[i] = [float(p * (1 - f) + q * f) for p, q in zip(out[a_], out[b_])]
    return out


BALL_R = 0.037                                               # an outdoor pickleball is 74 mm across
BALL_HOLES = 40


def hole_centres(n=BALL_HOLES):
    """Evenly spread unit directions for the holes (a golden-angle spiral: no two close together)."""
    k = np.arange(n) + 0.5; z = 1 - 2 * k / n; r = np.sqrt(1 - z * z); t = k * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(t), r * np.sin(t), z], 1)


def ball_model(bpy, sc, mat):
    """A pickleball: a thin hollow shell with forty round holes cut through it, so light and the dark inside show.
    If the cutting fails on this Blender, the holes are drawn as dark discs set into a solid ball instead."""
    from mathutils import Vector
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=BALL_R); ball = bpy.context.object; ball.name = "ball"
    bpy.ops.object.shade_smooth()
    yellow = mat("ball", BALL, 0.48, emit=0.05); inside = mat("ball_in", (0.10, 0.12, 0.01), 0.8)
    ball.data.materials.append(yellow); ball.data.materials.append(inside)
    cutters = []
    for c in hole_centres():
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=BALL_R * 0.135, depth=BALL_R * 0.9, location=(Vector(c.tolist()) * BALL_R).to_tuple())
        o = bpy.context.object; o.rotation_euler = Vector(c.tolist()).to_track_quat("Z", "Y").to_euler(); cutters.append(o)
    try:
        bpy.ops.object.select_all(action="DESELECT")
        for o in cutters: o.select_set(True)
        bpy.context.view_layer.objects.active = cutters[0]; bpy.ops.object.join(); cut = bpy.context.object
        so = ball.modifiers.new("shell", "SOLIDIFY"); so.thickness = BALL_R * 0.11; so.offset = -1; so.material_offset = 0; so.use_rim = True
        bo = ball.modifiers.new("holes", "BOOLEAN"); bo.operation = "DIFFERENCE"; bo.object = cut
        try: bo.solver = "EXACT"
        except Exception: pass
        bpy.context.view_layer.objects.active = ball
        bpy.ops.object.modifier_apply(modifier="shell"); bpy.ops.object.modifier_apply(modifier="holes")
        bpy.data.objects.remove(cut, do_unlink=True)
        me = ball.data; cs = np.array([p.center[:] for p in me.polygons]); ns = np.array([p.normal[:] for p in me.polygons])
        inner = (np.linalg.norm(cs, axis=1) < BALL_R * 0.955) | ((ns * cs).sum(1) < 0)       # the inside wall and the holes' own walls
        for p, i in zip(me.polygons, inner): p.material_index = 1 if i else 0
        if len(me.polygons) < 2000 or not inner.any():
            raise RuntimeError("holes were not cut")
        bv = ball.modifiers.new("b", "BEVEL"); bv.width = BALL_R * 0.012; bv.segments = 2; bv.limit_method = "ANGLE"
    except Exception:
        for o in list(bpy.data.objects):
            if o.name.startswith("Cylinder"): bpy.data.objects.remove(o, do_unlink=True)
        for m_ in list(ball.modifiers): ball.modifiers.remove(m_)
        for c in hole_centres():
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=BALL_R * 0.135, depth=BALL_R * 0.04, location=(Vector(c.tolist()) * BALL_R * 0.995).to_tuple())
            o = bpy.context.object; o.rotation_euler = Vector(c.tolist()).to_track_quat("Z", "Y").to_euler(); o.data.materials.append(mat("hole", (0.02, 0.025, 0.0), 0.9)); o.parent = ball
    return ball


def build(scene_path, garments_path, out_dir, first=None, last=None):
    import bpy
    from mathutils import Matrix, Vector
    h, V, tri = load(scene_path); g = np.load(garments_path); joint = g["joint"].astype(int)
    G = {k: g[k].astype(np.float32) / 255 for k in ("shirt", "shorts", "shoe", "sock", "sole")}
    hit = int(h["hit"]); F = len(V); V = smooth_time(V, hit)
    pose, carried = paddle_poses(h, V, joint)
    n_out = (F - 1) * SUB + 1; t = np.arange(n_out, dtype=np.float32) / SUB
    first = 0 if first is None else max(0, first); last = n_out - 1 if last is None else min(n_out - 1, last)
    floor = float(np.median(V[:, :, 1].min(1)))              # the planted foot, most of the swing: a lunge or a hop must not sink or float the player
    # neighbours, to round the toes into a shoe
    shoe_v = np.where(G["shoe"] > 0.5)[0]; nb = {int(v): set() for v in shoe_v}
    for a, b_, c in tri[np.isin(tri, shoe_v).all(1)]:
        nb[int(a)] |= {int(b_), int(c)}; nb[int(b_)] |= {int(a), int(c)}; nb[int(c)] |= {int(a), int(b_)}
    pos = {int(v): k for k, v in enumerate(shoe_v)}; rows = [[pos[q] for q in nb[int(v)]] or [pos[int(v)]] for v in shoe_v]

    def dressed(X):
        """Body points for one output frame, with the kit standing a little proud of the skin."""
        n = normals(X, tri); X = X.copy()
        P_ = X[shoe_v]
        for _ in range(6):
            P_ = 0.5 * P_ + 0.5 * np.stack([P_[r].mean(0) for r in rows])
        X[shoe_v] = P_ + normals(X, tri)[shoe_v] * 0.010
        lift = 0.007 * G["shirt"] + 0.011 * G["shorts"] + 0.003 * G["sock"]
        return X + n * lift[:, None]

    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene

    def mat(name, col, rough=0.6, sheen=0.0, emit=0.0, spec=None):
        m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]
        p.inputs["Base Color"].default_value = (*col, 1); p.inputs["Roughness"].default_value = rough
        if "Sheen Weight" in p.inputs: p.inputs["Sheen Weight"].default_value = sheen
        if spec is not None and "Specular IOR Level" in p.inputs: p.inputs["Specular IOR Level"].default_value = spec
        if emit and "Emission Strength" in p.inputs:
            p.inputs["Emission Color"].default_value = (*col, 1); p.inputs["Emission Strength"].default_value = emit
        return m

    X0 = bl(dressed(catmull(V, t[first:first + 1])[0])); X0[:, 2] -= floor
    me = bpy.data.meshes.new("body"); me.from_pydata(X0.tolist(), [], tri[:, ::-1].tolist()); me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    for k, val in G.items():
        me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", val.tolist())
    body = bpy.data.objects.new("body", me); sc.collection.objects.link(body)
    m = bpy.data.materials.new("kit"); m.use_nodes = True; nt = m.node_tree; pb = nt.nodes["Principled BSDF"]
    col = None; rough = None

    def layer(prev_c, prev_r, name, colour, r):
        at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = name
        sh = nt.nodes.new("ShaderNodeMath"); sh.operation = "MULTIPLY_ADD"; sh.inputs[1].default_value = 10; sh.inputs[2].default_value = -4.5; sh.use_clamp = True
        nt.links.new(at.outputs["Fac"], sh.inputs[0])
        mc = nt.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"; nt.links.new(sh.outputs[0], mc.inputs[0]); mc.inputs[7].default_value = (*colour, 1)
        mr = nt.nodes.new("ShaderNodeMix"); mr.data_type = "FLOAT"; nt.links.new(sh.outputs[0], mr.inputs[0]); mr.inputs[3].default_value = r
        if prev_c is None:
            mc.inputs[6].default_value = (*COBALT, 1); mr.inputs[2].default_value = 0.42
        else:
            nt.links.new(prev_c, mc.inputs[6]); nt.links.new(prev_r, mr.inputs[2])
        return mc.outputs[2], mr.outputs[0]

    for name, colour, r in (("sock", KIT, 0.9), ("shorts", SHORTS, 0.8), ("shirt", KIT, 0.85), ("shoe", KIT, 0.45), ("sole", SOLE, 0.6)):
        col, rough = layer(col, rough, name, colour, r)
    nt.links.new(col, pb.inputs["Base Color"]); nt.links.new(rough, pb.inputs["Roughness"])
    if "Sheen Weight" in pb.inputs: pb.inputs["Sheen Weight"].default_value = 0.25
    me.materials.append(m)

    # paddle: a real shape, built once and moved as one object
    pad = None
    if pose is not None:
        import bmesh
        def slab(name, w, l, th, y0, material, power=4.5):
            bm = bmesh.new(); tt = np.linspace(0, 2 * np.pi, 96, endpoint=False); sq = lambda v: np.sign(v) * np.abs(v) ** (2 / power)
            bm.faces.new([bm.verts.new((float(w / 2 * sq(np.cos(a))), float(y0 + l / 2 * sq(np.sin(a))), 0)) for a in tt])
            md = bpy.data.meshes.new(name); bm.to_mesh(md); bm.free(); ob = bpy.data.objects.new(name, md); sc.collection.objects.link(ob)
            so = ob.modifiers.new("so", "SOLIDIFY"); so.thickness = th; so.offset = 0
            bv = ob.modifiers.new("b", "BEVEL"); bv.width = min(0.003, th * 0.3); bv.segments = 3; md.materials.append(material); return ob
        pad = bpy.data.objects.new("paddle", None); sc.collection.objects.link(pad)
        parts = [slab("guard", 0.200, 0.262, 0.0150, PADDLE_C, mat("guard", KIT, 0.4)),
                 slab("face", 0.186, 0.248, 0.0165, PADDLE_C, mat("face", (0.018, 0.02, 0.026), 0.55)),
                 slab("throat", 0.060, 0.070, 0.0150, PADDLE_C - 0.125, mat("throat", (0.018, 0.02, 0.026), 0.55), 2.2),
                 slab("grip", 0.031, 0.140, 0.027, 0.045, mat("grip", SOLE, 0.75), 2.6),
                 slab("cap", 0.036, 0.016, 0.031, -0.022, mat("cap", KIT, 0.5), 2.4)]
        for o in parts:
            o.parent = pad
    ball = ball_model(bpy, sc, mat)

    # court: a lit playing surface with lines, a darker apron beyond, dark backdrop
    c0 = bl(V[hit]).mean(0); c0[2] = 0
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.004)); bpy.context.object.data.materials.append(mat("apron", APRON, 0.95, spec=0.05))
    az = view_azimuth(pose, V, hit) + float(os.environ.get("STUDIO_TURN", "32")); a = math.radians(az)
    rot = Matrix.Rotation(a, 4, "Z")
    bpy.ops.mesh.primitive_plane_add(size=1); ct = bpy.context.object; ct.scale = (9, 14, 1); ct.matrix_world = Matrix.Translation(Vector(c0.tolist())) @ rot @ Matrix.Translation((0, 3.2, 0)) @ Matrix.Scale(1, 4)
    ct.scale = (9, 14, 1); ct.data.materials.append(mat("court", COURT, 0.92, spec=0.08))
    for off, sx, sy in ((( 0, -3.75, 0.002), 9.0, 0.05), ((0, 10.2, 0.002), 9.0, 0.05), ((-4.5, 3.2, 0.002), 0.05, 14.0), ((4.5, 3.2, 0.002), 0.05, 14.0)):
        bpy.ops.mesh.primitive_plane_add(size=1); ln = bpy.context.object; ln.matrix_world = Matrix.Translation(Vector(c0.tolist())) @ rot @ Matrix.Translation(off)
        ln.scale = (sx, sy, 1); ln.data.materials.append(mat("line", LINE, 0.9, spec=0.08))

    # Frame the swing: everything drawn (body, paddle) between 24% and 82% of the frame's height, clear of the words.
    src0, src1 = int(first // SUB), min(F - 1, int(math.ceil(last / SUB)))
    pts = bl(V[src0:src1 + 1, ::7]).reshape(-1, 3).astype(np.float64); pts[:, 2] -= floor
    if pose is not None:
        tip = bl(pose[src0:src1 + 1, 0] + pose[src0:src1 + 1, 1] * (PADDLE_C + 0.13)).astype(np.float64); tip[:, 2] -= floor; pts = np.concatenate([pts, tip])
    right = np.array([math.cos(a), math.sin(a), 0.0]); u = (pts - c0) @ right; z_lo, z_hi = 0.0, float(pts[:, 2].max())
    u_mid = float((u.min() + u.max()) / 2); visible = max((z_hi - z_lo) / 0.58, (u.max() - u.min()) / 0.84 / (RES[0] / RES[1]))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 72
    dist = visible / (2 * math.tan(math.atan(18 / 72)))
    ctr = Vector((float(c0[0] + right[0] * u_mid), float(c0[1] + right[1] * u_mid), (z_lo + z_hi) / 2))
    aim = ctr + Vector((0, 0, 0.03 * visible))
    cam.location = aim + Vector((math.sin(a) * dist, -math.cos(a) * dist, 0.30)); top = z_hi
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    r3 = Matrix.Rotation(a, 3, "Z")
    figure = bpy.data.collections.new("figure")                 # what the rim lights fall on: the player, paddle and ball, not the court
    for o in [body, ball] + list(ball.children) + ([] if pad is None else list(pad.children)):
        figure.objects.link(o)

    def light(loc, e, size, colour=(1, 1, 1), only_figure=False):
        l = bpy.data.lights.new("l", "AREA"); l.energy = e; l.size = size; l.color = colour
        ob = bpy.data.objects.new("l", l); sc.collection.objects.link(ob); ob.location = ctr + (r3 @ Vector(loc))
        ob.rotation_euler = (ctr - ob.location).to_track_quat("-Z", "Y").to_euler()
        if only_figure:
            try: ob.light_linking.receiver_collection = figure
            except Exception: pass
    light((-2.6, -3.6, 3.4), 520, 3.2, (1.0, 0.97, 0.92))          # key
    light((3.6, -2.4, 1.4), 170, 4.5, (0.75, 0.86, 1.0), True)           # fill
    light((2.4, 3.8, 2.6), 950, 1.6, (0.8, 0.9, 1.0), True)              # rim, camera right
    light((-2.8, 3.4, 2.2), 800, 1.6, (0.8, 0.9, 1.0), True)             # rim, camera left: the outline that lifts blue off dark
    light((0.0, 0.5, 6.0), 70, 7.0, (0.85, 0.92, 1.0))            # court wash
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.006, 0.012, 0.03, 1)

    sc.render.engine = "CYCLES"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03; sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2
    sc.render.use_persistent_data = True                      # lights, court and paddle are built once, not for every frame
    used = "CPU"
    try:
        pr = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = kind; pr.get_devices()
                devs = [d for d in pr.devices if d.type == kind]
                if devs:
                    for d in pr.devices: d.use = d.type == kind
                    sc.cycles.device = "GPU"; used = kind; break
            except Exception:
                continue
    except Exception:
        pass
    sc.render.resolution_x, sc.render.resolution_y = RES; sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    os.makedirs(out_dir, exist_ok=True)
    balls = fill_gaps(h.get("ball") or [None] * F)
    def show_ball(on):
        ball.hide_render = not on
        for o in ball.children: o.hide_render = not on
    for k in range(first, last + 1):
        X = bl(dressed(catmull(V, t[k:k + 1])[0])); X[:, 2] -= floor
        me.vertices.foreach_set("co", X.reshape(-1)); me.update()
        if pad is not None:
            Pp = catmull(pose, t[k:k + 1])[0]; Gp = bl(Pp[0]); Gp[2] -= floor; ax = bl(Pp[1]); ax /= np.linalg.norm(ax); nn = bl(Pp[2]); nn -= ax * (nn @ ax); nn /= np.linalg.norm(nn)
            sd = np.cross(ax, nn); R = Matrix(np.stack([sd, ax, nn], 1).tolist()).to_4x4(); pad.matrix_world = Matrix.Translation(Vector(Gp.tolist())) @ R
        i0 = int(math.floor(t[k])); i1 = min(F - 1, i0 + 1); fr = float(t[k] - i0)
        if balls[i0] is not None and balls[i1] is not None:
            bp = bl(np.array(balls[i0]) * (1 - fr) + np.array(balls[i1]) * fr); bp[2] = max(BALL_R, bp[2] - floor); ball.location = bp.tolist(); show_ball(True)
            ball.rotation_euler = (0.35 + 0.9 * t[k] * 0.12, 0.2, 0.5 + t[k] * 0.12)      # a slow turn so the holes read as holes; the real spin is not measured
        else:
            show_ball(False)
        sc.render.filepath = f"{out_dir}/f{k:05d}.png"; bpy.ops.render.render(write_still=True)
    meta = dict(frames=n_out, first=first, last=last, sub=SUB, hit_out=hit * SUB, device=used, azimuth=round(az, 1), fit=bool(h.get("fit")),
                paddle_carried=[int(i) for i in carried], paddle=pose is not None, fps=h.get("fps"), ball_note=h.get("ball_note"))
    json.dump(meta, open(f"{out_dir}/meta_{first:05d}.json", "w"))
    return meta


if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(build(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else None, int(a[4]) if len(a) > 4 else None)))
