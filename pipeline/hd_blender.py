"""Headless Blender scene for one HD hit. Run with:

    blender -b -P pipeline/hd_blender.py -- scene.npz out_dir

Reads a prepared scene (world y-up meshes already smoothed and resampled),
builds a matte white mannequin, dark pickleball paddle, perforated ball, deep
blue court, studio lights, and writes PNG frames plus camera.json for the overlay.
Motion blur is off. The mesh pose is whatever the scene file holds.

On a GPU (GROUNDIES_HD_GPU=1) Cycles with OptiX or CUDA is the default: Eevee
needs an EGL/OpenGL context, and Modal GPU containers often expose compute
without graphics. Eevee is used only when asked, or when no GPU is present.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Regulation-ish paddle: 16.0 x 7.5 in, 5.0 in handle. Matches the look the
# owner asked for; the analysis fit uses a 33.5 cm paddle, which is shorter.
PADDLE_LENGTH = 0.4064
PADDLE_WIDTH = 0.1905
PADDLE_HANDLE = 0.1270
PADDLE_THICK = 0.013
BALL_RADIUS = 0.0365
COURT_BLUE = (0.028, 0.118, 0.38)
PADDLE_FACE = (0.028, 0.029, 0.032)
PADDLE_EDGE = (0.018, 0.018, 0.020)
BALL_COLOR = (0.72, 0.92, 0.10)


def _argv():
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mat(name, color, rough=0.55, spec=0.2):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = spec
    return m


def ball_material():
    """Yellow-green pickleball with a perforated look (shader holes, no booleans)."""
    m = bpy.data.materials.new("ball")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.38
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22
    coord = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 220.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.05, 0.07, 0.02, 1)
    ramp.color_ramp.elements[1].position = 0.38
    ramp.color_ramp.elements[1].color = (*BALL_COLOR, 1)
    nt.links.new(coord.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def mesh_object(name, verts, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if material:
        obj.data.materials.append(material)
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def set_verts(obj, verts):
    mesh = obj.data
    if len(mesh.vertices) != len(verts):
        return
    flat = np.asarray(verts, np.float32).reshape(-1)
    mesh.vertices.foreach_set("co", flat)
    mesh.update()


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_light(name, loc, energy, size, color=(1, 1, 1)):
    bpy.ops.object.light_add(type="AREA", location=loc)
    lit = bpy.context.object
    lit.name = name
    lit.data.energy = energy
    lit.data.size = size
    lit.data.color = color
    if hasattr(lit.data, "spread"):
        lit.data.spread = math.radians(160)
    return lit


def _rounded_rect(hw, y0, y1, radius, n=5):
    """Closed outline of a rounded rectangle in XY, CCW, y along the paddle."""
    r = min(radius, hw * 0.95, 0.5 * (y1 - y0) * 0.95)
    corners = [
        (hw - r, y0 + r, -0.5 * math.pi, 0.0),
        (hw - r, y1 - r, 0.0, 0.5 * math.pi),
        (-hw + r, y1 - r, 0.5 * math.pi, math.pi),
        (-hw + r, y0 + r, math.pi, 1.5 * math.pi),
    ]
    pts = []
    for cx, cy, a0, a1 in corners:
        for i in range(n):
            a = a0 + (a1 - a0) * i / n
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _extrude_outline(pts, z0, z1):
    n = len(pts)
    verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    faces = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j, n + i])
    return verts, faces


def paddle_mesh():
    """Elongated rounded paddle: dark face, darker edge guard, 5 in handle.

    Origin at the butt of the grip. Local +Y is grip-to-tip, +Z is the face normal.
    """
    hw = PADDLE_WIDTH / 2
    y_face0 = PADDLE_HANDLE
    y_face1 = PADDLE_LENGTH
    t = PADDLE_THICK
    verts, faces = [], []

    def add(vs, fs):
        off = len(verts)
        verts.extend(vs)
        faces.extend([[i + off for i in f] for f in fs])

    # Edge guard: slightly wider and thicker than the face.
    guard = _rounded_rect(hw + 0.003, y_face0 - 0.004, y_face1 + 0.003, 0.028, n=6)
    add(*_extrude_outline(guard, -t / 2 - 0.0015, t / 2 + 0.0015))
    # Face inset so the guard reads as a rim.
    face = _rounded_rect(hw - 0.004, y_face0 + 0.002, y_face1 - 0.004, 0.024, n=6)
    add(*_extrude_outline(face, -t / 2 + 0.001, t / 2 - 0.001))
    # Handle: rounded box from the butt to the throat.
    grip_r = 0.016
    handle = _rounded_rect(grip_r, 0.0, y_face0 + 0.012, 0.010, n=4)
    add(*_extrude_outline(handle, -0.012, 0.012))
    # Throat flare.
    throat = _rounded_rect(0.028, y_face0 - 0.01, y_face0 + 0.03, 0.012, n=4)
    add(*_extrude_outline(throat, -0.010, 0.010))
    return np.array(verts, np.float32), faces


def orient_paddle(obj, G, A, N):
    """Place the paddle: A is grip-to-tip, N is the face normal. World y-up already converted."""
    A = np.asarray(A, float); A = A / (np.linalg.norm(A) + 1e-9)
    N = np.asarray(N, float); N = N - A * np.dot(N, A); N = N / (np.linalg.norm(N) + 1e-9)
    W = np.cross(N, A)
    W = W / (np.linalg.norm(W) + 1e-9)
    R = np.stack([W, A, N], axis=1)
    mw = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            mw[r][c] = float(R[r, c])
        mw[r][3] = float(G[r])
    obj.matrix_world = mw


def to_bl(X):
    X = np.asarray(X, np.float32)
    out = np.empty_like(X)
    out[..., 0] = X[..., 0]
    out[..., 1] = -X[..., 2]
    out[..., 2] = X[..., 1]
    return out


def setup_world(scene):
    world = bpy.data.worlds.new("studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.004, 0.004, 0.006, 1)
    bg.inputs[1].default_value = 0.04
    # Keep court blue from washing out under Filmic/AgX.
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    scene.view_settings.exposure = -0.15
    scene.view_settings.gamma = 1.0


def setup_court(centre_bl):
    cx, cy = float(centre_bl[0]), float(centre_bl[1])
    # Large floor so the far edge is a straight horizon, not a visible disk.
    bpy.ops.mesh.primitive_plane_add(size=80.0, location=(cx, cy, 0))
    floor = bpy.context.object
    floor.name = "court"
    floor.data.materials.append(mat("court", COURT_BLUE, rough=0.48, spec=0.08))
    # Backdrop wall far behind the player, black, so the horizon is a clean line.
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy + 18.0, 8.0))
    wall = bpy.context.object
    wall.name = "backdrop"
    wall.scale = (40.0, 1.0, 16.0)
    wall.rotation_euler = (math.radians(90), 0, 0)
    wall.data.materials.append(mat("backdrop", (0.006, 0.006, 0.008), rough=0.9, spec=0.0))
    for loc, scale in (((cx, cy + 0.85, 0.0015), (3.2, 0.022, 1.0)),
                       ((cx, cy - 0.95, 0.0015), (3.2, 0.016, 1.0)),
                       ((cx - 1.15, cy - 0.05, 0.0015), (0.016, 1.9, 1.0)),
                       ((cx + 1.15, cy - 0.05, 0.0015), (0.016, 1.9, 1.0))):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
        line = bpy.context.object
        line.scale = scale
        line.data.materials.append(mat("line", (0.93, 0.94, 0.96), rough=0.38, spec=0.10))
    return floor


def _gpu_name():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True, timeout=8)
        return out.strip().splitlines()[0]
    except Exception:
        return ""


def _enable_cycles_gpu(scene):
    prefs = bpy.context.preferences.addons.get("cycles")
    if not prefs:
        return None
    cprefs = prefs.preferences
    chosen = None
    for dt in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            cprefs.compute_device_type = dt
            cprefs.get_devices()
            devices = list(cprefs.devices)
            gpu_devs = [d for d in devices if d.type == dt or (dt == "CUDA" and d.type == "CUDA")]
            if not gpu_devs:
                gpu_devs = [d for d in devices if d.type != "CPU"]
            if not gpu_devs:
                continue
            for d in devices:
                d.use = d.type != "CPU"
            chosen = dt
            break
        except Exception:
            continue
    if not chosen:
        return None
    scene.cycles.device = "GPU"
    return chosen


def pick_engine(scene):
    """Prefer Cycles GPU on Modal. Eevee only if asked or if there is no GPU."""
    want = os.environ.get("GROUNDIES_HD_ENGINE", "").upper()
    gpu = os.environ.get("GROUNDIES_HD_GPU") == "1" or bool(_gpu_name())
    info = dict(gpu_name=_gpu_name(), want=want or None, gpu_requested=gpu)
    order = []
    if want:
        order.append(want)
    elif gpu:
        order += ["CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"]
    else:
        order += ["BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"]
    last_err = None
    for name in order:
        try:
            scene.render.engine = name
            if name == "CYCLES":
                samples = int(os.environ.get("GROUNDIES_HD_SAMPLES", "16" if gpu else "12"))
                scene.cycles.samples = samples
                scene.cycles.use_denoising = True
                if hasattr(scene.cycles, "use_adaptive_sampling"):
                    scene.cycles.use_adaptive_sampling = True
                device = "CPU"
                compute = None
                if gpu:
                    compute = _enable_cycles_gpu(scene)
                    if compute:
                        device = "GPU"
                    else:
                        scene.cycles.device = "CPU"
                        # A CPU Cycles hit would miss the few-minute budget.
                        if os.environ.get("GROUNDIES_HD_GPU") == "1":
                            raise RuntimeError("Cycles could not enable a GPU device")
                else:
                    scene.cycles.device = "CPU"
                info.update(engine="CYCLES", device=device, compute=compute, samples=samples)
            else:
                ee = getattr(scene, "eevee", None)
                if ee is not None:
                    if hasattr(ee, "taa_render_samples"):
                        ee.taa_render_samples = int(os.environ.get("GROUNDIES_HD_SAMPLES", "16"))
                    if hasattr(ee, "use_gtao"):
                        ee.use_gtao = True
                    if hasattr(ee, "use_soft_shadows"):
                        ee.use_soft_shadows = True
                    if hasattr(ee, "use_shadows"):
                        ee.use_shadows = True
                    if hasattr(ee, "use_raytracing"):
                        ee.use_raytracing = True
                info.update(engine=name, device="GPU" if gpu else "CPU", compute="EGL",
                            samples=getattr(ee, "taa_render_samples", None) if ee else None)
            scene.render.use_motion_blur = False
            info["ok"] = True
            return name, info
        except Exception as e:
            last_err = str(e)
            continue
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    info.update(engine="CYCLES", device="CPU", error=last_err, ok=False)
    return "CYCLES", info


def camera_from_body(verts0, keys0, verts_all=None, extra=None, look_from=None):
    chunks = [verts0]
    if verts_all is not None:
        chunks.append(verts_all.reshape(-1, 3))
    if extra is not None and len(extra):
        chunks.append(np.asarray(extra, np.float32).reshape(-1, 3))
    body = np.concatenate(chunks, 0)
    lo, hi = body.min(0), body.max(0)
    centre = (lo + hi) / 2
    height = float(max(0.8, hi[1] - lo[1]))
    sh = 0.5 * (keys0[5] + keys0[6])
    hip = 0.5 * (keys0[9] + keys0[10])
    up = sh - hip
    if np.linalg.norm(up) < 1e-4:
        up = np.array([0, 1, 0], np.float32)
    up = up / np.linalg.norm(up)
    across = keys0[6] - keys0[5]
    across = across - up * np.dot(across, up)
    if np.linalg.norm(across) < 1e-4:
        across = np.array([1, 0, 0], np.float32)
    across = across / np.linalg.norm(across)
    # Real camera looks along camera +z. After the floor transform that
    # direction is Mw's third row. Sit the HD camera on that same side, so
    # the reel matches the video rather than looking at the player's face.
    if look_from is not None:
        fwd = np.asarray(look_from, np.float32)
        fwd[1] = 0
        if np.linalg.norm(fwd) < 1e-4:
            fwd = np.array([0, 0, -1], np.float32)
        fwd = fwd / np.linalg.norm(fwd)
    else:
        nose = keys0[0] - sh
        fwd = nose.copy(); fwd[1] = 0
        if np.linalg.norm(fwd) < 0.03:
            fwd = np.cross(across, np.array([0, 1, 0], np.float32))
            fwd[1] = 0
        fwd = fwd / np.linalg.norm(fwd)
        fwd = -fwd  # default to the filming side, opposite the chest
    side = np.cross(np.array([0, 1, 0], np.float32), fwd)
    side = side / (np.linalg.norm(side) + 1e-9)
    target = np.array([centre[0], lo[1] + height * 0.48, centre[2]], np.float32)
    # Far enough that the paddle and the ball stay in the portrait frame.
    # The camera follows the body, still on the real camera's side.
    span = float(max(hi[0] - lo[0], hi[2] - lo[2], height))
    dist = max(5.0, height * 3.4, span * 1.85)
    eye = target + fwd * dist + side * dist * 0.10 + np.array([0, 0.08, 0], np.float32)
    eye[1] = max(float(eye[1]), float(lo[1] + 0.55))
    return eye.astype(np.float32), target.astype(np.float32)


def _dist_to_segment(P, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b - a
    l2 = float(np.dot(ab, ab)) + 1e-12
    t = np.clip(((P - a) @ ab) / l2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(P - proj, axis=1)


def classify_and_paint(obj, Vw, Kw):
    """Shirt, shorts, shoes, skin from distance to the posed bones, not height alone.

    Height bands paint a hanging forearm as shorts. Bone distance keeps sleeves
    on the arms and shoes on the feet of a crouched SAM mesh.
    """
    y = Vw[:, 1]
    sh_y = 0.5 * (Kw[5, 1] + Kw[6, 1])
    hip_y = 0.5 * (Kw[9, 1] + Kw[10, 1])
    knee_y = 0.5 * (Kw[11, 1] + Kw[12, 1])
    ank_y = 0.5 * (Kw[13, 1] + Kw[14, 1])
    head = np.linalg.norm(Vw - Kw[0], axis=1) < 0.16
    # Hands: near either wrist.
    hand = (np.linalg.norm(Vw - Kw[41], axis=1) < 0.09) | (np.linalg.norm(Vw - Kw[62], axis=1) < 0.09)
    arm_r = np.minimum(_dist_to_segment(Vw, Kw[6], Kw[8]), _dist_to_segment(Vw, Kw[8], Kw[41]))
    arm_l = np.minimum(_dist_to_segment(Vw, Kw[5], Kw[7]), _dist_to_segment(Vw, Kw[7], Kw[62]))
    torso = _dist_to_segment(Vw, 0.5 * (Kw[5] + Kw[6]), 0.5 * (Kw[9] + Kw[10]))
    sleeve = ((arm_r < 0.09) | (arm_l < 0.09)) & (y > hip_y - 0.02) & ~hand & ~head
    # Short sleeves: only the upper half of the upper arm plus torso.
    upper_r = _dist_to_segment(Vw, Kw[6], 0.5 * (Kw[6] + Kw[8]))
    upper_l = _dist_to_segment(Vw, Kw[5], 0.5 * (Kw[5] + Kw[7]))
    shirt = ((torso < 0.20) | (upper_r < 0.085) | (upper_l < 0.085) | sleeve) & (y >= hip_y - 0.03) & (y <= sh_y + 0.06) & ~head & ~hand
    # Keep short-sleeve look: drop forearm-only verts.
    forearm = ((arm_r < 0.07) | (arm_l < 0.07)) & (upper_r > 0.09) & (upper_l > 0.09)
    shirt = shirt & ~forearm
    shoes = (y <= ank_y + 0.07) & (
        (np.linalg.norm(Vw - Kw[13], axis=1) < 0.16) | (np.linalg.norm(Vw - Kw[14], axis=1) < 0.16)
    )
    shorts = (y < hip_y + 0.03) & (y >= (hip_y + knee_y) * 0.5 - 0.02) & ~shoes & ~hand
    mesh = obj.data
    for poly in mesh.polygons:
        ids = list(poly.vertices)
        if np.mean(head[ids]) > 0.5:
            poly.material_index = 0
        elif np.mean(shirt[ids]) > 0.35:
            poly.material_index = 1
        elif np.mean(shorts[ids]) > 0.30:
            poly.material_index = 2
        elif np.mean(shoes[ids]) > 0.30:
            poly.material_index = 3
        else:
            poly.material_index = 0


def main():
    args = _argv()
    scene_path, out_dir = args[0], args[1]
    os.makedirs(out_dir, exist_ok=True)
    Z = np.load(scene_path)
    verts = Z["verts"]
    faces = Z["faces"]
    keys = Z["keypoints"]
    Gw, Aw, Nw = Z["Gw"], Z["Aw"], Z["Nw"]
    ball = Z["ball"]
    W, H = int(Z["W"]), int(Z["H"])
    frames = list(range(len(verts)))
    if "frames" in Z.files:
        frames = [int(i) for i in Z["frames"]]

    clear()
    scene = bpy.context.scene
    setup_world(scene)

    body_mat = mat("body", (0.7, 0.7, 0.7), rough=0.72, spec=0.08)
    if "cols" in Z.files:
        cols = np.asarray(Z["cols"], np.float32)
        nt = body_mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        # Blender 4.2 (Modal) and 5.x both shade a point colour attribute.
        try:
            attr_node = nt.nodes.new("ShaderNodeVertexColor")
            attr_node.layer_name = "Color"
            colour_out = attr_node.outputs["Color"]
        except Exception:
            attr_node = nt.nodes.new("ShaderNodeAttribute")
            attr_node.attribute_name = "Color"
            colour_out = attr_node.outputs["Color"]
        nt.links.new(colour_out, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.78
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.06
    else:
        cols = None

    v0 = to_bl(verts[frames[0]])
    feet = v0[v0[:, 2] < np.percentile(v0[:, 2], 8)]
    centre_bl = feet.mean(0) if len(feet) else v0.mean(0)
    setup_court(centre_bl)
    body = mesh_object("body", v0, faces, body_mat)
    if cols is not None and len(cols) == len(v0):
        attr = body.data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        rgba = np.ones((len(cols), 4), np.float32)
        rgba[:, :3] = np.clip(cols, 0, 1)
        attr.data.foreach_set("color", rgba.reshape(-1))
        try:
            body.data.color_attributes.active_color = attr
        except Exception:
            pass

    pv, pf = paddle_mesh()
    paddle = mesh_object("paddle", pv, pf, mat("paddle", PADDLE_FACE, rough=0.48, spec=0.12))
    paddle.data.materials.append(mat("paddle_edge", PADDLE_EDGE, rough=0.40, spec=0.10))
    # First chunk of faces is the edge guard.
    n_guard = 2 + len(_rounded_rect(PADDLE_WIDTH / 2 + 0.003, PADDLE_HANDLE - 0.004,
                                    PADDLE_LENGTH + 0.003, 0.028, n=6))
    for i, poly in enumerate(paddle.data.polygons):
        poly.material_index = 1 if i < n_guard else 0
        poly.use_smooth = True

    bpy.ops.mesh.primitive_uv_sphere_add(radius=BALL_RADIUS, location=(0, 0, 1), segments=32, ring_count=16)
    ball_ob = bpy.context.object
    ball_ob.name = "ball"
    ball_ob.data.materials.append(ball_material())
    bpy.ops.object.shade_smooth()

    extra = []
    for i in frames:
        extra.append(Gw[i])
        extra.append(Gw[i] + Aw[i] * PADDLE_LENGTH)
        if np.isfinite(ball[i, 0]):
            extra.append(ball[i])
    extra = np.asarray(extra, np.float32) if extra else None
    look_from = None
    if "cam_eye" in Z.files and "centre" in Z.files:
        # Same side as the real camera in the study scene.
        look_from = np.asarray(Z["cam_eye"], np.float32) - np.asarray(Z["centre"], np.float32)
    elif "Mw" in Z.files:
        Mw = np.asarray(Z["Mw"], np.float32)
        look_from = -(np.array([0.0, 0.0, 1.0], np.float32) @ Mw.T)
    eye_w, target_w = camera_from_body(verts[frames[0]], keys[frames[0]],
                                       verts_all=verts[frames], extra=extra, look_from=look_from)
    eye_b, target_b = to_bl(eye_w), to_bl(target_w)
    bpy.ops.object.camera_add(location=tuple(eye_b))
    cam = bpy.context.object
    scene.camera = cam
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(36.0)
    look_at(cam, tuple(target_b))

    # Soft studio: large key, weaker fill, rim. Court stays deep blue.
    key = add_light("key", tuple(to_bl(eye_w + np.array([-1.1, 2.0, 0.2]))), 140, 2.2, (1.0, 0.98, 0.95))
    fill = add_light("fill", tuple(to_bl(eye_w + np.array([1.3, 0.5, -0.1]))), 40, 3.4, (0.82, 0.88, 1.0))
    rim = add_light("rim", tuple(to_bl(target_w + np.array([0.15, 1.6, -1.5]))), 70, 1.8, (1.0, 1.0, 1.0))
    look_at(key, tuple(target_b))
    look_at(fill, tuple(target_b))
    look_at(rim, tuple(target_b))

    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_motion_blur = False
    engine, einfo = pick_engine(scene)

    if cols is None:
        classify_and_paint(body, verts[frames[0]], keys[frames[0]])

    cam_info = dict(eye=eye_w.tolist(), target=target_w.tolist(), W=W, H=H, fov=36.0,
                    engine=engine, device=einfo.get("device"), compute=einfo.get("compute"),
                    gpu_name=einfo.get("gpu_name"))
    json.dump(cam_info, open(os.path.join(out_dir, "camera.json"), "w"))
    joints_2d = []

    for n, i in enumerate(frames):
        set_verts(body, to_bl(verts[i]))
        if cols is None:
            classify_and_paint(body, verts[i], keys[i])

        def dir_bl(D):
            D = np.asarray(D, float)
            return np.array([D[0], -D[2], D[1]], float)

        # Follow the body, same side as the real camera.
        body_i = to_bl(verts[i])
        tgt = body_i.mean(0)
        tgt[2] = float(np.percentile(body_i[:, 2], 55))
        # Keep the paddle in frame when the arm reaches away from the body.
        tgt = 0.78 * tgt + 0.22 * to_bl(Gw[i])
        off = to_bl(eye_w) - to_bl(target_w)
        cam.location = tuple(tgt + off)
        look_at(cam, tuple(tgt))
        orient_paddle(paddle, to_bl(Gw[i]), dir_bl(Aw[i]), dir_bl(Nw[i]))
        if np.isfinite(ball[i, 0]):
            ball_ob.hide_render = False
            ball_ob.location = tuple(to_bl(ball[i]))
        else:
            ball_ob.hide_render = True
        scene.render.filepath = os.path.join(out_dir, f"f{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        from bpy_extras.object_utils import world_to_camera_view
        row = []
        for p in keys[i]:
            co = world_to_camera_view(scene, cam, Vector(tuple(to_bl(p))))
            row.append([float(co.x) * W, float(1.0 - co.y) * H, float(co.z)])
        joints_2d.append(row)
        print(f"HD_FRAME {n+1}/{len(frames)}", flush=True)

    json.dump(joints_2d, open(os.path.join(out_dir, "joints_2d.json"), "w"))
    json.dump(dict(engine=engine, frames=len(frames), W=W, H=H, **{k: einfo.get(k) for k in
                   ("device", "compute", "samples", "gpu_name", "ok")}),
              open(os.path.join(out_dir, "render.json"), "w"))


if __name__ == "__main__":
    main()
