"""Headless Blender scene for one HD hit. Run with:

    blender -b -P pipeline/hd_blender.py -- scene.npz out_dir

Reads a prepared scene (world y-up meshes already smoothed and resampled),
builds a matte white mannequin, dark paddle, yellow-green ball, blue court,
studio lights, and writes PNG frames plus camera.json for the overlay.
Motion blur is off. The mesh pose is whatever the scene file holds.
"""
from __future__ import annotations

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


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
    return lit


def paddle_mesh():
    """A clean pickleball paddle: 20 cm face, short handle, dark and sharp."""
    # Face in XY, thickness Z, then we orient it in the frame loop.
    hw, hh, t = 0.098, 0.125, 0.014
    grip_l, grip_r = 0.11, 0.018
    verts = []
    faces = []
    # Origin at the grip. Handle runs up local +Y, then the face.
    zs = [-t / 2, t / 2]
    y_face0, y_face1 = grip_l, grip_l + 2 * hh
    corners = [(-hw, y_face0), (hw, y_face0), (hw, y_face1), (-hw, y_face1)]
    for z in zs:
        for x, y in corners:
            verts.append((x, y, z))
    faces += [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    # Handle from the grip (y=0) to the face.
    base = len(verts)
    y0, y1 = 0.0, grip_l
    hc = [(-grip_r, y0), (grip_r, y0), (grip_r, y1), (-grip_r, y1)]
    for z in zs:
        for x, y in hc:
            verts.append((x, y, z))
    faces += [
        (base + 0, base + 1, base + 2, base + 3),
        (base + 4, base + 7, base + 6, base + 5),
        (base + 0, base + 4, base + 5, base + 1),
        (base + 1, base + 5, base + 6, base + 2),
        (base + 2, base + 6, base + 7, base + 3),
        (base + 3, base + 7, base + 4, base + 0),
    ]
    return np.array(verts, np.float32), faces


def orient_paddle(obj, G, A, N):
    """Place the paddle: A is grip-to-tip, N is the face normal. World y-up already converted."""
    A = np.asarray(A, float); A = A / (np.linalg.norm(A) + 1e-9)
    N = np.asarray(N, float); N = N - A * np.dot(N, A); N = N / (np.linalg.norm(N) + 1e-9)
    W = np.cross(N, A)
    W = W / (np.linalg.norm(W) + 1e-9)
    # Local: x = width (W), y = shaft (A), z = normal (N). Origin is the grip.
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
    bg.inputs[0].default_value = (0.008, 0.008, 0.010, 1)
    bg.inputs[1].default_value = 0.18


def setup_court(centre_bl):
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(float(centre_bl[0]), float(centre_bl[1]), 0))
    floor = bpy.context.object
    floor.name = "court"
    floor.data.materials.append(mat("court", (0.07, 0.20, 0.52), rough=0.62, spec=0.10))
    # White lines under and in front of the player, like the reference court.
    cx, cy = float(centre_bl[0]), float(centre_bl[1])
    for loc, scale in (((cx, cy + 0.55, 0.002), (2.4, 0.018, 1.0)),
                       ((cx, cy - 0.70, 0.002), (2.4, 0.014, 1.0))):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
        line = bpy.context.object
        line.scale = scale
        line.data.materials.append(mat("line", (0.94, 0.95, 0.97), rough=0.40, spec=0.12))
    return floor


def pick_engine(scene):
    want = os.environ.get("GROUNDIES_HD_ENGINE", "").upper()
    order = []
    if want:
        order.append(want)
    # Eevee on a GPU; Cycles if Eevee cannot start (this CPU VM).
    order += ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"]
    for name in order:
        try:
            scene.render.engine = name
            if name == "CYCLES":
                scene.cycles.device = "GPU" if os.environ.get("GROUNDIES_HD_GPU") == "1" else "CPU"
                scene.cycles.samples = int(os.environ.get("GROUNDIES_HD_SAMPLES", "20"))
                scene.cycles.use_denoising = True
                if scene.cycles.device == "GPU":
                    prefs = bpy.context.preferences.addons.get("cycles")
                    if prefs:
                        cprefs = prefs.preferences
                        for dt in ("OPTIX", "CUDA", "HIP", "METAL"):
                            try:
                                cprefs.compute_device_type = dt
                                break
                            except Exception:
                                continue
            else:
                ee = getattr(scene, "eevee", None)
                if ee is not None:
                    if hasattr(ee, "taa_render_samples"):
                        ee.taa_render_samples = 32
                    if hasattr(ee, "use_gtao"):
                        ee.use_gtao = True
                    if hasattr(ee, "use_soft_shadows"):
                        ee.use_soft_shadows = True
                    if hasattr(ee, "use_shadows"):
                        ee.use_shadows = True
            scene.render.use_motion_blur = False
            return name
        except Exception:
            continue
    scene.render.engine = "CYCLES"
    return "CYCLES"


def camera_from_body(verts0, keys0, verts_all=None):
    body = verts0 if verts_all is None else np.concatenate([verts0, verts_all.reshape(-1, 3)], 0)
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
    # Chest forward: nose is in front of the shoulders on a SAM mesh. The
    # nose-to-shoulder vector is mostly vertical, so flatten it onto the floor
    # and fall back to the original camera (world -z) when the nose is stacked
    # on the shoulders, as on a fixture with no facial depth.
    nose = keys0[0] - sh
    fwd = nose.copy(); fwd[1] = 0
    if np.linalg.norm(fwd) < 0.03:
        fwd = np.cross(across, np.array([0, 1, 0], np.float32))
        fwd[1] = 0
        # Prefer the side toward the filming camera (world z is away).
        if fwd[2] > 0:
            fwd = -fwd
    fwd = fwd / np.linalg.norm(fwd)
    side = np.cross(np.array([0, 1, 0], np.float32), fwd)
    side = side / (np.linalg.norm(side) + 1e-9)
    target = np.array([centre[0], lo[1] + height * 0.52, centre[2]], np.float32)
    dist = max(2.6, height * 2.05)
    eye = target + fwd * dist + side * dist * 0.48 + np.array([0, -0.18, 0], np.float32)
    eye[1] = max(float(eye[1]), float(lo[1] + 0.40))
    return eye.astype(np.float32), target.astype(np.float32)


def main():
    args = _argv()
    scene_path, out_dir = args[0], args[1]
    os.makedirs(out_dir, exist_ok=True)
    Z = np.load(scene_path)
    verts = Z["verts"]          # T x V x 3 world y-up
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

    skin = mat("skin", (0.90, 0.90, 0.88), rough=0.58, spec=0.12)
    shirt_m = mat("shirt", (0.96, 0.96, 0.95), rough=0.74, spec=0.06)
    shorts_m = mat("shorts", (0.86, 0.87, 0.88), rough=0.70, spec=0.06)
    shoe_m = mat("shoe", (0.94, 0.94, 0.93), rough=0.50, spec=0.15)

    v0 = to_bl(verts[frames[0]])
    feet = v0[v0[:, 2] < np.percentile(v0[:, 2], 8)]
    centre_bl = feet.mean(0) if len(feet) else v0.mean(0)
    setup_court(centre_bl)
    body = mesh_object("body", v0, faces, skin)
    # Extra material slots; clothing is a look, the pose stays the mesh.
    for m in (shirt_m, shorts_m, shoe_m):
        body.data.materials.append(m)

    pv, pf = paddle_mesh()
    paddle = mesh_object("paddle", pv, pf, mat("paddle", (0.06, 0.06, 0.07), rough=0.42, spec=0.2))

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.037, location=(0, 0, 1), segments=24, ring_count=16)
    ball_ob = bpy.context.object
    ball_ob.name = "ball"
    ball_ob.data.materials.append(mat("ball", (0.62, 0.95, 0.08), rough=0.32, spec=0.28))
    bpy.ops.object.shade_smooth()

    eye_w, target_w = camera_from_body(verts[frames[0]], keys[frames[0]], verts_all=verts[frames])
    eye_b, target_b = to_bl(eye_w), to_bl(target_w)
    bpy.ops.object.camera_add(location=tuple(eye_b))
    cam = bpy.context.object
    scene.camera = cam
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(32.0)
    look_at(cam, tuple(target_b))

    # Three-point studio: key, fill, rim.
    key = add_light("key", tuple(to_bl(eye_w + np.array([-0.8, 1.6, 0.4]))), 700, 1.6, (1.0, 0.98, 0.94))
    fill = add_light("fill", tuple(to_bl(eye_w + np.array([1.2, 0.6, -0.2]))), 180, 2.4, (0.85, 0.90, 1.0))
    rim = add_light("rim", tuple(to_bl(target_w + np.array([0.2, 1.8, -1.4]))), 280, 1.2, (1.0, 1.0, 1.0))
    look_at(key, tuple(target_b))
    look_at(fill, tuple(target_b))
    look_at(rim, tuple(target_b))

    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_motion_blur = False
    engine = pick_engine(scene)

    # Assign clothing by height on the first frame; slots stay for the clip.
    def paint_clothes(obj, Vw, Kw):
        y = Vw[:, 1]
        sh = 0.5 * (Kw[5, 1] + Kw[6, 1])
        hip = 0.5 * (Kw[9, 1] + Kw[10, 1])
        knee = 0.5 * (Kw[11, 1] + Kw[12, 1])
        ank = 0.5 * (Kw[13, 1] + Kw[14, 1])
        head_cut = 0.5 * (sh + Kw[0, 1])
        mesh = obj.data
        for poly in mesh.polygons:
            cy = float(np.mean([y[i] for i in poly.vertices]))
            if cy > head_cut:
                poly.material_index = 0
            elif cy >= hip - 0.02:
                poly.material_index = 1
            elif cy >= (hip + knee) * 0.5:
                poly.material_index = 2
            elif cy <= ank + 0.06:
                poly.material_index = 3
            else:
                poly.material_index = 0

    paint_clothes(body, verts[frames[0]], keys[frames[0]])

    cam_info = dict(eye=eye_w.tolist(), target=target_w.tolist(), W=W, H=H, fov=32.0, engine=engine)
    json.dump(cam_info, open(os.path.join(out_dir, "camera.json"), "w"))
    joints_2d = []

    for n, i in enumerate(frames):
        set_verts(body, to_bl(verts[i]))
        paint_clothes(body, verts[i], keys[i])

        def dir_bl(D):
            D = np.asarray(D, float)
            return np.array([D[0], -D[2], D[1]], float)

        orient_paddle(paddle, to_bl(Gw[i]), dir_bl(Aw[i]), dir_bl(Nw[i]))
        if np.isfinite(ball[i, 0]):
            ball_ob.hide_render = False
            ball_ob.location = tuple(to_bl(ball[i]))
        else:
            ball_ob.hide_render = True
        scene.render.filepath = os.path.join(out_dir, f"f{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        # Pixel positions of the 70 joints, for the callout overlay.
        from bpy_extras.object_utils import world_to_camera_view
        row = []
        for p in keys[i]:
            co = world_to_camera_view(scene, cam, Vector(tuple(to_bl(p))))
            row.append([float(co.x) * W, float(1.0 - co.y) * H, float(co.z)])
        joints_2d.append(row)
        print(f"HD_FRAME {n+1}/{len(frames)}", flush=True)

    json.dump(joints_2d, open(os.path.join(out_dir, "joints_2d.json"), "w"))
    json.dump(dict(engine=engine, frames=len(frames), W=W, H=H),
              open(os.path.join(out_dir, "render.json"), "w"))


if __name__ == "__main__":
    main()
