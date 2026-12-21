#!/usr/bin/env python3
"""Build models/human.glb from the MakeHuman CC0 base mesh, skeleton, weights, and clothes.

Sources (not committed):
  base.obj, default.mhskel, default_weights.mhw
  from https://github.com/makehumancommunity/makehuman
  clothing, hair, eyes, and brows from the MakeHuman CC0 asset packs
  licence: CC0 1.0
"""
import json, math, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mh")
ASSETS = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/mh-assets")
OUT = ROOT / "models" / "human.glb"

# Helper eyes are the blank white spheres. The dressed figure uses the CC0 eye mesh instead.
KEEP_GROUPS = {"body"}
# Phone GPUs and the bundled three.js skinning path are happier with a small rig.
# Finger, toe, and face weights are folded into the nearest kept parent.
KEEP_BONES = {
    "root", "spine05", "spine04", "spine03", "spine02", "spine01",
    "neck01", "neck02", "neck03", "head",
    "clavicle.L", "shoulder01.L", "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
    "clavicle.R", "shoulder01.R", "upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    "pelvis.L", "upperleg01.L", "upperleg02.L", "lowerleg01.L", "lowerleg02.L", "foot.L",
    "pelvis.R", "upperleg01.R", "upperleg02.R", "lowerleg01.R", "lowerleg02.R", "foot.R",
}


def kept_ancestor(name, bones):
    while name and name not in KEEP_BONES:
        name = bones.get(name, {}).get("parent")
    return name if name in KEEP_BONES else "root"


def load_obj(path):
    verts, faces, group = [], [], None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            x, y, z = map(float, line.split()[1:4])
            verts.append((x, y, z))
        elif line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("f ") and group in KEEP_GROUPS:
            idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
            for i in range(1, len(idx) - 1):
                faces.append((idx[0], idx[i], idx[i + 1], group))
    return verts, faces


def centroid(verts, ids):
    n = len(ids) or 1
    return tuple(sum(verts[i][k] for i in ids) / n for k in range(3))


def load_cloth_obj(path):
    verts, uvs, faces = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("v "):
            verts.append(tuple(map(float, line.split()[1:4])))
        elif line.startswith("vt "):
            u, v = map(float, line.split()[1:3])
            uvs.append((u, v))
        elif line.startswith("f "):
            corners = []
            for part in line.split()[1:]:
                bits = part.split("/")
                vi = int(bits[0]) - 1
                ti = int(bits[1]) - 1 if len(bits) > 1 and bits[1] else None
                corners.append((vi, ti))
            for i in range(1, len(corners) - 1):
                faces.append((corners[0], corners[i], corners[i + 1]))
    return verts, uvs, faces


def parse_mhclo(path):
    scale, maps, delete = {}, [], set()
    obj_name = None
    in_verts = in_del = False
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key = line.split()[0]
        if key == "obj_file":
            obj_name = line.split(None, 1)[1]
            in_verts = in_del = False
            continue
        if key in ("x_scale", "y_scale", "z_scale"):
            _, a, b, s = line.split()
            scale[key] = (int(a), int(b), float(s))
            continue
        if key == "verts":
            in_verts, in_del = True, False
            continue
        if key == "delete_verts":
            in_verts, in_del = False, True
            continue
        if in_del:
            if key[0].isalpha():
                in_del = False
            else:
                toks = line.replace("-", " - ").split()
                j = 0
                while j < len(toks):
                    if j + 2 < len(toks) and toks[j + 1] == "-":
                        delete.update(range(int(toks[j]), int(toks[j + 2]) + 1))
                        j += 3
                    else:
                        delete.add(int(toks[j]))
                        j += 1
                continue
        if in_verts:
            if key in ("material", "vertexboneweights_file", "vertexboneweights"):
                continue
            if key[0].isalpha():
                in_verts = False
            else:
                parts = line.split()
                if len(parts) == 1:
                    vi = int(parts[0])
                    maps.append((vi, vi, vi, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif len(parts) >= 9:
                    maps.append(tuple(int(parts[k]) for k in range(3)) + tuple(float(parts[k]) for k in range(3, 9)))
                continue
    return obj_name, scale, maps, delete


def fit_mhclo(base_verts, mhclo_path):
    obj_name, scale, maps, delete = parse_mhclo(mhclo_path)
    def axis_size(key, axis):
        a, b, denom = scale[key]
        return abs(base_verts[a][axis] - base_verts[b][axis]) / denom
    sx, sy, sz = axis_size("x_scale", 0), axis_size("y_scale", 1), axis_size("z_scale", 2)
    fitted = []
    for v1, v2, v3, w1, w2, w3, ox, oy, oz in maps:
        p = [0.0, 0.0, 0.0]
        for w, vi in ((w1, v1), (w2, v2), (w3, v3)):
            for k in range(3):
                p[k] += w * base_verts[vi][k]
        # MHCLO offsets are MakeHuman Y-up: x, y, z.
        p[0] += ox * sx
        p[1] += oy * sy
        p[2] += oz * sz
        fitted.append(tuple(p))
    return obj_name, fitted, maps, delete


def pack_influences(influ_list, head_bone):
    merged = {}
    for bi, w in influ_list:
        merged[bi] = merged.get(bi, 0.0) + w
    inf = sorted(merged.items(), key=lambda t: -t[1])[:4]
    if not inf:
        inf = [(head_bone, 1.0)]
    total = sum(w for _, w in inf) or 1.0
    while len(inf) < 4:
        inf.append((0, 0.0))
    joints = [j for j, _ in inf]
    weights = [w / total for _, w in inf]
    return joints, weights


def prepare_texture(src, dest, size=1024):
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        "ffmpeg", "-y", "-i", str(src),
        "-vf", f"scale={size}:{size}:force_original_aspect_ratio=decrease",
        str(dest),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dest.read_bytes()


def main():
    verts, faces = load_obj(SRC / "base.obj")
    skel = json.loads((SRC / "default.mhskel").read_text())
    weights = json.loads((SRC / "default_weights.mhw").read_text())
    assert skel.get("license") == "CC0" and weights.get("license") == "CC0"

    # MakeHuman units are decimetres, Y up, +Z forward. Convert to metres.
    def xyz(p):
        return (p[0] * 0.1, p[1] * 0.1, p[2] * 0.1)

    joints = {name: xyz(centroid(verts, ids)) for name, ids in skel["joints"].items()}
    bones = skel["bones"]

    # Parent-first bone order.
    order, seen = [], set()

    def visit(name):
        if name in seen or name not in bones:
            return
        parent = bones[name].get("parent")
        if parent:
            visit(parent)
        seen.add(name)
        order.append(name)

    for name in bones:
        if name in KEEP_BONES:
            visit(name)
    # visit() may pull parents; drop anything outside the kept set and reparent later.
    order = [name for name in order if name in KEEP_BONES]
    index = {name: i for i, name in enumerate(order)}

    # Bind pose: bone origin at its head, local offset from parent head.
    heads = {name: joints[bones[name]["head"]] for name in order}
    children = {name: [] for name in order}
    roots = []
    for name in order:
        parent = kept_ancestor(bones[name].get("parent"), bones) if bones[name].get("parent") else None
        if parent in index and parent != name:
            children[parent].append(name)
        else:
            roots.append(name)

    # Per-vertex influences from MakeHuman weights (vertex index -> list of (bone, w)).
    influ = [[] for _ in verts]
    folded = {}
    for bone, pairs in weights["weights"].items():
        target = bone if bone in index else kept_ancestor(bone, bones)
        if target not in index:
            continue
        folded.setdefault(target, []).extend(pairs)
    for bone, pairs in folded.items():
        for vid, w in pairs:
            if 0 <= vid < len(influ) and w > 0:
                influ[vid].append((index[bone], float(w)))

    head_bone = index.get("head", 0)

    def dominant_name(vid):
        if not influ[vid]:
            return ""
        bi = max(influ[vid], key=lambda t: t[1])[0]
        return order[bi]

    garments = [
        ("Shirt", ASSETS / "shirts/clothes/elvs_crude_t-shirt_male/elvs_crude_t-shirt_male.mhclo",
         None, [0.16, 0.42, 0.40, 1], 0.78, False),
        ("Shorts", ASSETS / "pants/clothes/cortu_jeans_shorts/cortu_jeans_shorts.mhclo",
         ASSETS / "pants/clothes/cortu_jeans_shorts/jean_shorts_diff.png", [1, 1, 1, 1], 0.78, False),
        ("Socks", ASSETS / "socks/clothes/joepal_crude_high_socks/joepal_crude_high_socks.mhclo",
         None, [0.95, 0.95, 0.93, 1], 0.7, False),
        ("Shoes", ASSETS / "system/clothes/shoes05/shoes05.mhclo",
         ASSETS / "system/clothes/shoes05/shoes05_diffuse.png", [1, 1, 1, 1], 0.55, False),
        ("Hair", ASSETS / "system/hair/short02/short02.mhclo",
         ASSETS / "system/hair/short02/short02_diffuse.png", [1, 1, 1, 1], 0.88, True),
        ("Brows", ASSETS / "system/eyebrows/eyebrow006/eyebrow006.mhclo",
         ASSETS / "system/eyebrows/eyebrow006/eyebrow006.png", [1, 1, 1, 1], 0.7, True),
        ("Eyes", ASSETS / "system/eyes/low-poly/low-poly.mhclo",
         ASSETS / "system/eyes/materials/brown_eye.png", [1, 1, 1, 1], 0.28, False),
    ]
    fitted = []
    delete = set()
    for name, mhclo, tex, color, rough, cutout in garments:
        if not mhclo.exists():
            raise SystemExit(f"missing clothing asset {mhclo}")
        obj_name, pts, maps, deleted = fit_mhclo(verts, mhclo)
        obj_path = mhclo.parent / obj_name
        fitted.append({
            "name": name, "pts": pts, "maps": maps, "obj": obj_path,
            "tex": tex, "color": color, "rough": rough, "cutout": cutout,
        })
        delete |= deleted

    body_m = [xyz(p) for p in verts]
    shirt_m = [xyz(p) for p in fitted[0]["pts"]]
    shorts_m = [xyz(p) for p in fitted[1]["pts"]]

    def near_any(point, cloud, limit):
        lx, ly, lz = point
        lim2 = limit * limit
        for x, y, z in cloud:
            dx, dy, dz = lx - x, ly - y, lz - z
            if dx * dx + dy * dy + dz * dz <= lim2:
                return True
        return False

    hidden = set(delete)
    for vid, p in enumerate(body_m):
        bone = dominant_name(vid)
        if bone.startswith(("neck", "head")) or "lowerarm" in bone or bone.startswith("wrist"):
            continue
        if near_any(p, shirt_m, 0.07) and not bone.startswith(("lowerleg", "foot", "upperleg", "pelvis")):
            hidden.add(vid)
        elif near_any(p, shorts_m, 0.07) and ("upperleg" in bone or bone.startswith("pelvis") or bone == "root" or bone.startswith("spine")):
            hidden.add(vid)
        elif bone.startswith("spine") and near_any(p, shirt_m, 0.09):
            hidden.add(vid)
        elif (bone.startswith("pelvis") or bone == "root" or bone.startswith("spine")) and shorts_m:
            # Close the waist and seat even where the low-poly shorts sit off the skin.
            sy = [q[1] for q in shorts_m]
            if min(sy) - 0.01 <= p[1] <= max(sy) + 0.02 and abs(p[0]) < 0.16:
                hidden.add(vid)

    faces = [f for f in faces if not (f[0] in hidden and f[1] in hidden and f[2] in hidden)]

    # Collect used vertices and build a compact mesh. The blank helper eyes are left out.
    used = sorted({i for f in faces for i in f[:3]})
    remap = {src: i for i, src in enumerate(used)}

    positions, normals, joints_a, weights_a = [], [], [], []
    # Accumulate normals on the compact vertices.
    acc = [[0.0, 0.0, 0.0] for _ in used]
    body_idx, eye_idx = [], []
    for a, b, c, group in faces:
        ia, ib, ic = remap[a], remap[b], remap[c]
        pa, pb, pc = xyz(verts[a]), xyz(verts[b]), xyz(verts[c])
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for i in (ia, ib, ic):
            acc[i][0] += nx
            acc[i][1] += ny
            acc[i][2] += nz
        (eye_idx if group.startswith("helper-") else body_idx).extend((ia, ib, ic))

    for src, dst in remap.items():
        p = xyz(verts[src])
        positions.extend(p)
        n = acc[dst]
        ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        normals.extend((n[0] / ln, n[1] / ln, n[2] / ln))
        merged = {}
        for bi, w in influ[src]:
            merged[bi] = merged.get(bi, 0.0) + w
        inf = sorted(merged.items(), key=lambda t: -t[1])[:4]
        if not inf:
            inf = [(head_bone, 1.0)]
        total = sum(w for _, w in inf) or 1.0
        while len(inf) < 4:
            inf.append((0, 0.0))
        joints_a.extend(j for j, _ in inf)
        weights_a.extend(w / total for _, w in inf)

    # Inverse bind matrices: inverse of bind world translation (rotation is identity).
    ibm = []
    for name in order:
        x, y, z = heads[name]
        ibm.extend((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1))

    # Node transforms: local translation from parent head.
    nodes = []
    for name in order:
        parent = kept_ancestor(bones[name].get("parent"), bones) if bones[name].get("parent") else None
        hx, hy, hz = heads[name]
        if parent in index and parent != name:
            px, py, pz = heads[parent]
            trans = [hx - px, hy - py, hz - pz]
        else:
            trans = [hx, hy, hz]
        node = {"name": name, "translation": trans}
        kids = [index[c] for c in children[name]]
        if kids:
            node["children"] = kids
        nodes.append(node)

    # Mesh node + armature roots. Skeleton root nodes are those without a kept parent.
    mesh_node = len(nodes)
    nodes.append({"name": "HumanMesh", "mesh": 0, "skin": 0})
    scene_nodes = [mesh_node] + [index[r] for r in roots]

    def align(n):
        return (4 - (n % 4)) % 4

    bin_parts = []
    views = []
    accessors = []

    def add_view(data, target=None):
        raw = data if isinstance(data, (bytes, bytearray)) else data
        offset = sum(len(p) for p in bin_parts)
        pad = align(offset)
        if pad:
            bin_parts.append(b"\x00" * pad)
            offset += pad
        bin_parts.append(raw)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    def f32(seq):
        return struct.pack("<" + "f" * len(seq), *seq)

    def u16(seq):
        return struct.pack("<" + "H" * len(seq), *seq)

    def u32(seq):
        return struct.pack("<" + "I" * len(seq), *seq)

    pos_view = add_view(f32(positions), 34962)
    nrm_view = add_view(f32(normals), 34962)
    jnt_view = add_view(u16(joints_a), 34962)
    wgt_view = add_view(f32(weights_a), 34962)
    body_view = add_view(u32(body_idx), 34963)
    ibm_view = add_view(f32(ibm))

    xs, ys, zs = positions[0::3], positions[1::3], positions[2::3]
    accessors.append({"bufferView": pos_view, "componentType": 5126, "count": len(used), "type": "VEC3",
                      "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]})
    accessors.append({"bufferView": nrm_view, "componentType": 5126, "count": len(used), "type": "VEC3"})
    accessors.append({"bufferView": jnt_view, "componentType": 5123, "count": len(used), "type": "VEC4"})
    accessors.append({"bufferView": wgt_view, "componentType": 5126, "count": len(used), "type": "VEC4"})
    accessors.append({"bufferView": body_view, "componentType": 5125, "count": len(body_idx), "type": "SCALAR"})
    accessors.append({"bufferView": ibm_view, "componentType": 5126, "count": len(order), "type": "MAT4"})

    gltf = {
        "asset": {"version": "2.0", "generator": "Groundies MakeHuman CC0 builder",
                  "copyright": "MakeHuman base mesh, skeleton and weights, CC0 1.0"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{
            "name": "Human",
            "primitives": [
                {"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}, "indices": 4, "material": 0},
            ],
        }],
        "materials": [
            {"name": "Skin", "pbrMetallicRoughness": {"baseColorFactor": [0.82, 0.62, 0.50, 1], "metallicFactor": 0, "roughnessFactor": 0.58}},
        ],
        "skins": [{"name": "HumanRig", "joints": list(range(len(order))), "inverseBindMatrices": 5, "skeleton": index[roots[0]]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": 0}],
        "images": [],
        "textures": [],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
    }

    tex_dir = Path("/tmp/mh-tex")
    for garment in fitted:
        obj_verts, obj_uvs, obj_faces = load_cloth_obj(garment["obj"])
        if len(garment["pts"]) != len(obj_verts):
            raise SystemExit(f"{garment['name']} vertex count {len(garment['pts'])} != obj {len(obj_verts)}")
        # Split corners so each OBJ uv stays with its vertex.
        corner_index = {}
        c_pos, c_nrm, c_uv, c_jnt, c_wgt, c_idx = [], [], [], [], [], []
        acc_n = []

        def corner(vi, ti):
            key = (vi, ti)
            if key in corner_index:
                return corner_index[key]
            dst = len(corner_index)
            corner_index[key] = dst
            p = xyz(garment["pts"][vi])
            c_pos.extend(p)
            c_nrm.extend((0.0, 0.0, 0.0))
            acc_n.append([0.0, 0.0, 0.0])
            if ti is not None and 0 <= ti < len(obj_uvs):
                u, v = obj_uvs[ti]
                c_uv.extend((u, 1.0 - v))
            else:
                c_uv.extend((0.0, 0.0))
            mapped = garment["maps"][vi]
            blended = []
            for w, src in ((mapped[3], mapped[0]), (mapped[4], mapped[1]), (mapped[5], mapped[2])):
                if 0 <= src < len(influ):
                    blended.extend((bi, ww * w) for bi, ww in influ[src])
            # Shorts sit on the hips. Spine bones are re-aimed up the torso, which
            # shears a waistband weighted to them.
            if garment["name"] == "Shorts":
                # Spine aiming shears a waistband, so the waist stays on the root.
                # Keep the original thigh weights so the legs of the shorts stay smooth.
                hip = index.get("root", 0)
                blended = [(hip if order[bi].startswith("spine") else bi, ww) for bi, ww in blended]
            joints, ww = pack_influences(blended, head_bone)
            c_jnt.extend(joints)
            c_wgt.extend(ww)
            return dst

        for (a, ta), (b, tb), (c, tc) in obj_faces:
            ia, ib, ic = corner(a, ta), corner(b, tb), corner(c, tc)
            pa = c_pos[ia * 3:ia * 3 + 3]
            pb = c_pos[ib * 3:ib * 3 + 3]
            pc = c_pos[ic * 3:ic * 3 + 3]
            ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            for i in (ia, ib, ic):
                acc_n[i][0] += nx
                acc_n[i][1] += ny
                acc_n[i][2] += nz
            c_idx.extend((ia, ib, ic))
        inflate = {"Shirt": 0.008, "Shorts": 0.012, "Socks": 0.004, "Shoes": 0.002}.get(garment["name"], 0.0)
        for i, n in enumerate(acc_n):
            ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
            nx, ny, nz = n[0] / ln, n[1] / ln, n[2] / ln
            c_nrm[i * 3:i * 3 + 3] = (nx, ny, nz)
            if inflate:
                c_pos[i * 3] += nx * inflate
                c_pos[i * 3 + 1] += ny * inflate
                c_pos[i * 3 + 2] += nz * inflate
        # Drop the shirt hem and lift the shorts waist so the side and seat stay covered.
        if garment["name"] == "Shirt":
            for i in range(len(c_pos) // 3):
                if c_pos[i * 3 + 1] < 0.24:
                    c_pos[i * 3 + 1] -= 0.04
        if garment["name"] == "Shorts":
            for i in range(len(c_pos) // 3):
                if c_pos[i * 3 + 1] > 0.08:
                    c_pos[i * 3 + 1] += 0.025

        def add_accessor(raw, component, typ, count, target, minmax=None):
            view = add_view(raw, target)
            acc = {"bufferView": view, "componentType": component, "count": count, "type": typ}
            if minmax:
                acc["min"], acc["max"] = minmax
            accessors.append(acc)
            return len(accessors) - 1

        nverts = len(c_pos) // 3
        xs, ys, zs = c_pos[0::3], c_pos[1::3], c_pos[2::3]
        attrs = {
            "POSITION": add_accessor(f32(c_pos), 5126, "VEC3", nverts, 34962, ([min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)])),
            "NORMAL": add_accessor(f32(c_nrm), 5126, "VEC3", nverts, 34962),
            "JOINTS_0": add_accessor(u16(c_jnt), 5123, "VEC4", nverts, 34962),
            "WEIGHTS_0": add_accessor(f32(c_wgt), 5126, "VEC4", nverts, 34962),
        }
        if garment["tex"]:
            attrs["TEXCOORD_0"] = add_accessor(f32(c_uv), 5126, "VEC2", nverts, 34962)
        prim = {"attributes": attrs, "indices": add_accessor(u32(c_idx), 5125, "SCALAR", len(c_idx), 34963), "material": len(gltf["materials"])}
        gltf["meshes"][0]["primitives"].append(prim)
        mat = {
            "name": garment["name"],
            "pbrMetallicRoughness": {
                "baseColorFactor": garment["color"],
                "metallicFactor": 0,
                "roughnessFactor": garment["rough"],
            },
        }
        if garment["tex"]:
            png = prepare_texture(garment["tex"], tex_dir / (garment["name"] + ".png"), 1024 if garment["name"] != "Brows" else 512)
            view = add_view(png)
            gltf["images"].append({"bufferView": view, "mimeType": "image/png", "name": garment["name"]})
            gltf["textures"].append({"sampler": 0, "source": len(gltf["images"]) - 1})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(gltf["textures"]) - 1}
        if garment["cutout"]:
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.35
            mat["doubleSided"] = True
        gltf["materials"].append(mat)
        print(f"  {garment['name']}: {nverts} verts, {len(c_idx)//3} tris")

    if not gltf["images"]:
        gltf.pop("images"); gltf.pop("textures"); gltf.pop("samplers")

    blob = b"".join(bin_parts)
    gltf["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * align(len(js))
    blob += b"\x00" * align(len(blob))
    total = 12 + 8 + len(js) + 8 + len(blob)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON"))
        f.write(js)
        f.write(struct.pack("<I4s", len(blob), b"BIN\x00"))
        f.write(blob)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes), verts {len(used)}, bones {len(order)}, body tris {len(body_idx)//3}")


if __name__ == "__main__":
    main()
