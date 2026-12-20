#!/usr/bin/env python3
"""Build models/human.glb from the MakeHuman CC0 base mesh, skeleton and weights.

Sources (not committed):
  base.obj, default.mhskel, default_weights.mhw
  from https://github.com/makehumancommunity/makehuman
  licence: CC0 1.0
"""
import json, math, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mh")
OUT = ROOT / "models" / "human.glb"

KEEP_GROUPS = {"body", "helper-l-eye", "helper-r-eye"}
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

    # Collect used vertices and build a compact mesh. Body and eyes stay separate primitives.
    used = sorted({i for f in faces for i in f[:3]})
    remap = {src: i for i, src in enumerate(used)}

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

    head_bone = index.get("head", 0)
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
    eye_view = add_view(u32(eye_idx), 34963)
    ibm_view = add_view(f32(ibm))

    xs, ys, zs = positions[0::3], positions[1::3], positions[2::3]
    accessors.append({"bufferView": pos_view, "componentType": 5126, "count": len(used), "type": "VEC3",
                      "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]})
    accessors.append({"bufferView": nrm_view, "componentType": 5126, "count": len(used), "type": "VEC3"})
    accessors.append({"bufferView": jnt_view, "componentType": 5123, "count": len(used), "type": "VEC4"})
    accessors.append({"bufferView": wgt_view, "componentType": 5126, "count": len(used), "type": "VEC4"})
    accessors.append({"bufferView": body_view, "componentType": 5125, "count": len(body_idx), "type": "SCALAR"})
    accessors.append({"bufferView": eye_view, "componentType": 5125, "count": len(eye_idx), "type": "SCALAR"})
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
                {"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}, "indices": 5, "material": 1},
            ],
        }],
        "materials": [
            {"name": "Skin", "pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.57, 0.46, 1], "metallicFactor": 0, "roughnessFactor": 0.62}},
            {"name": "Eye", "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.93, 0.94, 1], "metallicFactor": 0, "roughnessFactor": 0.25}},
        ],
        "skins": [{"name": "HumanRig", "joints": list(range(len(order))), "inverseBindMatrices": 6, "skeleton": index[roots[0]]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": 0}],
    }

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
