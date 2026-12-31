"""HD content reel for one Modal hit: Blender studio render of the SAM 3D Body mesh.

    python pipeline/hd_render.py <clip folder> [out.mp4]
    python pipeline/hd_render.py --compare <folder A> <folder B> [out.mp4]
    python pipeline/hd_render.py --stills <clip folder> <out dir>

Reads shot.npz. Does not find hits and does not refit the body. Intended for
hits the owner exports as content, or when the HD toggle is on: a full 60 fps
1080x1920 Cycles/Eevee clip is extra GPU time on top of the analysis.

Motion blur is off. Contact frames keep the measured pose.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hd_overlay import (H_OUT, W_OUT, apply_single, callout_plan, compose_compare,
                        draw_joint_callout, joint_uv)
from hd_scene import (blender_coords, classify_clothes, flatten_face, inflate_clothes,
                      load_hit)

OUT_FPS = 60


def clip_fps(clip, fallback=30.0):
    if not clip or not os.path.exists(clip):
        return float(fallback)
    cap = cv2.VideoCapture(clip)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return fps if fps > 1.0 else float(fallback)


def slow_factor(folder):
    """Half speed unless the upload was already marked slow motion."""
    for p in (os.path.join(folder, "params.json"),
              os.path.join(os.path.dirname(folder.rstrip("/")), "params.json")):
        if os.path.exists(p):
            try:
                if json.load(open(p)).get("slowmo"):
                    return 1.0
            except Exception:
                pass
    return 2.0


def find_blender():
    env = os.environ.get("GROUNDIES_BLENDER")
    if env and os.path.exists(env):
        return env
    for p in ("blender", "/usr/local/bin/blender", "/opt/blender/blender"):
        found = shutil.which(p) if os.path.basename(p) == p else (p if os.path.exists(p) else None)
        if found:
            return found
    return None


def _prepare_draw_mesh(scene):
    """Keep the study scene body. Colours already come from the video."""
    motion = scene["motion"]
    motion["verts_draw"] = motion["verts"]
    return scene


def _write_scene_npz(scene, path, frames=None, W=W_OUT, H=H_OUT):
    m = scene["motion"]
    verts = m.get("verts_draw", m["verts"])
    payload = dict(
        verts=verts.astype(np.float32),
        faces=scene["faces"].astype(np.int32),
        keypoints=m["keypoints"].astype(np.float32),
        Gw=m["Gw"].astype(np.float32),
        Aw=m["Aw"].astype(np.float32),
        Nw=m["Nw"].astype(np.float32),
        ball=m["ball"].astype(np.float32),
        W=np.int32(W), H=np.int32(H),
        Mw=scene["Mw"].astype(np.float32),
    )
    if scene.get("cols") is not None:
        payload["cols"] = np.asarray(scene["cols"], np.float32)
    if scene.get("cam_eye") is not None:
        payload["cam_eye"] = np.asarray(scene["cam_eye"], np.float32)
    if scene.get("centre") is not None:
        payload["centre"] = np.asarray(scene["centre"], np.float32)
    if frames is not None:
        payload["frames"] = np.asarray(frames, np.int32)
    np.savez_compressed(path, **payload)


def _run_blender(scene_npz, frame_dir, timeout=3600):
    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender is not installed; HD reel needs a headless Blender")
    os.makedirs(frame_dir, exist_ok=True)
    script = os.path.join(HERE, "hd_blender.py")
    env = os.environ.copy()
    cmd = [blender, "-b", "-P", script, "--", scene_npz, frame_dir]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "blender failed")[-2000:])
    return r


def _encode(frame_dir, out, n, fps=OUT_FPS):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", os.path.join(frame_dir, "o%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
           "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    return out


def _joint_uv_from_blender(raw_dir, i, joint, hand):
    path = os.path.join(raw_dir, "joints_2d.json")
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    if i >= len(rows):
        return None
    idx = {"shoulder": 6 if hand != "left" else 5,
           "knee": 12 if hand != "left" else 11,
           "wrist": 41 if hand != "left" else 62,
           "elbow": 8 if hand != "left" else 7,
           "hip": 10 if hand != "left" else 9}.get(joint, 41)
    if idx >= len(rows[i]):
        return None
    u, v, z = rows[i][idx]
    if z < 0:
        return None
    return np.array([u, v], float)


def _overlay_frames(scene, raw_dir, out_dir, cam, plan):
    os.makedirs(out_dir, exist_ok=True)
    keys = scene["motion"]["keypoints"]
    n = len(keys)
    hand = scene.get("hand", "right")
    written = 0
    from hd_overlay import chrome_layer, stamp_bgra, draw_joint_callout, apply_single
    stamp = chrome_layer(plan)
    png = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    for i in range(n):
        src = os.path.join(raw_dir, f"f{i:04d}.png")
        if not os.path.exists(src):
            continue
        img = cv2.imread(src)
        if img is None:
            continue
        if img.shape[1] != W_OUT or img.shape[0] != H_OUT:
            img = cv2.resize(img, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
        uv = _joint_uv_from_blender(raw_dir, i, plan.get("joint", "wrist"), hand)
        if uv is None:
            apply_single(img, plan, keys[i], cam, hand=hand, show_callout=True)
        else:
            stamp_bgra(img, stamp)
            draw_joint_callout(img, uv, plan.get("pill", "CONTACT"), active=True)
        cv2.imwrite(os.path.join(out_dir, f"o{written:04d}.png"), img, png)
        written += 1
    return written


def render_hit(folder, clip=None, out=None, stills_dir=None, frames=None, src_fps=None):
    t0 = time.time()
    clip = clip or os.path.join(folder, "clip.mp4")
    if src_fps is None:
        src_fps = clip_fps(clip, 30.0)
    slow = slow_factor(folder)
    scene = load_hit(folder, clip, src_fps=src_fps, slow=slow)
    _prepare_draw_mesh(scene)
    work = os.path.join(folder, "hd_work")
    os.makedirs(work, exist_ok=True)
    scene_npz = os.path.join(work, "scene.npz")
    n_all = len(scene["motion"]["verts"])
    if frames is None:
        frames = list(range(n_all))
    _write_scene_npz(scene, scene_npz, frames=frames)
    raw = os.path.join(work, "raw")
    if os.path.isdir(raw):
        shutil.rmtree(raw)
    _run_blender(scene_npz, raw)
    cam = json.load(open(os.path.join(raw, "camera.json")))
    plan = callout_plan(scene.get("hit"), two_handed=scene.get("two_handed"), contact=scene.get("contact"))
    plan["half_speed"] = slow > 1.01
    over = os.path.join(work, "over")
    if os.path.isdir(over):
        shutil.rmtree(over)
    # Overlay uses the subset: remap keypoints to rendered frames.
    sub = dict(scene)
    sub["motion"] = dict(scene["motion"])
    sub["motion"]["keypoints"] = scene["motion"]["keypoints"][frames]
    if scene["motion"]["contact_out"] is not None:
        try:
            sub["motion"]["contact_out"] = frames.index(scene["motion"]["contact_out"])
        except ValueError:
            sub["motion"]["contact_out"] = None
    n = _overlay_frames(sub, raw, over, cam, plan)
    out = out or os.path.join(folder, "hd.mp4")
    if n:
        _encode(over, out, n)
    if stills_dir:
        os.makedirs(stills_dir, exist_ok=True)
        picks = [0, n // 2, max(0, n - 1)]
        if sub["motion"]["contact_out"] is not None:
            picks.append(int(sub["motion"]["contact_out"]))
        for i in sorted(set(picks)):
            p = os.path.join(over, f"o{i:04d}.png")
            if os.path.exists(p):
                shutil.copy(p, os.path.join(stills_dir, f"hd_{i:04d}.png"))
    elapsed = time.time() - t0
    rend = {}
    rp = os.path.join(raw, "render.json")
    if os.path.exists(rp):
        rend = json.load(open(rp))
    timing = dict(seconds=round(elapsed, 2), frames=n, fps=OUT_FPS,
                  seconds_per_frame=round(elapsed / max(n, 1), 3),
                  engine=rend.get("engine"), device=rend.get("device"),
                  compute=rend.get("compute"), samples=rend.get("samples"),
                  gpu_name=rend.get("gpu_name"), src_fps=src_fps, slow=slow,
                  half_speed=slow > 1.01, blender=find_blender())
    json.dump(timing, open(os.path.join(folder, "hd_timing.json"), "w"), indent=1)
    return out, timing, scene, plan


def render_compare(folder_a, folder_b, out=None, src_fps=30.0, frames=None):
    t0 = time.time()
    a = load_hit(folder_a, src_fps=src_fps)
    b = load_hit(folder_b, src_fps=src_fps)
    _prepare_draw_mesh(a)
    _prepare_draw_mesh(b)
    # Line up at contact: trim both to the same length around contact.
    def window(scene, half=40):
        c = scene["motion"]["contact_out"] or len(scene["motion"]["verts"]) // 2
        n = len(scene["motion"]["verts"])
        return list(range(max(0, c - half), min(n, c + half + 1)))

    fa = frames or window(a)
    fb = frames or window(b)
    n = min(len(fa), len(fb))
    fa, fb = fa[:n], fb[:n]
    work = os.path.join(folder_a, "hd_compare_work")
    os.makedirs(work, exist_ok=True)
    _write_scene_npz(a, os.path.join(work, "a.npz"), frames=fa, W=540, H=1920)
    _write_scene_npz(b, os.path.join(work, "b.npz"), frames=fb, W=540, H=1920)
    raw_a, raw_b = os.path.join(work, "raw_a"), os.path.join(work, "raw_b")
    for d in (raw_a, raw_b):
        if os.path.isdir(d):
            shutil.rmtree(d)
    _run_blender(os.path.join(work, "a.npz"), raw_a)
    _run_blender(os.path.join(work, "b.npz"), raw_b)
    cam_a = json.load(open(os.path.join(raw_a, "camera.json")))
    cam_b = json.load(open(os.path.join(raw_b, "camera.json")))
    plan_a = callout_plan(a.get("hit"), two_handed=a.get("two_handed"))
    plan_b = callout_plan(b.get("hit"), two_handed=b.get("two_handed"))
    title = dict(kicker="WHAT EACH STYLE GIVES", title="THE CONTACT")
    over = os.path.join(work, "over")
    os.makedirs(over, exist_ok=True)
    for i in range(n):
        la = cv2.imread(os.path.join(raw_a, f"f{i:04d}.png"))
        rb = cv2.imread(os.path.join(raw_b, f"f{i:04d}.png"))
        if la is None or rb is None:
            continue
        # Per-panel callouts before the shared chrome.
        ka = a["motion"]["keypoints"][fa[i]]
        kb = b["motion"]["keypoints"][fb[i]]
        cam_a_p = dict(cam_a, W=la.shape[1], H=la.shape[0])
        cam_b_p = dict(cam_b, W=rb.shape[1], H=rb.shape[0])
        draw_joint_callout(la, joint_uv(ka, cam_a_p, plan_a.get("joint", "wrist"), a.get("hand", "right")),
                           plan_a.get("pill", "CONTACT"), active=False)
        draw_joint_callout(rb, joint_uv(kb, cam_b_p, plan_b.get("joint", "wrist"), b.get("hand", "right")),
                           plan_b.get("pill", "CONTACT"), active=True)
        canvas = compose_compare(la, rb, plan_a, plan_b, title)
        cv2.imwrite(os.path.join(over, f"o{i:04d}.png"), canvas)
    out = out or os.path.join(folder_a, "hd_compare.mp4")
    _encode(over, out, n)
    timing = dict(seconds=round(time.time() - t0, 2), frames=n, fps=OUT_FPS)
    json.dump(timing, open(os.path.join(folder_a, "hd_compare_timing.json"), "w"), indent=1)
    return out, timing


def render_stills(folder, out_dir, clip=None, src_fps=None):
    clip = clip or os.path.join(folder, "clip.mp4")
    if src_fps is None:
        src_fps = clip_fps(clip, 30.0)
    scene = load_hit(folder, clip, src_fps=src_fps, slow=slow_factor(folder))
    n = len(scene["motion"]["verts"])
    c = scene["motion"]["contact_out"] or n // 2
    frames = sorted(set([0, max(0, c - 8), c, min(n - 1, c + 8), n - 1]))
    out = os.path.join(folder, "hd_preview.mp4")
    return render_hit(folder, clip, out, stills_dir=out_dir, frames=frames, src_fps=src_fps)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--compare":
        a, b = sys.argv[2], sys.argv[3]
        dest = sys.argv[4] if len(sys.argv) > 4 else None
        path, timing = render_compare(a, b, dest)
        print(json.dumps(dict(out=path, **timing)))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--stills":
        folder = sys.argv[2]
        dest = sys.argv[3] if len(sys.argv) > 3 else os.path.join(folder, "hd_stills")
        path, timing, _, _ = render_stills(folder, dest)
        print(json.dumps(dict(out=path, stills=dest, **timing)))
    else:
        folder = sys.argv[1] if len(sys.argv) > 1 else "."
        clip = sys.argv[2] if len(sys.argv) > 2 else None
        dest = sys.argv[3] if len(sys.argv) > 3 else None
        path, timing, _, _ = render_hit(folder, clip, dest)
        print(json.dumps(dict(out=path, **timing)))
