"""Export a Groundies content pack from a finished Modal job.

Each confirmed hit becomes a folder PickleClip can import:

  hit-01/vertical.mp4   1080x1920 crop of the source clip, zoomed on the hitter
  hit-01/teach.mp4      teaching-look 3D reel of the same hit
  hit-01/split.mp4      source crop stacked over the teaching reel
  hit-01/caption.txt    suggested caption from the shot table
  hit-01/shot.json      the shot-table row, with face angle only when it is trustworthy
  pack.json             index of every hit

Usage:
  python pipeline/content_pack.py <job folder> [output folder]
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT_W, OUT_H = 1080, 1920


def _shot_npz(folder):
    for p in (os.path.join(folder, "shot.npz"), os.path.join(folder, "out", "shot.npz")):
        if os.path.exists(p):
            return p
    return None


def _hits_from(folder):
    path = os.path.join(folder, "shots.json")
    if not os.path.exists(path):
        return []
    try:
        events = json.load(open(path)).get("events", [])
    except Exception:
        return []
    return [e for e in events if e.get("event") == "hit"]


def find_hit_folders(job):
    """Return [(hit folder, clip path, hit events)] for a clip-mode job or a hits-first job."""
    plan = os.path.join(job, "plan.json")
    found = []
    if os.path.exists(plan):
        for w in json.load(open(plan)).get("windows", []):
            d = os.path.join(job, w["dir"])
            clip = os.path.join(d, "clip.mp4")
            hits = _hits_from(d)
            if os.path.exists(clip) and hits and _shot_npz(d):
                found.append((d, clip, hits))
        return found
    clip = os.path.join(job, "clip.mp4")
    hits = _hits_from(job)
    if os.path.exists(clip) and hits:
        found.append((job, clip, hits))
    return found


def face_trustworthy(folder, hit):
    """Face angle is only quoted on a close-up, where the paddle outline is long enough to read."""
    pic = os.path.join(folder, "shots_from_picture.json")
    if "face_confidence" in hit and hit["face_confidence"] not in ("good", "likely"):
        return None                                   # the reading was withheld (0.7.0 on): never fall back to the older number
    face = hit.get("face_deg")
    outline = hit.get("outline_len_px", hit.get("face_outline_px"))
    if os.path.exists(pic):
        try:
            rows = json.load(open(pic)).get("shots", [])
            if rows and face is None and "face_deg" in rows[0]:
                face = rows[0]["face_deg"]
        except Exception:
            pass
    if face is None or outline is None:
        return None
    if float(outline) < 80:
        return None
    return int(round(float(face)))


def caption_for(folder, hit):
    wing = hit.get("wing") or ""
    if "unclear" in wing:
        wing = ""
    shot = hit.get("shot") or "hit"
    title = " ".join(x for x in (wing, shot) if x).strip()
    lines = [title[:1].upper() + title[1:] if title else "Pickleball hit"]
    facts = []
    if hit.get("speed_mph") is not None:
        conf = hit.get("speed_confidence")
        facts.append(f"{int(hit['speed_mph'])} mph" + ("" if conf in (None, "good") else " (estimate)"))
    if hit.get("contact_height"):
        facts.append(str(hit["contact_height"]))
    if hit.get("launch_deg") is not None:
        facts.append(f"launch {int(hit['launch_deg'])}°")
    if hit.get("peak_height_m") is not None:
        facts.append(f"peak {hit['peak_height_m']} m")
    face = face_trustworthy(folder, hit)
    if face is not None:
        facts.append(f"paddle face {abs(face)}° {'open' if face >= 0 else 'closed'}")
    if facts:
        lines.append(" · ".join(facts))
    try:
        import mechanics
        mech = mechanics.caption_bits(hit)
    except Exception:
        mech = []
    if mech:
        lines.append(" · ".join(mech))
    lines.append("")
    lines.append("What do you see in this swing?")
    lines.append("#pickleball #pickleballtips #slowmotion")
    voice = title or "Watch the contact"
    if hit.get("speed_mph") is not None:
        voice += f". The ball leaves at {int(hit['speed_mph'])} miles an hour."
    if mech:
        voice += " " + ", ".join(mech) + "."
    return "\n".join(lines), voice, face


def _hitter_box(folder, frame):
    npz = _shot_npz(folder)
    if not npz:
        return None
    Z = np.load(npz)
    boxes = Z["boxes"]
    P, T = boxes.shape[0], boxes.shape[1]
    i = int(np.clip(frame, 0, T - 1))
    # Prefer the player whose box is tallest near the hit; hits-first jobs usually keep only the hitter.
    heights = [boxes[p, i, 3] - boxes[p, i, 1] for p in range(P)]
    p = int(np.argmax(heights))
    return boxes[p, i]


def write_vertical(clip, folder, frame, out):
    cap = cv2.VideoCapture(clip)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    box = _hitter_box(folder, frame)
    if box is None:
        cx, cy, bw, bh = W / 2, H / 2, W, H
    else:
        x0, y0, x1, y1 = [float(v) for v in box]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw, bh = max(40, x1 - x0), max(40, y1 - y0)
    crop_h = min(H, max(bh * 1.35, W * 16 / 9 * 0.55))
    crop_w = crop_h * 9 / 16
    if crop_w > W:
        crop_w = W
        crop_h = min(H, crop_w * 16 / 9)
    x = int(np.clip(cx - crop_w / 2, 0, max(0, W - crop_w)))
    y = int(np.clip(cy - crop_h / 2, 0, max(0, H - crop_h)))
    cw, ch = int(crop_w) // 2 * 2, int(crop_h) // 2 * 2
    cap.release()
    vf = f"crop={cw}:{ch}:{x}:{y},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-vf", vf,
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                    "-movflags", "+faststart", out], check=True)


def write_split(vertical, teach, out):
    # Source crop on top, teaching reel below, both already 9:16 so each half is 1080x960.
    filt = (
        f"[0:v]scale={OUT_W}:{OUT_H // 2}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H // 2},setsar=1[top];"
        f"[1:v]scale={OUT_W}:{OUT_H // 2}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H // 2},setsar=1[bot];"
        f"[top][bot]vstack=inputs=2[v]"
    )
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", vertical, "-i", teach,
                    "-filter_complex", filt, "-map", "[v]", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                    "-movflags", "+faststart", out], check=True)


def export_pack(job, out_dir=None):
    out_dir = out_dir or os.path.join(job, "content-pack")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    hits_out = []
    n = 0
    for folder, clip, hits in find_hit_folders(job):
        for hit in hits:
            n += 1
            name = f"hit-{n:02d}"
            dest = os.path.join(out_dir, name)
            os.makedirs(dest)
            frame = int(hit.get("frame", 0))
            vertical = os.path.join(dest, "vertical.mp4")
            write_vertical(clip, folder, frame, vertical)
            teach = os.path.join(dest, "teach.mp4")
            try:
                import teach_render
                teach_render.render_video(folder, clip, teach)
            except Exception as e:
                open(os.path.join(dest, "teach_error.txt"), "w").write(str(e)[:400])
                teach = None
            hd = None
            if os.environ.get("GROUNDIES_HD") == "1":
                hd = os.path.join(dest, "hd.mp4")
                try:
                    import hd_render
                    hd_render.render_hit(folder, clip, hd)
                except Exception as e:
                    open(os.path.join(dest, "hd_error.txt"), "w").write(str(e)[:400])
                    hd = None
            split = None
            if teach and os.path.exists(teach):
                split = os.path.join(dest, "split.mp4")
                write_split(vertical, teach, split)
            caption, voice, face = caption_for(folder, hit)
            open(os.path.join(dest, "caption.txt"), "w").write(caption + "\n")
            row = dict(hit)
            if face is None:
                row.pop("face_deg", None)
                row["face_angle"] = "omitted: not reliable on this clip"
            else:
                row["face_deg"] = face
                row["face_angle"] = "included: close-up outline"
            json.dump(row, open(os.path.join(dest, "shot.json"), "w"), indent=1)
            hits_out.append(dict(
                id=name,
                folder=name,
                caption=caption,
                voice=voice,
                files=dict(vertical=f"{name}/vertical.mp4",
                           teach=f"{name}/teach.mp4" if teach else None,
                           hd=f"{name}/hd.mp4" if hd else None,
                           split=f"{name}/split.mp4" if split else None,
                           caption=f"{name}/caption.txt",
                           shot=f"{name}/shot.json"),
            ))
    pack = dict(format="groundies-content-pack", version=1, hits=hits_out)
    json.dump(pack, open(os.path.join(out_dir, "pack.json"), "w"), indent=1)
    zip_path = out_dir.rstrip("/") + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, out_dir))
    return out_dir, zip_path, hits_out


if __name__ == "__main__":
    job = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else None
    folder, zpath, hits = export_pack(job, out)
    print(json.dumps(dict(folder=folder, zip=zpath, hits=len(hits))))
