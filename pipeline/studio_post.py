"""Studio reel, second half: words over the rendered frames, a hold at contact, and the video file.

Only numbers the breakdown already trusts are shown. A reading that the hit's own entry marks as withheld or
unclear is left off rather than drawn, and if the paddle was not seen at contact the reel says so.
"""
import glob, json, os, subprocess
import numpy as np

INK = (234, 242, 255); DIM = (157, 180, 214); AMBER = (255, 178, 56); PANEL = (16, 35, 63); EDGE = (44, 74, 120)
FONTS = ["/usr/share/fonts/truetype/inter/Inter-Bold.ttf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]


def font(px):
    from PIL import ImageFont
    for p in FONTS:
        if os.path.exists(p):
            return ImageFont.truetype(p, px)
    return ImageFont.load_default()


def readouts(e):
    """(label, value) pairs worth showing for one hit entry of shots.json. Nothing withheld, nothing rough."""
    out = []
    if not e:
        return out
    if e.get("speed_mph") is not None:
        out.append(("Ball speed", f"{round(float(e['speed_mph']))} mph"))
    elif e.get("peak_hand_speed_mph") is not None and e.get("hand_speed_is_real") and float(e["peak_hand_speed_mph"]) >= 8:
        out.append(("Peak hand speed", f"{round(float(e['peak_hand_speed_mph']))} mph"))      # below a brisk walk it is noise, not a swing speed
    side = "right" if (e.get("arm_hand") or e.get("hand")) != "left" else "left"       # the knee on the hitting side
    k = e.get(f"knee_{side}_deg")
    if k is not None and e.get("knee_confidence", "ok") == "ok":
        out.append((f"{side.capitalize()} knee", f"{round(float(k))}\u00b0 bent"))
    if e.get("wrist_extension_deg") is not None and not e.get("arm_withheld") and not e.get("wrist_forearm_rough"):
        w = float(e["wrist_extension_deg"]); out.append(("Wrist", "neutral" if abs(w) < 8 else f"{round(abs(w))}\u00b0 {'back' if w > 0 else 'forward'}"))
    if e.get("contact_height_cm") is not None and e.get("contact_height_confidence") == "ok":
        out.append(("Contact height", f"{round(float(e['contact_height_cm']))} cm"))
    return out[:3]


def face_chip(e):
    """Words for the paddle-face chip, or None when the breakdown does not trust its face reading."""
    if e and e.get("face_deg") is not None and e.get("face_confidence") == "good" and e.get("face_word"):
        return f"{round(abs(float(e['face_deg'])))}\u00b0 {e['face_word']}"
    return None


def title_for(e):
    if not e:
        return "The swing"
    w = e.get("wing"); s = e.get("shot")
    if s in (None, "swing"):
        return f"{w.capitalize()} swing" if w else "The swing"
    return f"{w.capitalize()} {s}" if w else str(s).capitalize()


def compose(frames_dir, out_mp4, event=None, meta=None, fps=60, hold_s=1.3, slow_label=None):
    from PIL import Image, ImageDraw
    files = sorted(glob.glob(f"{frames_dir}/f*.png"))
    if not files:
        raise RuntimeError("no rendered frames")
    meta = meta or {}; hit = int(meta.get("hit_out", len(files) // 2)) - int(meta.get("first_all", 0))
    W, H = Image.open(files[0]).size; s = W / 1080.0
    chip = face_chip(event); cards = readouts(event); title = title_for(event)
    carried = set(meta.get("paddle_carried_out", [])); note = None
    if not meta.get("paddle", True):
        note = "Paddle not seen in this swing, so it is not drawn"
    elif meta.get("hit_out") in carried:
        note = "Paddle not seen at contact: carried with the hand"
    tmp = f"{frames_dir}/_c"; os.makedirs(tmp, exist_ok=True)
    f_brand, f_sub, f_title, f_chip, f_lab, f_val, f_note = [font(int(px * s)) for px in (38, 30, 84, 44, 26, 50, 24)]

    def draw(im, k, held):
        d = ImageDraw.Draw(im, "RGBA")
        d.text((68 * s, 84 * s), "groundies", font=f_brand, fill=INK)
        lab = slow_label or "Half speed"; tw = d.textlength(lab, font=f_sub); d.text((W - 68 * s - tw, 90 * s), lab, font=f_sub, fill=DIM)
        d.text((68 * s, 190 * s), title, font=f_title, fill=INK)
        phase = "Contact" if held or abs(k - hit) <= 2 else ("Into the ball" if k < hit else "Follow-through")
        d.text((68 * s, 296 * s), phase, font=f_sub, fill=AMBER if phase == "Contact" else DIM)
        if chip and (held or abs(k - hit) <= 10):
            tw = d.textlength(chip, font=f_chip); x0 = W - 68 * s - tw - 56 * s; y0 = 420 * s
            d.rounded_rectangle((x0, y0, W - 68 * s, y0 + 88 * s), radius=44 * s, fill=AMBER)
            d.text((x0 + 28 * s, y0 + 16 * s), chip, font=f_chip, fill=(26, 18, 3))
            d.text((x0 + 4 * s, y0 - 40 * s), "Paddle face", font=f_lab, fill=DIM)
        if cards:
            x0, x1, y0, y1 = 60 * s, W - 60 * s, H - 250 * s, H - 80 * s
            d.rounded_rectangle((x0, y0, x1, y1), radius=40 * s, fill=PANEL + (235,), outline=EDGE, width=max(1, int(2 * s)))
            cw = (x1 - x0 - 40 * s) / len(cards)
            for i, (a, b) in enumerate(cards):
                d.text((x0 + 36 * s + i * cw, y0 + 32 * s), a, font=f_lab, fill=DIM); d.text((x0 + 36 * s + i * cw, y0 + 76 * s), b, font=f_val, fill=INK)
        if note:
            d.text((68 * s, H - 60 * s), note, font=f_note, fill=DIM)
        return im

    n = 0; seq = []
    for k, p in enumerate(files):
        reps = 1 + (int(round(hold_s * fps)) if k == hit else 0)
        im = draw(Image.open(p).convert("RGB"), k, False); q = f"{tmp}/{n:05d}.png"; im.save(q, compress_level=1); seq.append(q); n += 1
        if reps > 1:
            held = draw(Image.open(p).convert("RGB"), k, True)
            for _ in range(reps - 1):
                q = f"{tmp}/{n:05d}.png"; held.save(q, compress_level=1); n += 1
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-preset", "medium",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4], capture_output=True, text=True)
    for q in glob.glob(f"{tmp}/*.png"):
        os.remove(q)
    if r.returncode != 0 or not os.path.exists(out_mp4):
        raise RuntimeError("encode failed: " + r.stderr[-300:])
    return dict(frames=n, fps=fps, seconds=round(n / fps, 2), title=title, face=chip, cards=cards, note=note)


if __name__ == "__main__":
    import sys
    ev = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    print(compose(sys.argv[1], sys.argv[2], ev))
