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


FACE_AGREE = 12.0                                            # degrees the reading and the drawn paddle may differ and still share a picture


def face_chip(e, meta=None):
    """Words for the paddle-face chip, or None when the breakdown does not trust its face reading, or when the paddle
    drawn under the chip would contradict it: the reading chose the other of the fit's two possible turns
    (face_matches_drawn false), the paddle at contact is carried rather than fitted, or its drawn tilt from upright
    is more than FACE_AGREE degrees from the number."""
    if not (e and e.get("face_deg") is not None and e.get("face_confidence") == "good" and e.get("face_word")):
        return None
    if e.get("face_matches_drawn") is False:
        return None
    if meta:
        if meta.get("hit_out") is not None and meta.get("hit_out") in set(meta.get("paddle_carried_out", [])):
            return None
        drawn = meta.get("face_tilt_drawn_deg")
        if drawn is not None and abs(abs(float(e["face_deg"])) - float(drawn)) > FACE_AGREE:
            return None
    return f"{round(abs(float(e['face_deg'])))}\u00b0 {e['face_word']}"


def pick_event(events, frame, tol=4):
    """The hit entry of a clip's shots.json that belongs to the swing drawn: the one nearest the scene's own contact
    frame, and no further than `tol` frames from it. None otherwise: a reel with no numbers is better than a reel
    with another swing's numbers. (Taking 'the n-th hit' went wrong whenever a clip had a swing the ball tracker did
    not confirm, a hit whose 3D scene failed, or more hits than scenes.) frame None (older scene files that do not
    say where they start): only a clip with exactly one hit can be matched."""
    hits = [e for e in events or [] if e.get("event") == "hit" and e.get("frame") is not None]
    if frame is None:
        return hits[0] if len(hits) == 1 else None
    near = [(abs(int(e["frame"]) - int(frame)), k) for k, e in enumerate(hits) if abs(int(e["frame"]) - int(frame)) <= tol]
    return hits[min(near)[1]] if near else None


def speed_label(src_fps, sub, out_fps):
    """What to call the reel's speed. Each video frame becomes `sub` drawn frames shown at out_fps. With the video's
    real frame rate unknown (slow-motion footage whose speed could not be worked out) no figure is claimed."""
    if not src_fps or not sub or not out_fps:
        return "Slow motion"
    slow = float(sub) * float(src_fps) / float(out_fps)
    if abs(slow - 1) < 0.08:
        return "Real speed"
    if slow < 1:
        return f"{1 / slow:.1f}\u00d7 faster".replace(".0", "")
    return {2: "Half speed", 4: "Quarter speed"}.get(round(slow) if abs(slow - round(slow)) < 0.08 else 0, f"{slow:.0f}\u00d7 slower" if slow >= 9.5 else f"{slow:.1f}\u00d7 slower".replace(".0", ""))


STALE_S = 180                                                # a reel whose status has not moved for this long has stopped (the worker writes every 10 s)


def status_view(st, now, has_video):
    """What the page is told about a reel, from its status file. A container that is shut down part-way leaves the
    file saying 'rendering' for ever; that is reported as failed so the page stops waiting and offers another try."""
    if not st:
        return {"state": "none"}
    if st.get("state") == "rendering" and now - float(st.get("updated", 0)) > STALE_S:
        return dict(st, state="failed", error="the studio stopped before the reel was finished. Tap the button to try again")
    if st.get("state") == "done" and not has_video:
        return dict(st, state="failed", error="the finished reel is missing. Tap the button to make it again")
    return st


def title_for(e):
    if not e:
        return "The swing"
    w = e.get("wing"); s = e.get("shot")
    w = w if w in ("forehand", "backhand") else None          # "side unclear" is a reading, not a name for the shot
    if s in (None, "swing"):
        return f"{w.capitalize()} swing" if w else "The swing"
    return f"{w.capitalize()} {s}" if w else str(s).capitalize()


def notes_for(event, meta):
    """(lines shown through the whole reel, line shown only while the paddle on screen is carried). Each says what is
    estimated or missing in the picture above it."""
    meta = meta or {}; fixed = []; carried_line = None
    carried = set(meta.get("paddle_carried_out", []))
    if not meta.get("paddle", True):
        fixed.append("Paddle not seen in this swing, so it is not drawn")
    else:
        if meta.get("hit_out") in carried:
            fixed.append("Paddle not seen at contact: its angle there is a guess from the hand")
        if carried:
            carried_line = "Paddle not seen here: carried with the hand, angle estimated"
    why = meta.get("ball_why") or ""
    if meta.get("ball"):
        fixed.append("Ball: direction from the video, distance estimated")
    elif why.startswith("the ball's track"):
        fixed.append("Ball not drawn: its track does not meet the paddle at this contact")
    if event and (event.get("unconfirmed") or event.get("ball_seen") is False):
        fixed.append("The ball was not seen at the paddle: contact is where the swing says")
    return fixed[:2], carried_line


def compose(frames_dir, out_mp4, event=None, meta=None, fps=60, hold_s=1.3, slow_label=None):
    from PIL import Image, ImageDraw
    files = sorted(glob.glob(f"{frames_dir}/f*.png"))
    if not files:
        raise RuntimeError("no rendered frames")
    meta = meta or {}; hit = int(meta.get("hit_out", len(files) // 2)) - int(meta.get("first_all", 0))
    W, H = Image.open(files[0]).size; s = W / 1080.0
    chip = face_chip(event, meta); cards = readouts(event); title = title_for(event)
    carried = set(k - int(meta.get("first_all", 0)) for k in meta.get("paddle_carried_out", [])); fixed, carried_line = notes_for(event, meta)
    doubt = bool((event and (event.get("unconfirmed") or event.get("ball_seen") is False)) or str(meta.get("ball_why") or "").startswith("the ball's track"))
    slow_label = slow_label or speed_label(meta.get("fps"), meta.get("sub"), fps)
    tmp = f"{frames_dir}/_c"; os.makedirs(tmp, exist_ok=True)
    f_brand, f_sub, f_title, f_chip, f_lab, f_val, f_note = [font(int(px * s)) for px in (38, 30, 84, 44, 26, 50, 24)]

    def draw(im, k, held):
        d = ImageDraw.Draw(im, "RGBA")
        d.text((68 * s, 84 * s), "groundies", font=f_brand, fill=INK)
        lab = slow_label; tw = d.textlength(lab, font=f_sub); d.text((W - 68 * s - tw, 90 * s), lab, font=f_sub, fill=DIM)
        ft = f_title; px = 84
        while d.textlength(title, font=ft) > W - 136 * s and px > 40:      # a long name is set smaller, never cut off
            px -= 6; ft = font(int(px * s))
        d.text((68 * s, 190 * s), title, font=ft, fill=INK)
        at = held or abs(k - hit) <= 2
        phase = ("Contact, not confirmed" if doubt else "Contact") if at else ("Into the ball" if k < hit else "Follow-through")
        d.text((68 * s, 296 * s), phase, font=f_sub, fill=AMBER if at else DIM)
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
        lines = ([carried_line] if carried_line and k in carried and not (fixed and fixed[0].startswith("Paddle not seen at contact") and at) else []) + fixed
        for i, line in enumerate(lines[:2]):
            d.text((68 * s, H - (70 - 34 * i) * s), line, font=f_note, fill=DIM)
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
                        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4], capture_output=True, text=True, timeout=600)
    for q in glob.glob(f"{tmp}/*.png"):
        os.remove(q)
    if r.returncode != 0 or not os.path.exists(out_mp4):
        raise RuntimeError("encode failed: " + r.stderr[-300:])
    return dict(frames=n, fps=fps, seconds=round(n / fps, 2), title=title, face=chip, cards=cards, note=" ".join(l + "." for l in fixed) or None,
                speed=slow_label, contact_confirmed=not doubt)


if __name__ == "__main__":
    import sys
    ev = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    print(compose(sys.argv[1], sys.argv[2], ev))
