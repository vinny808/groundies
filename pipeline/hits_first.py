"""Hits first: find every hit from the ball alone (CPU, cheap), then spend GPU time only around those moments.

  plan   track the ball over the whole video, pick out likely hits, and cut a short clip around each one
  merge  after the GPU step and shots.py / render.py have run on each clip: one shot table and one reel

Usage:  python hits_first.py plan  <video> <job folder> [players per hit: 1 = hitter only (default), up to 4]
        python hits_first.py flights <job folder> <video>     (after shots.py has run on each clip)
        python hits_first.py merge <job folder>               (after render.py has run on each clip)
"""
import sys, os, json, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ball_track as BT

BEFORE = 22        # frames kept before a hit: the wind-up
AFTER_MAX = 60     # frames kept after it: follow-through and the start of the ball's flight


SHORT_CLIP = 12 * 30     # frames: a clip this short is analysed whole when no hit is confirmed



def redrawable(d, summary):
    """True when a finished whole-video job has no video although the GPU step saved a followed player for it."""
    import glob, os
    return bool(summary.get("mode") == "hits" and summary.get("no_video") and glob.glob(f"{d}/w[0-9][0-9]/shot.npz")
                and os.path.exists(f"{d}/plan.json"))

def fallback_window(T, events, ball=None):
    """One window covering the biggest remaining swing when no hit was confirmed."""
    T = int(T)
    if T <= SHORT_CLIP:
        f = max(0, T // 2)
        if events:
            f = int(max(events, key=lambda e: e.get("change", 0))["frame"])
        return dict(f0=0, f1=max(0, T - 1), hits=[int(np.clip(f, 0, max(0, T - 1)))], unconfirmed=True)
    if events:
        f = int(max(events, key=lambda e: e.get("change", 0))["frame"])
    elif ball is not None and np.isfinite(ball[:, 0]).any():
        f = int(np.nanargmax(np.r_[0, np.hypot(np.diff(np.nan_to_num(ball[:, 0])), np.diff(np.nan_to_num(ball[:, 1])))]))
    else:
        f = T // 2
    f0 = max(0, f - BEFORE); f1 = min(T - 1, f + AFTER_MAX)
    return dict(f0=f0, f1=f1, hits=[f], unconfirmed=True)


def likely_hits(events, s, ball=None, size=None):
    """Moments worth a look on the GPU. Three kinds of evidence, any one is enough:
      1. a sharp change in the ball's path that is not a plain floor bounce;
      2. a "bounce" whose sideways direction reverses (a low ball hit back up looks like a bounce otherwise);
      3. the ball vanishing or appearing in the middle of the picture (it is often lost at the paddle).
    False alarms are cheap: the GPU step drops any moment with no player near the ball before doing real work.
    Returns a list of dicts with at least "frame"."""
    out = []
    for e in events:
        a = np.array(e["v_before"], float); b = np.array(e["v_after"], float); na = float(np.hypot(*a)); nb = float(np.hypot(*b))
        if max(na, nb) > 150 * s:          # a jump across the picture is two different things joined up
            continue
        if e["kind"] == "bounce":
            keeps_going = a[0] * b[0] > 0 and 0.4 < abs(b[0]) / (abs(a[0]) + 1e-6) < 1.3
            if keeps_going or abs(a[0]) < 2 * s:      # carries on the same way sideways: a floor bounce
                # A paddle hit can look like a bounce and keep going the same way sideways. Keep it
                # when the ball is well above the floor in the picture: a floor bounce sits low.
                y = None if ball is None or size is None else ball[e["frame"], 1]
                if y is not None and np.isfinite(y) and y < 0.80 * size[1] and e.get("change", 0) >= 8 * s:
                    out.append(dict(frame=e["frame"], why="upward strike above the floor"))
                continue
            out.append(dict(frame=e["frame"], why="bounce that reverses"))
            continue
        if min(na, nb) < 1.2 * s or max(na, nb) < 4 * s:      # the ball does not start from rest or stop dead
            continue
        out.append(dict(frame=e["frame"], why="sharp change"))
    if ball is not None and size is not None:
        W, H = size; v = np.isfinite(ball[:, 0]); T = len(v); runs = []; st = None
        for i in range(T + 1):
            x = i < T and v[i]
            if x and st is None: st = i
            if not x and st is not None: runs.append((st, i - 1)); st = None
        runs = [r for r in runs if r[1] - r[0] >= 3]          # a one- or two-frame blip is not the ball coming back
        inside = lambda p: 0.04 * W < p[0] < 0.96 * W and 0.04 * H < p[1] < 0.96 * H
        for k, (r0, r1) in enumerate(runs):
            if r1 - r0 < 9:
                continue
            gap_after = (runs[k + 1][0] - r1 - 1) if k + 1 < len(runs) else T - 1 - r1
            gap_before = (r0 - runs[k - 1][1] - 1) if k > 0 else r0
            moved = float(np.hypot(*(ball[r1] - ball[r1 - 8]))) > 12 * s           # it was travelling, not sitting still
            if gap_after >= 6 and r1 < T - 8 and inside(ball[r1]) and moved:
                out.append(dict(frame=int(r1 + 2), why="ball vanished"))
            moved0 = float(np.hypot(*(ball[r0 + 8] - ball[r0]))) > 12 * s
            if gap_before >= 6 and r0 > 8 and inside(ball[r0]) and moved0:
                out.append(dict(frame=int(max(0, r0 - 2)), why="ball appeared"))
    out.sort(key=lambda e: e["frame"]); merged = []
    for e in out:
        if merged and e["frame"] - merged[-1]["frame"] <= 12:
            merged[-1]["why"] += " + " + e["why"]
            continue
        merged.append(dict(e))
    return merged


def plan(video, job, players=1, progress=lambda msg: None, scout=False, everyone=False):
    os.makedirs(job, exist_ok=True)
    progress('Finding every hit: tracking the ball')
    import cv2
    cap = cv2.VideoCapture(video); T = int(cap.get(7)); W = int(cap.get(3)); H = int(cap.get(4)); cap.release()
    s = W / 1280.0
    np.savez("/tmp/_empty.npz", boxes=np.zeros((0, T, 4), np.float32))
    _, ball, keep, C, pan = BT.run(video, "/tmp/_empty.npz")
    T = len(C)
    events, _ = BT.events(ball, C, np.zeros((0, T, 4, 4), bool), s)
    hits = likely_hits(events, s, ball, (W, H))
    frames_all = sorted(e["frame"] for e in events)
    wins = []
    fallback = False
    for e in hits:
        f = e["frame"]
        if not any(np.isfinite(ball[g, 0]) for g in range(max(0, f - 6), min(T, f + 7))):
            continue
        nxt = [g for g in frames_all if g > f + 8]
        f1 = min(T - 1, f + AFTER_MAX, (nxt[0] + 3) if nxt else T - 1)
        f1 = max(f1, min(T - 1, f + 20))
        f0 = max(0, f - BEFORE)
        if wins and f0 <= wins[-1]["f1"] + 5:                       # too close to the previous one: one clip covers both
            wins[-1]["f1"] = max(wins[-1]["f1"], f1); wins[-1]["hits"].append(f)
        else:
            wins.append(dict(f0=f0, f1=f1, hits=[f]))
    if scout:
        # The user tapped a player. Their hits are found from their own swing, not from the ball (loose balls on a court
        # fool the ball tracker). First the whole stretch is cut into short pieces at half the frame rate; the GPU
        # follows the tapped player through each, and swing_plan() then cuts the real clips around their swings.
        wins = [dict(f0=a0, f1=min(T - 1, a0 + SCOUT_LEN - 1), hits=[], step=SCOUT_STEP) for a0 in range(0, T, SCOUT_LEN)]
        wins = [w for w in wins if w["f1"] - w["f0"] >= 12]
        progress(f"Cutting the video into {len(wins)} pieces to follow your player")
        for k, w in enumerate(wins):
            w["focus"] = None; d = f"{job}/s{k:02d}"; os.makedirs(d, exist_ok=True); w["dir"] = f"s{k:02d}"
            json.dump([], open(f"{d}/hints.json", "w"))
        _cut_many(video, [(w["f0"], w["f1"], f"{job}/{w['dir']}/clip.mp4", SCOUT_STEP) for w in wins])
        np.savez(f"{job}/ball.npz", ball=ball, C=np.array(C))
        p = dict(video_frames=T, size=[W, H], players=players, ball_frames=int(np.isfinite(ball[:, 0]).sum()), scout=True, everyone=bool(everyone),
                 bounces=[e["frame"] for e in events if e["kind"] == "bounce"], windows=wins,
                 gpu_frames=int(sum((w["f1"] - w["f0"] + 1) // SCOUT_STEP for w in wins)))
        json.dump(p, open(f"{job}/plan.json", "w"), indent=1)
        return p
    if not wins:
        # No likely hit: still analyse the clip rather than stopping with a blank page. A short clip is
        # the whole stretch; a longer one is a window around the strongest remaining ball-path change.
        wins = [fallback_window(T, events, ball)]
        fallback = True
        progress('No hit confirmed from the ball: analysing the swing anyway')
    progress(f'Cutting a clip around each of {len(wins)} likely hits')
    for k, w in enumerate(wins):
        f = w["hits"][0]
        near = [g for g in range(max(0, f - 6), min(T, f + 7)) if np.isfinite(ball[g, 0])]       # the ball may be lost right at the hit
        g = min(near, key=lambda q: abs(q - f)) if near else None
        w["focus"] = None if fallback else ([int(f - w["f0"]), float(ball[g, 0]), float(ball[g, 1])] if g is not None else None)
        if fallback:
            w["unconfirmed"] = True
        d = f"{job}/w{k:02d}"; os.makedirs(d, exist_ok=True); w["dir"] = f"w{k:02d}"
        json.dump([int(x - w["f0"]) for x in w["hits"]], open(f"{d}/hints.json", "w"))
        if fallback:
            open(f"{d}/unconfirmed", "w").write("1")
    _cut_many(video, [(w["f0"], w["f1"], f"{job}/{w['dir']}/clip.mp4", 1) for w in wins])
    np.savez(f"{job}/ball.npz", ball=ball, C=np.array(C))
    p = dict(video_frames=T, size=[W, H], players=players, ball_frames=int(np.isfinite(ball[:, 0]).sum()),
             bounces=[e["frame"] for e in events if e["kind"] == "bounce"], windows=wins, fallback=fallback,
             gpu_frames=int(sum(w["f1"] - w["f0"] + 1 for w in wins)))
    json.dump(p, open(f"{job}/plan.json", "w"), indent=1)
    return p


_ENC = ["-r", "30", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"]
CUT_TOGETHER = 4    # clips written in one reading of the video. Each is its own encoder: six at once at 2346 x 1320 took 2.2 GB, one 0.5 GB


def _pick(f0, f1, step=1):
    return f"between(n\\,{f0}\\,{f1})" + (f"*not(mod(n-{f0}\\,{step}))" if step > 1 else "")


def _cut(video, f0, f1, out, step=1):
    """Frames f0..f1 of the video as a clip of their own; with step 2, every other frame."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vf", f"select='{_pick(f0, f1, step)}',setpts=N/30/TB"] + _ENC + [out], check=True)


def _cut_many(video, cuts):
    """The clips _cut would make, for cuts = [(f0, f1, out, step)], reading the video once for every CUT_TOGETHER of
    them instead of once each. _cut reads the whole video to find its frames, so eight clips of a 33-second video took
    75 seconds one by one and 35 this way on two cores; when the swings' clips are cut, every GPU of the job is waiting.
    Anything going wrong with a shared reading falls back to cutting its clips one by one."""
    for i in range(0, len(cuts), CUT_TOGETHER):
        part = cuts[i:i + CUT_TOGETHER]
        try:
            if len(part) < 2 or not os.path.exists(video):
                raise ValueError("one by one")
            n = len(part)
            graph = f"[0:v]split={n}" + "".join(f"[i{j}]" for j in range(n)) + ";" + ";".join(
                f"[i{j}]select='{_pick(f0, f1, step)}',setpts=N/30/TB[o{j}]" for j, (f0, f1, out, step) in enumerate(part))
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-filter_complex", graph]
            for j, (f0, f1, out, step) in enumerate(part):
                cmd += ["-map", f"[o{j}]"] + _ENC + [out + ".part.mp4"]
            subprocess.run(cmd, check=True)
            for f0, f1, out, step in part:
                os.replace(out + ".part.mp4", out)
        except Exception:
            for f0, f1, out, step in part:
                try:
                    os.remove(out + ".part.mp4")
                except OSError:
                    pass
                _cut(video, f0, f1, out, step)


SCOUT_LEN = 120     # frames of the video in one scouting piece (4 seconds)
SCOUT_STEP = 2      # the scout looks at every other frame
SWING_MIN = 1.5     # metres a second: a wrist moving slower than this, relative to the hips, is not a swing (real-speed video).
#                     Low on purpose: dinks and blocks are short strokes, and the body model at half frame rate reads slow
#                     (on the one real drill clip tried, 95% of frames were under 2.2 and the fastest was 5.6).
SWING_APART = 18    # frames: two swings are at least this far apart
SWING_AFTER = 34    # frames kept after a swing's fastest moment
CLIP_MAX = 200      # frames: neighbouring swings share a clip until it would grow past this


def find_swings(speed, fps_real=30.0):
    """Frames where the paddle hand is at its fastest in a swing. speed: the hand's speed relative to the hips for
    every frame (metres a second if fps_real is known, else per video-second of slow motion; NaN where unknown).
    A swing is a local peak that stands out: at least 0.4 of the clip's own fast swings (the middle one of its three
    fastest peaks, each well above the clip's usual level), and on
    real-speed video at least SWING_MIN. Slow-motion video has no known speeds, so only the first rule applies."""
    s = np.asarray(speed, float); ok = np.isfinite(s)
    if ok.sum() < 10:
        return []
    s = np.interp(np.arange(len(s)), np.where(ok)[0], s[ok]); s = np.convolve(np.pad(s, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    near = np.convolve(ok.astype(float), np.ones(5), mode="same") > 0            # a measured frame within two frames
    usual = float(np.median(s))                                                   # most of a clip is not swinging
    tops = [i for i in range(1, len(s) - 1) if near[i] and s[i] > 1.3 * usual and s[i] == s[max(0, i - SWING_APART):i + SWING_APART + 1].max()]
    if tops:
        best = np.sort([s[i] for i in tops])[::-1][:3]                           # the clip's own fast swings
        bar = 0.4 * float(np.median(best))
        if fps_real:
            bar = max(bar, SWING_MIN)
        peaks = [i for i in tops if s[i] >= bar]
    else:
        peaks = []
    out = []
    for i in peaks:                                    # a flat top can give two equal neighbours: keep one
        if not out or i - out[-1] >= SWING_APART:
            out.append(int(i))
    if not out and len(s) <= SHORT_CLIP:
        # A short clip can be almost all swing, so there is no quiet "usual" level for a peak to stand out from.
        # Keep the fastest frame when it is still a real swing.
        i = int(np.nanargmax(s))
        if 0 < i < len(s) - 1 and (not fps_real or s[i] >= SWING_MIN):
            out.append(i)
    return out


def wrist_speeds(job, p, sel=None):
    """Both wrists of the followed player through the whole stretch, from the scouting pieces' shot.npz.
    Returns (speed, where): speed[frame, hand] relative to the hips, per video-second (hand 0 right, 1 left), and
    where[frame, hand] the wrist's place in the picture; NaN where the player was not followed.
    The pieces are joined before the speed is taken, so a swing that straddles two pieces is read like any other
    (each piece on its own gave a one-sided, halved reading at its first and last frame)."""
    T = p["video_frames"]; rel = np.full((T, 2, 3), np.nan); wr = np.full((T, 2, 2), np.nan)
    for w in p["windows"]:
        f = f"{job}/{w['dir']}/shot.npz"
        if not os.path.exists(f):
            continue
        q = 0 if sel is None else sel.get(w["dir"])           # which of the piece's people (sel: piece -> index), default the first
        if q is None:
            continue
        Z = np.load(f, allow_pickle=True); K = Z["pred_keypoints_3d"][q].astype(float); K2 = Z["pred_keypoints_2d"][q].astype(float); st = w.get("step", 1)
        g = w["f0"] + np.arange(len(K)) * st; ok = g < T
        if "seen" in Z.files:                                  # out of the picture: the stored pose there is of nobody
            ok = ok & Z["seen"][q][:len(K)].astype(bool)
        rel[g[ok]] = (K[:, [41, 62]] - K[:, [9, 10]].mean(1, keepdims=True))[ok]            # both wrists, relative to the hips
        wr[g[ok], 0] = K2[ok, 41]; wr[g[ok], 1] = K2[ok, 62]
    sp = np.full((T, 2), np.nan)
    have = np.where(np.isfinite(rel).all((1, 2)))[0]
    if len(have) < 2:
        return sp, wr
    gap = np.diff(have); step = int(np.median(gap))
    for run in np.split(have, np.where(gap > 2 * step)[0] + 1):       # a stretch followed without a break
        if len(run) < 3:
            continue
        r = rel[run]; k = np.ones(3) / 3
        r = np.stack([[np.convolve(np.pad(r[:, h, c], 1, mode="edge"), k, mode="valid") for c in range(3)] for h in range(2)], 0).transpose(2, 0, 1)
        sp[run] = np.linalg.norm(np.gradient(r, run.astype(float), axis=0), axis=2) * 30.0      # per video-second
    return sp, wr


PLAYERS_MAX = 4     # following everyone: at most this many players
PLAYER_SHARE = 0.3  # a person seen in fewer than this share of the pieces is a passer-by, not a player
PLAYER_SIZE = 0.35  # a person under this share of the biggest player's height is on another court or in the stands.
#                     From one clip: the feeder across the net was 0.47 of the near player, people on the next court about 0.2.


def group_players(tracks, same, same_min):
    """tracks: one entry per person per scouting piece, dict(piece, idx, look, size). The same player in different
    pieces is recognised by their clothes (same(look, look) >= same_min); two people in one piece are never the same
    player. Returns players, biggest in the picture first: dict(sel={piece: idx}, size, look)."""
    players = []
    for t in sorted(tracks, key=lambda t: -t["size"]):
        if t["look"] is None:
            continue
        best = None
        for pl in players:
            if t["piece"] in pl["sel"]:
                continue
            s = same(t["look"], pl["look"])
            if s >= same_min and (best is None or s > best[0]):
                best = (s, pl)
        if best is None:
            players.append(dict(sel={t["piece"]: t["idx"]}, look=t["look"].copy(), sizes=[t["size"]], n=1))
        else:
            pl = best[1]; pl["sel"][t["piece"]] = t["idx"]; pl["look"] = (pl["look"] * pl["n"] + t["look"]) / (pl["n"] + 1); pl["n"] += 1; pl["sizes"].append(t["size"])
    for pl in players:
        pl["size"] = float(np.median(pl["sizes"]))
    return sorted(players, key=lambda pl: -pl["size"])


def scout_tracks(job, p):
    """Everyone followed in each scouting piece, with what they are wearing (who.look) and how big they are."""
    import cv2, who
    out = []
    for w in p["windows"]:
        d = f"{job}/{w['dir']}"
        if not os.path.exists(f"{d}/shot.npz"):
            continue
        Zs = np.load(f"{d}/shot.npz", allow_pickle=True); B = Zs["boxes"]; n = B.shape[1]; fr = {}
        inview = [np.where(Zs["seen"][q][:n])[0] if "seen" in Zs.files and Zs["seen"][q][:n].any() else np.arange(n) for q in range(B.shape[0])]
        wants = [sorted({int(v[0]), int(v[len(v) // 2]), int(v[-1])}) for v in inview]; want = sorted({k for ws in wants for k in ws})
        cap = cv2.VideoCapture(f"{d}/clip.mp4"); i = 0
        while i <= want[-1]:
            ok, x = cap.read()
            if not ok:
                break
            if i in want:
                fr[i] = x
            i += 1
        cap.release()
        for q in range(B.shape[0]):
            ls = [l for l in (who.look(fr[i], B[q, i]) for i in wants[q] if i in fr) if l is not None]
            out.append(dict(piece=w["dir"], idx=q, look=np.mean(ls, 0) if ls else None, size=float(np.median((B[q, :, 3] - B[q, :, 1])[inview[q]]))))
    return out


VIEW_BREAK = 12     # frames: the player unseen for longer than this has left the picture
VIEW_EDGE = 6       # frames: a swing this close to the end of a stretch of view belongs to it
CLIP_MIN = 24       # frames: a clip trimmed below this is widened within the time the player was in view
CLIP_WANT = 40      # frames: to this length, if they were in view that long
CLIP_LEAST = 14     # frames: under this there is too little to analyse, and the clip is left as it was


def view_runs(known):
    """The unbroken stretches (first, last frame) a player was followed for; breaks up to VIEW_BREAK are bridged."""
    known = np.asarray(known, int)
    if not len(known):
        return []
    cuts = np.where(np.diff(known) > VIEW_BREAK)[0]
    return list(zip(np.r_[known[0], known[cuts + 1]].tolist(), np.r_[known[cuts], known[-1]].tolist()))


def by_view(known, swings):
    """Swings grouped by the stretch of view they fall in, in order. A swing in no stretch is a group of its own."""
    runs = view_runs(known); groups = []; last = None
    for s in sorted(swings):
        r = next((k for k, (a, b) in enumerate(runs) if a - VIEW_EDGE <= s <= b + VIEW_EDGE), None)
        if r is not None and r == last:
            groups[-1].append(s)
        else:
            groups.append([s])
        last = r
    return groups


def in_view(known, f0, f1, swings):
    """Trim a clip [f0, f1] to the stretch the player was in the picture for. known: sorted frames where the player
    was followed. The stretch is the unbroken run (breaks up to VIEW_BREAK) that holds the clip's swings. A clip cut
    under CLIP_MIN is widened to CLIP_WANT within that stretch; it is left as it is when its swings are in no one
    stretch or the stretch is shorter than CLIP_LEAST."""
    known = np.asarray(known, int)
    if not len(known):
        return f0, f1
    for a, b in view_runs(known):
        if all(a - VIEW_EDGE <= s <= b + VIEW_EDGE for s in swings):      # a swing's fastest moment can fall just after the last sighting
            g0, g1 = max(f0, int(a)), min(f1, int(b))
            if g1 - g0 + 1 < CLIP_MIN:                  # cut short by the player leaving (or arriving): take more of the time they were there
                g0 = max(int(a), g1 - CLIP_WANT + 1); g1 = min(int(b), g0 + CLIP_WANT - 1)
            return (g0, g1) if g1 - g0 + 1 >= CLIP_LEAST else (f0, f1)
    return f0, f1


def swing_clips(swings, T):
    """A clip round each swing; neighbouring swings share one until it would grow past CLIP_MAX. No two clips share
    a frame, so no hit can be found twice."""
    wins = []
    for f in swings:
        f0 = max(0, f - BEFORE); f1 = min(T - 1, f + SWING_AFTER)
        if wins and f0 <= wins[-1]["f1"] + 5 and f1 - wins[-1]["f0"] < CLIP_MAX:
            wins[-1]["f1"] = f1; wins[-1]["hits"].append(f)
            continue
        if wins and f0 <= wins[-1]["f1"]:               # the last clip is full: end it before this swing and start afresh
            wins[-1]["f1"] = min(wins[-1]["f1"], max(wins[-1]["hits"][-1] + 4, f - 10)); f0 = wins[-1]["f1"] + 1
        wins.append(dict(f0=f0, f1=f1, hits=[f]))
    return wins


def swing_plan(job, video, fps_real=30.0, progress=lambda msg: None):
    """After scouting: find the tapped player's swings from their wrist speed, and replace the plan's scouting
    pieces with a clip around each swing (neighbouring swings share one). Returns the new plan.
    The plan also says how the scouting went (pieces, pieces the player was followed in, and why not in the others),
    so that "no swings" can be told from "your player was never found"."""
    import re, shutil
    p = json.load(open(f"{job}/plan.json")); T = p["video_frames"]
    followed = 0; missed = {}
    for w in p["windows"]:
        if os.path.exists(f"{job}/{w['dir']}/shot.npz"):
            followed += 1
            continue
        try:
            why = open(f"{job}/{w['dir']}/skip.txt").read().split("(")[0].strip()[:80] or "unknown"
        except OSError:
            why = "not analysed"
        missed[why] = missed.get(why, 0) + 1
    if p.get("everyone"):
        import who
        pls = [pl for pl in group_players(scout_tracks(job, p), who.same, who.SAME_MIN) if len(pl["sel"]) >= PLAYER_SHARE * max(1, followed)]
        pls = [pl for pl in pls if pl["size"] >= PLAYER_SIZE * pls[0]["size"]][:PLAYERS_MAX]       # people on other courts are small in the picture
        sels = [(f"Player {k + 1}", pl["sel"]) for k, pl in enumerate(pls)]
    else:
        sels = [(None, None)]
    wins = []; swings = []; hand = 0; per = {}
    for name, sel in sels:
        sp, wr = wrist_speeds(job, p, sel)
        # The faster wrist at each moment: the paddle can be in either hand, or both, and which hand is not known yet.
        both = np.where(np.isfinite(sp).all(1), np.nanmax(np.nan_to_num(sp, nan=-1.0), axis=1), np.nan)
        sw = find_swings(both, fps_real)
        lead = [int(np.nanargmax(np.nan_to_num(sp[max(0, f - 2):f + 3], nan=-1.0).max(0))) for f in sw]      # which wrist led each swing
        hand = int(round(np.mean(lead))) if lead else 0
        known = np.where(np.isfinite(wr[:, hand, 0]))[0]
        for w in [w for grp in by_view(known, sw) for w in swing_clips(grp, T)]:      # a clip never spans a stretch the player was out of the picture for
            w["f0"], w["f1"] = in_view(known, w["f0"], w["f1"], w["hits"])
            f = w["hits"][0]; g = known[np.argmin(np.abs(known - f))]; hw = lead[sw.index(f)]
            w["focus"] = [int(f - w["f0"]), float(wr[g, hw, 0]), float(wr[g, hw, 1])]      # the swinging hand: the GPU step follows whoever is there
            if name:
                w["who"] = name
            wins.append(w)
        swings += sw
        if name:
            per[name] = len(sw)
    wins.sort(key=lambda w: w["f0"]); swings = sorted(swings)
    if len(sels) == 1:                                 # one player's clips never share a frame, so no hit is found twice
        for a, b in zip(wins, wins[1:]):
            if b["f0"] <= a["f1"]:
                cut = max(a["hits"][-1] + 4, min(a["f1"], b["hits"][0] - 10)); a["f1"] = cut; b["f0"] = max(b["f0"], cut + 1)
    if not wins and followed:
        # No swing stood out. Still analyse the clip so the page is not blank: the whole stretch if it is short,
        # otherwise a window around the fastest wrist reading.
        sp, wr = wrist_speeds(job, p, None)
        both = np.where(np.isfinite(sp).all(1), np.nanmax(np.nan_to_num(sp, nan=-1.0), axis=1), np.nan)
        f = int(np.nanargmax(both)) if np.isfinite(both).any() else T // 2
        w = fallback_window(T, [dict(frame=f, change=1.0)], None)
        known = np.where(np.isfinite(wr[:, 0, 0]) | np.isfinite(wr[:, 1, 0]))[0]
        if len(known):
            g = known[np.argmin(np.abs(known - f))]
            hw = 0 if np.isfinite(wr[g, 0, 0]) else 1
            w["focus"] = [int(f - w["f0"]), float(wr[g, hw, 0]), float(wr[g, hw, 1])]
        wins = [w]; swings = [f]
    progress(f"Cutting a clip around each of {len(swings)} swings")
    for x in os.listdir(job):                          # nothing left over from an earlier, different cut may pass for a result
        if re.fullmatch(r"w\d+", x):
            shutil.rmtree(f"{job}/{x}", ignore_errors=True)
    for k, w in enumerate(wins):
        d = f"{job}/w{k:02d}"; os.makedirs(d, exist_ok=True); w["dir"] = f"w{k:02d}"
        last = max(0, w["f1"] - w["f0"] - 2)            # a swing's fastest moment can fall just past a clip trimmed to the player's time in view
        json.dump([int(min(max(x - w["f0"], 0), last)) for x in w["hits"]], open(f"{d}/hints.json", "w")); open(f"{d}/scouted", "w").write("1")
        if w.get("unconfirmed"):
            open(f"{d}/unconfirmed", "w").write("1")
    _cut_many(video, [(w["f0"], w["f1"], f"{job}/{w['dir']}/clip.mp4", 1) for w in wins])       # every GPU of the job waits for this: one reading of the video, not one per clip
    p.pop("scout", None)
    p.update(scouted=True, swings=[int(x) for x in swings], paddle_hand="right" if hand == 0 else "left", windows=wins, players_followed=per,
             scout_pieces=len(p["windows"]), scout_followed=followed, scout_missed=missed,
             scout_frames=p.get("gpu_frames", 0), gpu_frames=int(sum(w["f1"] - w["f0"] + 1 for w in wins)))
    json.dump(p, open(f"{job}/plan.json", "w"), indent=1)
    return p


def flights(job, video, fps_real=None):
    """Ball speed and landing for every confirmed hit, from the whole-video ball path (a hit's clip is too short to see
    where its ball ends up). Updates each clip's shots.json so the breakdown video can show the speed."""
    import cv2
    import shots as SH, speed as SP, fitball as FB
    p = json.load(open(f"{job}/plan.json")); z = np.load(f"{job}/ball.npz"); ball = z["ball"]; C = z["C"]; T = len(C); W, H = p["size"]
    Hm, corners, fr, ref = SH.find_court(video, T, "auto")
    info = dict(court_found=Hm is not None)
    if Hm is None:
        json.dump(info, open(f"{job}/camera.json", "w")); return info
    toref = lambda q, f: (C[ref] @ np.linalg.inv(C[f]) @ np.array([q[0], q[1], 1.0]))[:2]
    G, _, _ = SP.camera_from_court(Hm, W, H)
    wins = []; obs = []
    for w in p["windows"]:
        d = f"{job}/{w['dir']}"
        if not (os.path.exists(f"{d}/shot.npz") and os.path.exists(f"{d}/shots.json")):
            continue
        Z = np.load(f"{d}/shot.npz"); K2 = Z["pred_keypoints_2d"]; K3 = Z["pred_keypoints_3d"]; sj = json.load(open(f"{d}/shots.json"))
        wins.append((w, d, K2, K3, sj))
        for pl in range(K2.shape[0]):
            L = np.linalg.norm(K3[pl, :, 0] - (K3[pl, :, 13] + K3[pl, :, 14]) / 2, axis=1)
            for i in range(0, K2.shape[1], 4):
                if not np.isfinite(L[i]) or L[i] < 0.93 * np.nanmax(L):
                    continue
                f = w["f0"] + i; ank = toref((K2[pl, i, 13] + K2[pl, i, 14]) / 2, f); g = SH.to_court(Hm, ank)
                if -2 <= g[0] <= 32 and -4 <= g[1] <= 24:
                    obs.append((g * SP.FT, float(np.linalg.norm(toref(K2[pl, i, 0], f) - ank)), float(L[i])))
    if len(obs) < 5:
        info["flight_error"] = "too few upright players on the fitted half of the court to set the camera zoom"
        json.dump(info, open(f"{job}/camera.json", "w")); return info
    best = None
    for fpx in np.arange(1500, 12001, 100):
        K, R, t = SP.build(G, fpx, W, H)
        e = [np.linalg.norm(SP.proj(K, R, t, np.array([[g[0], g[1], l]]))[0] - SP.proj(K, R, t, np.array([[g[0], g[1], 0.0]]))[0]) - h for g, h, l in obs]
        s_ = float(np.sqrt(np.mean(np.square(e))))
        if best is None or s_ < best[0]:
            best = (s_, float(fpx))
    K, R, t = SP.build(G, best[1], W, H)
    info.update(focal_px=best[1], height_fit_px=round(best[0], 1), upright_samples=len(obs), camera_m=[round(float(v), 1) for v in (-R.T @ t)])
    hits = []
    for w, d, K2, K3, sj in wins:
        for e in sj.get("events", []):
            if e["event"] == "hit":
                hits.append((w["f0"] + e["frame"], e, w, K2))
    marks = sorted([h[0] for h in hits] + list(p["bounces"]))
    segs = []
    for gf, e, w, K2 in hits:
        nxt = [m for m in marks if m > gf + 4]; f1 = nxt[0] if nxt else T - 1; to_bounce = bool(nxt) and nxt[0] in p["bounces"]
        fr_ = [f for f in range(gf + 2, f1 + (1 if to_bounce else -1)) if np.isfinite(ball[f, 0])]
        if len(fr_) < 12:
            segs.append(None); continue
        bq = BT.at(ball, f1) if to_bounce else None
        gb = SH.to_court(Hm, toref(bq, f1)) * SP.FT if bq is not None else None
        segs.append((gf, e, w, K2, fr_, np.array([toref(ball[f], f) for f in fr_]), gb))
    if fps_real:                                   # normal-speed video: the frame rate is known
        dt = 1.0 / fps_real
    else:                                          # slow motion of unknown speed: gravity sets the time scale
        dts = [FB.fit_segment(K, R, t, sg[5], sg[4], ground_end=sg[6])["dt"] for sg in segs if sg and sg[6] is not None]
        dt = float(np.median(dts)) if dts else None
    info["real_frames_per_second"] = round(1 / dt) if dt else None
    for sg in segs:
        if sg is None or dt is None:
            continue
        gf, e, w, K2, fr_, ob, gb = sg; i = gf - w["f0"]; pl = 0
        foot_px = toref((K2[pl, i, 13] + K2[pl, i, 14]) / 2, gf); foot = SH.to_court(Hm, foot_px) * SP.FT
        zc = 2.4 if e.get("contact_height") == "above head" else (1.1 if e.get("contact_height") == "above waist" else 0.5)
        Fz = FB.fit_segment(K, R, t, ob, fr_, dt=dt, ground_end=gb, p0_prior=(np.array([foot[0], foot[1], zc]), np.array([1.5, 1.5, 0.5]) if gb is not None else np.array([0.8, 0.8, 0.3])))
        Pf = SP.fly(Fz["p0"], Fz["v0"], 4000, dt); g = int(np.argmax(Pf[:, 2] < 0.04)) if (Pf[:, 2] < 0.04).any() else len(Pf) - 1
        mph = Fz["speed0"] * 2.23694; land = Pf[g, :2] / SP.FT; apex = float(Pf[:g + 1, 2].max()); ang = float(np.degrees(np.arcsin(np.clip(Fz["v0"][2] / Fz["speed0"], -1, 1))))
        e.update(speed_mph=round(mph), launch_deg=round(ang), peak_height_m=round(apex, 1), lands_from_net_ft=round(float(abs(gb[0] / SP.FT if gb is not None else land[0])), 1),
                 flight_fit_px=round(Fz["rms_px"], 1), speed_confidence="good" if gb is not None else "lower (flight not seen to its end)",
                 hitter_from_net_ft=round(float(abs(foot[0] / SP.FT)), 1), hitter_side="left" if foot[0] < 0 else "right")
        if Fz["rms_px"] > 4 or apex < 0.3:          # the fitted flight does not match the ball's path, or starts underground
            for k_ in ("speed_mph", "launch_deg", "peak_height_m", "lands_from_net_ft"):
                e.pop(k_, None)
            e["speed_confidence"] = "not reliable, left out"
            continue
        e["shot_from_picture"] = e.get("shot")
        if e.get("contact_height") == "above head": e["shot"] = "overhead smash" if ang < 0 else "overhead"
        elif apex > 3.5: e["shot"] = "lob"
        elif abs(land[0]) < 7 and mph < 28: e["shot"] = "drop or dink"
        else: e["shot"] = "drive"
    for w, d, K2, K3, sj in wins:
        json.dump(sj, open(f"{d}/shots.json", "w"), indent=1)
    json.dump(info, open(f"{job}/camera.json", "w"))
    return info


SWING_HIT = 15      # frames: a hit this close to a swing's fastest moment is that swing's hit
SWING_HIT_BEFORE = 22   # ... or this many frames before it: the hand is often fastest after the ball has gone


def same_swing(hit_frame, swing_frame):
    """True when a hit at hit_frame belongs to the swing whose fastest moment is swing_frame."""
    return -SWING_HIT_BEFORE <= hit_frame - swing_frame <= SWING_HIT


def pair_swings(hit_frames, swing_frames):
    """Each hit claims the nearest swing it can belong to (same_swing) that no other hit has claimed. Returns the
    set of claimed swings. One hit never accounts for two swings."""
    taken = set()
    for hf in sorted(hit_frames):
        free = [s for s in swing_frames if s not in taken and same_swing(hf, s)]
        if free:
            taken.add(min(free, key=lambda s: abs(hf - s)))
    return taken



def add_swing_events(d):
    """A clip's shots.json gains an entry for each swing (hints.json) that has no hit beside it, so the swing is
    drawn and listed like a hit but says plainly that the ball was not seen at the paddle. For clips cut round
    swings (marked by a 'scouted' file) and for a fallback clip analysed because no hit was confirmed.
    Returns how many were added."""
    marked = os.path.exists(f"{d}/scouted") or os.path.exists(f"{d}/unconfirmed")
    if not (marked and os.path.exists(f"{d}/shots.json") and os.path.exists(f"{d}/hints.json")):
        return 0
    sj = json.load(open(f"{d}/shots.json")); ev = sj.setdefault("events", []); hits = [e for e in ev if e.get("event") == "hit"]; n = 0
    who = hits[0].get("player") if hits else "Blue"
    hints = json.load(open(f"{d}/hints.json")); taken = pair_swings([e["frame"] for e in hits], hints)
    for f in hints:
        if f in taken:
            continue
        e = dict(frame=int(f), t=round(f / 30, 2), event="hit", player=who, shot="swing", ball_seen=False,
                 unconfirmed=True,
                 note="unconfirmed hit: the ball was not seen at the paddle, so no ball speed or shot type")
        ev.append(e); hits.append(e); n += 1
    ev.sort(key=lambda e: e["frame"])
    json.dump(sj, open(f"{d}/shots.json", "w"), indent=1)
    return n



def swing_report(job, p, rows):
    """Every swing of the followed player, with what became of it: a hit (the ball was seen at the paddle; it is in
    the table and the video), or not, and why not. A swing is never dropped without a word: with loose balls about,
    the ball tracker often does not see the ball at the paddle, and the user asked to see their own swings."""
    hits = [e for e in rows if e.get("event") == "hit"]; used = set(); out = []
    for w in p["windows"]:
        d = f"{job}/{w['dir']}"
        if os.path.exists(f"{d}/skip.txt"):
            why = "clip set aside: " + open(f"{d}/skip.txt").read().split("(")[0].strip()[:120]
        elif not os.path.exists(f"{d}/shot.npz"):
            why = "clip not analysed"
        elif not os.path.exists(f"{d}/shots.json"):
            why = "clip could not be read"
        else:
            why = "ball not seen at the paddle"
        for f in w["hits"]:
            near = [(abs(e["frame"] - f), k) for k, e in enumerate(hits) if e.get("clip") == w["dir"] and k not in used and same_swing(e["frame"], f)]
            r = dict(frame=int(f), t=round(f / 30, 2), clip=w["dir"], hit=bool(near))
            if w.get("who"):
                r["player"] = w["who"]
            if near:
                k = min(near)[1]; used.add(k); r["hit_frame"] = int(hits[k]["frame"])
                if hits[k].get("ball_seen") is False:          # drawn and listed, but not a confirmed hit
                    r.update(hit=False, drawn=True, why="ball not seen at the paddle")
            else:
                r["why"] = why
            out.append(r)
    return out


def merge(job):
    p = json.load(open(f"{job}/plan.json")); rows = []; parts = []
    for w in p["windows"]:
        d = f"{job}/{w['dir']}"
        if os.path.exists(f"{d}/shots.json"):
            for e in json.load(open(f"{d}/shots.json")).get("events", []):
                if e["event"] != "hit":
                    continue
                e = dict(e); e["clip"] = w["dir"]; e["frame"] = int(e["frame"] + w["f0"]); e["t"] = round(e["frame"] / 30, 2)
                if w.get("who"):
                    e["player"] = w["who"]; e.pop("hitter_side", None)
                rows.append(e)
        if os.path.exists(f"{d}/breakdown.mp4"):
            parts.append(f"{d}/breakdown.mp4")
    for b in p["bounces"]:
        rows.append(dict(frame=int(b), t=round(b / 30, 2), event="bounce"))
    rows.sort(key=lambda e: e["frame"])
    from version import VERSION, UPDATED
    out = dict(version=VERSION, updated=UPDATED, video_frames=p["video_frames"], gpu_frames=p["gpu_frames"], events=rows)
    if p.get("scouted"):
        out["swings"] = swing_report(job, p, rows)
        out["followed"] = dict(pieces=p.get("scout_pieces"), with_player=p.get("scout_followed"), missed=p.get("scout_missed"))
    json.dump(out, open(f"{job}/shots.json", "w"), indent=1)
    if parts:
        sizes = []
        import cv2
        for q in parts:
            c = cv2.VideoCapture(q); sizes.append((int(c.get(3)), int(c.get(4)))); c.release()
        Wm = max(a for a, _ in sizes); Hm = max(b for _, b in sizes)
        ins = sum([["-i", q] for q in parts], [])
        flt = "".join(f"[{i}:v]pad={Wm}:{Hm}:0:0:color=0x10141a,setsar=1[v{i}];" for i in range(len(parts)))
        flt += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1[o]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + ins + ["-filter_complex", flt, "-map", "[o]", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-g", "6", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{job}/reel.mp4"], check=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "flights":
        print(json.dumps(flights(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else None)))
    elif sys.argv[1] == "plan":
        p = plan(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
        print(json.dumps({k: p[k] for k in ("video_frames", "ball_frames", "gpu_frames", "bounces")}))
        for w in p["windows"]:
            print(w)
    else:
        for r in merge(sys.argv[2]):
            print(json.dumps(r))
