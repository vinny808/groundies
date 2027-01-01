"""Groundies self-serve: a web page where you upload a video and get the breakdown back.

Two web functions, both with restrict_modal_access=True, so neither can use Modal's API to call the other. Each stage
runs in the background, keeps its own container up, and starts the next stage over HTTP when it is done, so a job
finishes with the page closed. The page watches the job's status file and also asks for the next stage; whichever
request comes first gets it:

  web      CPU. Serves the page, stores the upload, and does the CPU work: finding every hit from the ball
           (/api/plan), then reading the shots, ball speed and drawing the reel (/api/finish).
  analyze  GPU. /run/{job} fits the 3D body and paddle, for the hitter around each hit (whole-video mode) or for
           every player in every frame of one short stretch (clip mode). In whole-video mode it shares the hits out
           to the worker function, one hit per GPU, and works through hits itself as well. /alive keeps its container up while it works,
           and /stop/{job} ends it early (used when a job is deleted).

  worker   GPU, up to EXTRA_GPUS containers. /win/{job}/{k} analyses one hit and answers when it is done.

Every stage can be restarted: it skips what is already done, and a stage that has stopped reporting for three
minutes may be claimed again. So a container that is shut down mid-job costs at most the hit it was working on.

Every request needs the access code held in a Modal Secret (key ACCESS_CODE).
The pipeline's Python files and page.html are read from a folder on the "groundies-data" Volume, so a code change
is an upload to the Volume, not an image build.

Deploy:                 modal deploy pipeline/serve_app.py
Deploy a staging copy:  GROUNDIES_STAGE=test modal deploy pipeline/serve_app.py
A staging copy has its own app name, access-code secret, code folder, jobs folder and config file (all suffixed
"-test"), so the live app keeps running unchanged while a new version is tried.
"""
import os
import modal

STAGE = os.environ.get("GROUNDIES_STAGE", "")
SUF = f"-{STAGE}" if STAGE else ""

app = modal.App("groundies-serve" + SUF)

gpu_image = modal.Image.from_id("im-GHBOduN3PKspoJMSJJFHxN").pip_install("fastapi[standard]==0.115.6", "transformers==4.46.3")   # transformers: the paddle-in-hand detector (paddle_seed.py); its weights are kept on the models Volume
web_image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "fonts-inter", "fonts-dejavu-core")      # fonts and Pillow: the phase breakdown video's text (phases.py)
             .pip_install("fastapi[standard]==0.115.6", "numpy>=2.0,<3", "opencv-python-headless==5.0.0.93", "scipy>=1.14", "pillow>=11"))   # OpenCV pinned to the version the ball tracker was developed on: its results shift between versions
# The studio reel is drawn by Blender (as a Python module) on a GPU. Its own image: nothing else needs Blender.
studio_image = (modal.Image.debian_slim(python_version="3.13")
                .apt_install("libx11-6", "libxxf86vm1", "libxfixes3", "libxi6", "libxrender1", "libxkbcommon0", "libsm6", "libgl1", "libegl1", "libgomp1", "ffmpeg", "fonts-inter", "fonts-dejavu-core")
                .pip_install("bpy==5.3.1", "numpy>=2.0,<3", "pillow>=11", "fastapi[standard]==0.115.6"))
models = modal.Volume.from_name("groundies-models")
data = modal.Volume.from_name("groundies-data")
access = modal.Secret.from_name("groundies-access" + SUF)
stage = modal.Secret.from_dict({"GROUNDIES_STAGE": STAGE})

CLIP_MAX_SECONDS = 12.0       # one short stretch, every player, every frame
# What each GPU machine reserves besides the GPU. Modal bills the larger of what is reserved and what is used, so a big
# reservation is paid for whether or not it is needed: 32 GB and 4 cores added about 45% to the price of an A10 second.
# These are reservations, not limits (modal.com/docs/guide/resources: "Containers can exceed this minimum if the worker
# has available CPU or memory"; no memory limit is set here, and none should be: a limit is what Modal kills at). What
# Modal does not promise is memory above the reservation: if the machine has none to spare the job can be killed, and a
# killed job is restarted by the page and can die again at the same clip, paying for a start each time. So the
# reservation should cover the real peak. That peak has not been measured. By arithmetic, at 2400 pixels wide: the
# frames are 9.7 MB each, SAM 2's own copy 12.6 MB each, racket outlines 3.2 MB each, plus a guessed 4 GB for the
# loaded models: 9 to 11 GB for a swing's clip of 200 frames, 12 to 17 GB for a full 12-second clip in clip mode.
# 16 GB costs 3% more a second than 12. timing.json beside each result records the real peak (peak_ram_gb): set
# this from those once they are in.
GPU_CPU = 2
GPU_RAM_MB = 16384
WEB_CPU = 4                   # the web machine's reserved cores (was 8): SIDE_BY_SIDE things run at once when finishing
WEB_STAYS_S = 300             # seconds the web machine stays up after its last request (was 900)
# GPU types asked for, in order of preference. GROUNDIES_GPU (set when deploying, e.g. "L4") pins one, to time it against another.
GPU_TYPES = [g for g in os.environ.get("GROUNDIES_GPU", "").split(",") if g] or ["A10G", "L4", "L40S"]
FRAMES_PER_GPU = 300          # frames of work (about a GPU-second each) before another GPU is worth starting: see _extra_gpus
EXTRA_GPUS = 5                # whole-video mode: hits are analysed on this many more GPUs at once, on top of the first
SIDE_BY_SIDE = 4              # finishing: this many shots are read, and this many hits drawn, at once
WHOLE_MAX_SECONDS = 180.0     # whole video, hitter only around each hit
MAX_UPLOAD_MB = 600
CODE_DIR = "/data/code" + SUF
JOBS = "/data/jobs" + SUF
CONFIG = f"/data/serve_config{SUF}.json"


_ACTIVE = set()     # jobs this container is working on right now
_STOP = set()       # jobs deleted while this container was working on them
_GONE = set()       # jobs an extra GPU reported as deleted: this container stops writing to them (they are in _STOP too)
_LOCK = __import__("threading").Lock()
_CLAIM = __import__("threading").Lock()     # the page and the server may ask for the same stage at the same moment


def _reload():
    """Pick up what other containers have saved. Skipped while this container is mid-job: reloading the Volume under
    running work pulls the folder out from under it, and the freshest copy of that job is the local one anyway."""
    if not _ACTIVE:
        data.reload()


def _check(code):
    import hmac
    want = os.environ.get("ACCESS_CODE", "").strip()          # stray spaces or a newline from the dashboard don't count
    code = str(code or "").strip()
    return bool(want) and bool(code) and hmac.compare_digest(code.encode(), want.encode())


def _job_ok(job):
    import re
    return bool(re.fullmatch(r"[a-f0-9]{16}", job or ""))


def _read_status(job):
    import json
    try:
        return json.load(open(f"{JOBS}/{job}/status.json"))
    except Exception:
        return {}


def _write_status(job, **kw):
    import json, time
    if job in _STOP:
        return
    p = f"{JOBS}/{job}/status.json"
    with _LOCK:                                   # the heartbeat thread writes too
        cur = _read_status(job)
        cur.update(kw)
        cur["updated"] = time.time()
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cur, f)
        os.replace(tmp, p)
        data.commit()


def _fail(job, e):
    """Tell the user what went wrong in plain words; keep the technical detail on the server only."""
    import time, traceback
    msg = str(e) if isinstance(e, RuntimeError) else "Something went wrong during analysis"
    try:
        open(f"{JOBS}/{job}/error.txt", "a").write(traceback.format_exc() + "\n")
    except Exception:
        pass
    _write_status(job, state="error", step=msg, finished=time.time())
    return {"state": "error", "message": msg}


def _claim(job, allowed, new_state, step):
    """Move a job into a working state unless something else is already working on it. Returns its params or None."""
    import json, time
    with _CLAIM:
        _reload()
        st = _read_status(job)
        s = st.get("state")
        stale = time.time() - st.get("updated", 0) > 180        # a working stage that stopped reporting can be restarted
        if s in allowed or (s == new_state and stale):
            prm = json.load(open(f"{JOBS}/{job}/params.json"))
            _write_status(job, state=new_state, step=step)
            _ACTIVE.add(job)                                    # from here on nothing may reload the Volume under it
            return prm
        return None


def _urls():
    """(web, analyze) addresses of this deployment. They differ only in the function's name."""
    import json
    try:
        gpu = json.load(open(CONFIG)).get("analyze_url", "").rstrip("/")
    except Exception:
        gpu = ""
    return gpu.replace("-analyze.", "-web."), gpu


def _call(url, method="POST", timeout=170):
    """Call one of this app's own web functions, the way the page does. Returns its JSON answer, or None."""
    import json, urllib.request
    try:
        q = urllib.request.Request(url, method=method, headers={"X-Access-Code": os.environ.get("ACCESS_CODE", "").strip()},
                                   data=b"" if method == "POST" else None)
        with urllib.request.urlopen(q, timeout=timeout) as f:
            return json.loads(f.read())
    except Exception:
        return None


def _hand_on(job, url, waiting):
    """Start the next stage. Ask again until the job has left the state it was waiting in; give up after ten tries,
    in which case the job waits for the page's Resume button."""
    import time
    for _ in range(10):
        r = _call(url)
        if r and r.get("state") not in (None, waiting):
            return
        time.sleep(30)


def _background(job, work, alive, limit, then=None):
    """Run a claimed stage in a thread, so no request has to stay open for it. alive is this container's own address
    (each beat calls it, which is what keeps Modal from shutting the container down) and then maps the state the
    stage ends in to the next stage's address."""
    import threading

    def go():
        try:
            with _beat(job, alive, limit):
                state = work()
        except Exception as e:
            _ACTIVE.discard(job)
            _fail(job, e)
            return
        if then and state in then and job not in _STOP:
            _hand_on(job, then[state], state)
    threading.Thread(target=go, daemon=True).start()


class _beat:
    """While a long step runs, keep touching the status file so the page and other callers know it is alive, call this
    container's own address so Modal keeps it up, and mark the job as being worked on in this container.
    Both stop after `limit` seconds, so a step that hangs cannot keep a paid container up for ever."""
    def __init__(self, job, alive=None, limit=3600):
        self.job, self.alive, self.limit = job, alive, limit

    def __enter__(self):
        import threading, time
        _ACTIVE.add(self.job)
        self.stop = threading.Event()
        began = time.time()

        def run():
            while not self.stop.wait(25) and time.time() - began < self.limit and self.job not in _STOP:
                try:
                    _write_status(self.job)
                except Exception:
                    pass
                if self.alive:
                    _call(*self.alive, timeout=20)
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join(timeout=5)
        _ACTIVE.discard(self.job)


_GPU = __import__("threading").Lock()       # one hit at a time on a GPU


def _window(job, k, g, strict=False):
    """3D body and paddle for the hitter in clip k of a job. Leaves shot.npz, or skip.txt when it turns out not to be
    a hit (the GPU step found no player near the ball). Returns the GPU seconds it took.
    Anything else going wrong is a fault, not a verdict on the hit. With strict (the extra GPUs) it is raised, so the
    hit goes back to be tried on the first GPU; without, it is skipped so the job can finish, and logged."""
    import json, time, traceback
    d = f"{JOBS}/{job}"
    pl_ = json.load(open(f"{d}/plan.json")); w = pl_["windows"][k]
    many = 4 if pl_.get("scout") and pl_.get("everyone") else 1          # scouting for everyone follows up to four people a piece
    wd = f"{d}/{w['dir']}"
    with _GPU:
        t1 = time.time()
        try:
            prm = json.load(open(f"{d}/params.json")) if os.path.exists(f"{d}/params.json") else {}
            more = dict(pick=dict(img=f"{d}/who.png", x=prm["who"][0], y=prm["who"][1])) if prm.get("who") and os.path.exists(f"{d}/who.png") else {}
            if pl_.get("scout"):
                more = dict(more, scout=True)                  # scouting skips the paddle outlines
            took = g.run_core(wd, many, focus=tuple(w["focus"]) if w.get("focus") else None, **(dict(more, anyone=True) if many > 1 else more))
            os.replace(f"{wd}/out/shot.npz", f"{wd}/shot.npz")
            try:                                               # where the time and memory went, kept beside the result.
                if isinstance(took, dict):                     # Written after the result is in place and never allowed to
                    json.dump(took, open(f"{wd}/timing.json", "w"), default=str)     # fail it: a note must not cost a clip
            except Exception:
                pass
        except Exception as e:
            not_a_hit = isinstance(e, RuntimeError) and str(e).startswith("no player")
            if strict and not not_a_hit:
                raise
            if not not_a_hit:
                try:
                    open(f"{d}/error.txt", "a").write(f"hit {k} skipped after a fault:\n{traceback.format_exc()}\n")
                except Exception:
                    pass
            open(f"{wd}/skip.txt", "w").write(str(e)[:300])
        return time.time() - t1


def _extra_gpus(windows, todo, most=None):
    """How many GPUs to add to the first for the clips in todo. An extra GPU does no less work in total: it only
    shortens the wait, and costs its start (about a minute loading the models) and its 60 idle seconds at the end,
    all billed. So one is added for every FRAMES_PER_GPU frames of work beyond the first GPU's share, counting frames
    and not clips: a scouting piece is 60 frames and a swing's clip can be 200. Never more than one per clip."""
    most = EXTRA_GPUS if most is None else most
    frames = sum(max(1, (windows[k]["f1"] - windows[k]["f0"] + 1) // max(1, int(windows[k].get("step", 1)))) if "f1" in windows[k] and "f0" in windows[k] else 90
                 for k in todo)                                # a clip of unknown length counts as three seconds
    return int(min(most, max(0, -(-frames // FRAMES_PER_GPU) - 1), max(0, len(todo) - 1)))


def _share_out(todo, local, remote, stopped, extra, report, patience=240.0, poll=2.0):
    """Work through the hits in todo on this GPU (local(k) -> seconds) and on up to `extra` others
    (remote(k) -> {"state": "ok" | "skip", "seconds": s}, anything else is a failure). Each hit is counted once.

    - A helper that fails puts its hit back and stops being used. A helper that says the job is "gone" stops everything.
    - A hit that has been out with a helper for longer than `patience` seconds is done here as well once there is
      nothing else left to do, so a GPU that never starts cannot hold the job up. Whichever finishes first counts.
    - Once this returns nothing more is reported, however late a helper answers.
    report(hits finished, their GPU seconds, GPUs that have delivered) is called after each hit.
    Returns ({hit: seconds}, gone)."""
    import collections, threading, time
    todo = collections.deque(todo)
    lock = threading.Lock()
    done, out, delivered = {}, {}, set()
    state = dict(closed=False, gone=False)

    def finish(k, seconds, who):
        with lock:
            out.pop(k, None)
            if state["closed"] or k in done:
                return
            done[k] = seconds
            delivered.add(who)
            report(len(done), sum(done.values()), len(delivered | {0}))

    def helper(i):
        while not stopped() and not state["closed"] and not state["gone"]:
            with lock:
                if not todo:
                    return
                k = todo.popleft()
                out[k] = time.time()
            try:
                r = remote(k) or {}
            except Exception:
                r = {}
            if r.get("state") in ("ok", "skip"):
                finish(k, r.get("seconds") or 0, i)
                continue
            with lock:
                if r.get("state") == "gone":
                    state["gone"] = True
                if k in out and k not in done:                 # not taken over meanwhile: back in the queue
                    out.pop(k)
                    todo.appendleft(k)
            return                                             # that GPU did not start or broke: stop using it

    helpers = [threading.Thread(target=helper, args=(i + 1,), daemon=True) for i in range(max(0, min(extra, len(todo) - 1)))]
    for h in helpers:
        h.start()
    try:
        while not stopped() and not state["gone"]:
            with lock:
                k = todo.popleft() if todo else None
                if k is None:
                    late = [q for q, t0 in out.items() if time.time() - t0 > patience]
                    if late:
                        k = min(late, key=out.get)
                        out.pop(k)
                    elif not out:
                        break
            if k is None:
                time.sleep(poll)
                continue
            finish(k, local(k), 0)
    finally:
        with lock:
            state["closed"] = True
    return dict(done), state["gone"]


STUDY_LIMIT = 420          # seconds one hit's 3D study may take (more views and overlays than 0.14) before it is given up
STUDY_HITS_MAX = 8            # at most this many hits of one clip get a 3D study


def _join_studies(d, parts, name="study"):
    """Join the hits' 3D studies, in order, into d/{name}.mp4. They share one encoding, so nothing is encoded again.
    A part that does not play is left out. True if the joined file is there and as long as its parts together."""
    import subprocess
    parts = [x for x in parts if os.path.exists(x) and os.path.getsize(x) > 1000]
    out, tmp = f"{d}/{name}.mp4", f"{d}/{name}_all.mp4"
    for x in (out, tmp):
        if os.path.exists(x):
            os.remove(x)
    if not parts:
        return False
    try:
        secs = lambda x: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", x], capture_output=True, text=True, timeout=60).stdout.strip() or 0)
        parts = [x for x in parts if secs(x) > 0]             # a part that does not play is left out; the others are kept
        if not parts:
            return False
        open(f"{d}/{name}.txt", "w").write("".join("file '" + x.replace("'", "'\\''") + "'\n" for x in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{d}/{name}.txt", "-c", "copy", "-movflags", "+faststart", tmp],
                       capture_output=True, timeout=300)
        if os.path.exists(tmp) and abs(secs(tmp) - sum(secs(x) for x in parts)) < 0.5:
            os.replace(tmp, out)
    except Exception:
        pass
    if os.path.exists(tmp):
        os.remove(tmp)
    return os.path.exists(out)


def _clip_reads(path):
    """True when a trimmed clip opens and holds at least 20 frames."""
    import cv2
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); ok, _ = cap.read(); cap.release()
    return bool(ok and n >= 20)


def _prepare_clip(d, prm):
    """Trim the upload to the chosen stretch at 30 frames a second. Returns (width, height, frames)."""
    import subprocess, cv2
    vf = "fps=30,scale='if(gt(iw,2400),2400,iw)':-2"
    import time
    # An earlier try at this step may already have trimmed the clip and removed the upload before it was cut short.
    # Then the clip is the video to use; looking for the upload again would only report a readable video as unreadable.
    have = not os.path.exists(f"{d}/{prm['input']}") and os.path.exists(f"{d}/clip.mp4") and _clip_reads(f"{d}/clip.mp4")
    r = None
    for attempt in range(0 if have else 3):                     # the upload may still be arriving from the other container
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(prm["start"]), "-i", f"{d}/{prm['input']}",
                            "-t", str(prm["seconds"]), "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "15", "-pix_fmt", "yuv420p", f"{d}/clip.mp4"], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(f"{d}/clip.mp4"):
            break
        time.sleep(4)
    if not have and (r.returncode != 0 or not os.path.exists(f"{d}/clip.mp4")):
        open(f"{d}/error.txt", "a").write("ffmpeg: " + (r.stderr or "")[-2000:] + "\n")
        raise RuntimeError("Could not read that video file")
    cap = cv2.VideoCapture(f"{d}/clip.mp4")
    W, H, T = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    cap.release()
    if T < 20:
        raise RuntimeError("That part of the video is too short. Check the start time.")
    if H > W:
        raise RuntimeError("Upright (portrait) video is not supported yet. Film with the phone sideways.")
    try:
        os.remove(f"{d}/{prm['input']}")                       # the original upload is not kept
    except OSError:
        pass
    if prm.get("who"):                                         # the still the user tapped their player on
        # Read with OpenCV, like every frame the player is later compared against. ffmpeg's own still of an iPhone HDR
        # video comes out in visibly different colours, and the player was then not recognised.
        import cv2
        want = _who_frame(prm["who"][2], T)
        if want is None:                                       # a tap from a moment that is not in this stretch says nothing about who to follow
            raise RuntimeError("The moment you chose your player at is outside the stretch being analysed. Choose the player again.")
        cap = cv2.VideoCapture(f"{d}/clip.mp4"); fr = None
        for _ in range(want + 1):
            ok, x = cap.read()
            if not ok:
                break
            fr = x
        cap.release()
        if fr is None or not cv2.imwrite(f"{d}/who.png", fr):  # without the still the job would quietly follow whoever hits the ball
            raise RuntimeError("Could not read the frame you chose your player on. Try again.")
    return W, H, T


def _who_frame(who_t, T):
    """The frame of the trimmed clip (30 a second, T frames) the user tapped their player on, who_t seconds in.
    A moment up to half a second past the end counts as the last frame (the page's clock and the trim differ by a
    frame or two); anything later is not in this stretch at all: None."""
    f = int(round(max(0.0, float(who_t)) * 30))
    if f > T - 1 + 15:
        return None
    return int(min(f, max(0, T - 1)))


def _take_in_others(p, d, tries=4, wait=3.0):
    """After the scouting round: bring the other GPUs' results into this container's copy of the Volume (each saved
    its own; this container cannot see them until it reloads). Saves first, so nothing here is lost, and holds the
    GPU lock, so no clip of any job is half-written while the folder is swapped. A reload can be refused (a file
    open somewhere): tried a few times. Returns the pieces that still have no result here, for the caller to do
    itself, rather than plan from part of the video and call it all."""
    import time
    def missing():
        return [k for k, w in enumerate(p["windows"]) if not (os.path.exists(f"{d}/{w['dir']}/shot.npz") or os.path.exists(f"{d}/{w['dir']}/skip.txt"))]
    for i in range(tries):
        try:
            with _GPU, _LOCK:
                data.commit()
                data.reload()
        except Exception as e:
            try:
                open(f"{d}/error.txt", "a").write(f"taking in the other GPUs' scouting, try {i + 1}: {type(e).__name__}: {e}\n")
            except Exception:
                pass
        if not missing():
            break
        if i + 1 < tries:
            time.sleep(wait)
    return missing()


def _hits_progress(p, before, count, n, gpus):
    """(step text, percent) while clips are on the GPUs. Following the tapped player takes 25-45% of the bar and
    their swings' clips 45-75%, so the bar never runs backwards between the two rounds."""
    on = f" on {gpus} GPUs" if gpus > 1 else ""
    done = before + count
    if p.get("scout"):
        return f"Following your player: {done} of {n} pieces of the video" + on, 25 + int(20 * done / max(1, n))
    if p.get("scouted"):
        return f"Analysed {done} of {n} clips of your player's swings" + on, 45 + int(30 * done / max(1, n))
    return f"Analysed {done} of {n} possible hits" + on, 25 + int(50 * done / max(1, n))


_OLD_SCORES = {}
_OLD_BUSY = []


def _score_of(d):
    """The technique score and shot type to show in the history list, or nothing if there is no report."""
    try:
        rep = _coach(d)
        return dict(score=rep["score"], shot=rep["shot"]) if rep else {}
    except Exception:
        return {}


def _swing_list(d):
    """Every hit of a finished job in the order of the video: dict(dir, k, event). dir is the clip's folder (holding
    its shots.json, shot.npz and clip.mp4), k the hit's place among that clip's hits, event the hit as measured."""
    import json, os
    try:
        wins = json.load(open(f"{d}/plan.json")).get("windows", [])
    except Exception:
        wins = []
    dirs = [(f"{d}/{w['dir']}", int(w.get("f0", 0))) for w in wins if w.get("dir")] or [(d, 0)]
    out = []
    for wd, f0 in dirs:
        try:
            ev = [e for e in json.load(open(f"{wd}/shots.json")).get("events", []) if e.get("event") == "hit"]
        except Exception:
            continue
        if not os.path.exists(f"{wd}/shot.npz"):
            continue
        out += [dict(dir=wd, k=k, at=f0 + int(e.get("frame", 0)), event=e) for k, e in enumerate(ev)]
    return sorted(out, key=lambda r: r["at"])


def _coach(d):
    """The coach report for a finished job (coach.py), from what its clips measured. None when it has no hits."""
    import json, sys
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    import coach
    try:
        shot = json.load(open(f"{d}/params.json")).get("shot")
    except Exception:
        shot = None
    sw = _swing_list(d)
    if not sw:
        return None
    rep = coach.reports(dict(events=[r["event"] for r in sw]), shot)
    for r, x in zip(rep["swings"], sw):
        r["t"] = round(x["at"] / 30.0, 2)
    return rep


def _result_counts(d, p):
    """The numbers the result page states, counted from the job's merged shots.json and its plan p.
    hits: hits in the table (not clips: one clip can hold several). candidates: moments looked at (swings of a
    followed player, else the ball tracker's likely hits). For a followed player also: swings found, how many had
    the ball seen at the paddle, and in how many pieces of the video the player was followed."""
    import json
    try:
        j = json.load(open(f"{d}/shots.json"))
    except Exception:
        j = {}
    out = dict(hits=sum(1 for e in j.get("events", []) if e.get("event") == "hit"),
               candidates=sum(len(w.get("hits") or [0]) for w in p.get("windows", [])))
    if "swings" in j:
        f = j.get("followed") or {}
        out.update(candidates=len(j["swings"]), swings=len(j["swings"]), swing_hits=sum(1 for x in j["swings"] if x.get("hit")),
                   followed_pieces=f.get("with_player"), pieces=f.get("pieces"), not_followed=f.get("missed") or {})
    return out


# The web machine is up for as long as the page is open (the page asks for the status every 5 seconds), which is the
# whole GPU stage and then scaledown_window more, and what it reserves is billed all that time. 8 cores and 16 GB for
# 15 minutes after the last request was about 13 cents a job for nothing; 4 cores are reserved now (it can still use
# more when the machine has them, billed as used) and it stays 5 minutes. A CPU stage keeps the machine up itself
# (_background calls /api/check every 25 seconds), so the wait after the last request is not what lets it finish.
@app.function(image=web_image, volumes={"/data": data}, secrets=[access, stage], timeout=1800, cpu=WEB_CPU, memory=16384,
              max_containers=2, scaledown_window=WEB_STAYS_S, restrict_modal_access=True)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import json, re, secrets, shutil, subprocess, sys, time
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def page():
        _reload()
        html = open(f"{CODE_DIR}/page.html").read()
        cfg = json.load(open(CONFIG)) if os.path.exists(CONFIG) else {}
        ver = dict(re.findall(r'(VERSION|UPDATED) = "([^"]+)"', open(f"{CODE_DIR}/version.py").read()))
        return (html.replace("__ANALYZE_URL__", cfg.get("analyze_url", ""))
                .replace("__CLIP_MAX__", str(int(CLIP_MAX_SECONDS))).replace("__WHOLE_MAX__", str(int(WHOLE_MAX_SECONDS)))
                .replace("__VERSION__", ver.get("VERSION", "?") + (" (staging)" if STAGE else "")).replace("__UPDATED__", ver.get("UPDATED", "?")))

    @api.get("/api/version")
    def version():
        """Which version this server would hand out now, for the page's refresh button. No access code: it says nothing private."""
        _reload()
        ver = dict(re.findall(r'(VERSION|UPDATED) = "([^"]+)"', open(f"{CODE_DIR}/version.py").read()))
        import hashlib
        serve = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12]      # which serve_app.py this container runs: the deploy script checks it
        return JSONResponse(dict(version=ver.get("VERSION", "?") + (" (staging)" if STAGE else ""), updated=ver.get("UPDATED", "?"), serve=serve), headers={"Cache-Control": "no-store"})

    @api.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(page(), headers={"Cache-Control": "no-store"})

    @api.post("/api/check")
    def check(x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        return {"ok": True}

    @api.post("/api/upload")
    async def upload(request: Request, start: float = 0.0, seconds: float = 8.0, slowmo: int = 0, mode: str = "hits",
                     who_x: float = -1.0, who_y: float = -1.0, who_t: float = 0.0, everyone: int = 0,
                     shot: str = "", name: str = "clip.mp4", x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if mode not in ("hits", "clip"):
            raise HTTPException(400, "Unknown mode")
        top = WHOLE_MAX_SECONDS if mode == "hits" else CLIP_MAX_SECONDS
        if not (0 <= start < 36000) or not (1.0 <= seconds <= top):
            raise HTTPException(400, f"Length must be 1 to {int(top)} seconds")
        ext = os.path.splitext(name)[1].lower()
        if ext not in (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"):
            ext = ".mp4"
        job = secrets.token_hex(8)
        d = f"{JOBS}/{job}"
        os.makedirs(d, exist_ok=True)
        n = 0
        with open(f"{d}/input{ext}", "wb") as f:
            async for chunk in request.stream():      # raw body, streamed straight to disk
                n += len(chunk)
                if n > MAX_UPLOAD_MB * 1e6:
                    f.close()
                    os.remove(f"{d}/input{ext}")
                    raise HTTPException(413, f"File is over {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        if n < 1000:
            raise HTTPException(400, "Empty upload")
        who = [who_x, who_y, max(0.0, who_t)] if 0 <= who_x <= 1 and 0 <= who_y <= 1 else None      # the player the user tapped: share of width, of height, seconds into the chosen stretch
        json.dump(dict(start=start, seconds=seconds, slowmo=int(bool(slowmo)), mode=mode, input=f"input{ext}", name=name[:120], who=who, everyone=int(bool(everyone)), shot=shot if shot in ("serve", "forehand", "backhand", "soft", "volley", "overhead") else None),
                  open(f"{d}/params.json", "w"))
        _write_status(job, state="uploaded", step="Uploaded", mode=mode, pct=3, created=time.time(), mb=round(n / 1e6, 1),
                      name=name[:80], seconds=seconds)
        return {"job": job, "mb": round(n / 1e6, 1), "mode": mode}

    def need(job, code):
        if not _check(code):
            raise HTTPException(401, "Wrong access code")
        if not _job_ok(job):
            raise HTTPException(404, "No such job")
        _reload()
        if not os.path.exists(f"{JOBS}/{job}/status.json"):
            raise HTTPException(503 if _ACTIVE else 404, "Busy, try again" if _ACTIVE else "No such job")

    @api.post("/api/plan/{job}")
    def plan(job: str, x_access_code: str = Header(None)):
        """Whole-video mode, stage 1: find every hit from the ball alone and cut a short clip around each."""
        need(job, x_access_code)
        prm = _claim(job, ("uploaded",), "planning", "Preparing the video")
        if prm is None:
            return {"state": _read_status(job).get("state")}
        d = f"{JOBS}/{job}"
        me, gpu = _urls()

        def work():
            _write_status(job, pct=6, started=time.time())
            W, H, T = _prepare_clip(d, prm)
            sys.path.insert(0, CODE_DIR)
            import importlib, hits_first
            importlib.reload(hits_first)
            tapped_ = bool(prm.get("who")) and os.path.exists(f"{d}/who.png")
            p = hits_first.plan(f"{d}/clip.mp4", d, 1, progress=lambda m: _write_status(job, step=m, pct=12),
                                scout=bool(tapped_ or prm.get("everyone")), everyone=bool(prm.get("everyone")) and not tapped_)
            # tapped player: their swings. "Every player" ticked: everyone's swings (slow). Neither: hits from the ball's path.
            n = len(p["windows"])
            if n == 0:
                # plan() now falls back to a whole-clip window; this is only if even that could not be cut.
                json.dump(dict(events=[dict(frame=int(b), t=round(b / 30, 2), event="bounce") for b in p["bounces"]]), open(f"{d}/shots.json", "w"))
                _write_status(job, state="done", step="Done", pct=100, finished=time.time(),
                              summary=dict(mode="hits", hits=0, candidates=0, frames=T, gpu_seconds=0, no_video=True))
            else:
                step = "Ready to follow your player" if p.get("scout") else (
                    "No hit confirmed: analysing the swing anyway" if p.get("fallback") else f"Found {n} likely hits")
                _write_status(job, state="planned", step=step, pct=25, candidates=n, frames=T)
            return _read_status(job).get("state")
        _background(job, work, (f"{me}/api/check",), 3600, {"planned": f"{gpu}/run/{job}"})
        return {"state": "planning"}

    @api.post("/api/finish/{job}")
    def finish(job: str, x_access_code: str = Header(None)):
        """Whole-video mode, stage 3: read each shot, work out ball speed from the whole-video ball path, draw the reel."""
        need(job, x_access_code)
        prm = _claim(job, ("gpu_done",), "finishing", "Reading each shot")
        if prm is None:
            return {"state": _read_status(job).get("state")}
        d = f"{JOBS}/{job}"
        env = dict(os.environ, PYTHONPATH=CODE_DIR)

        def work():
            p = json.load(open(f"{d}/plan.json"))
            wins = [w for w in p["windows"] if os.path.exists(f"{d}/{w['dir']}/shot.npz")]
            from concurrent.futures import ThreadPoolExecutor
            import shutil

            def read(w):
                wd = f"{d}/{w['dir']}"
                if not os.path.exists(f"{wd}/shots.json"):
                    subprocess.run([sys.executable, f"{CODE_DIR}/shots.py", wd, f"{wd}/clip.mp4", "auto"], capture_output=True, text=True, env=env, cwd="/tmp")
                    try:
                        import hits_first as HFm
                        HFm.add_swing_events(wd)               # swings the ball tracker did not confirm are still shown
                    except Exception:
                        pass
            _write_status(job, step=f"Reading {len(wins)} shots", pct=76)
            with ThreadPoolExecutor(SIDE_BY_SIDE) as ex:       # each is its own process; they share nothing but the CPU
                list(ex.map(read, wins))
            if not os.path.exists(f"{d}/flights.done"):
                _write_status(job, step="Working out ball speed", pct=84)
                a = [sys.executable, f"{CODE_DIR}/hits_first.py", "flights", d, f"{d}/clip.mp4"] + ([] if prm["slowmo"] else ["30"])
                subprocess.run(a, capture_output=True, text=True, env=env, cwd="/tmp")
                open(f"{d}/flights.done", "w").write("1")
            hit_wins = []
            for w in wins:
                try:
                    sj = json.load(open(f"{d}/{w['dir']}/shots.json"))
                    if any(e["event"] == "hit" for e in sj.get("events", [])) or os.path.exists(f"{d}/{w['dir']}/shot.npz"):
                        if not any(e["event"] == "hit" for e in sj.get("events", [])):
                            import hits_first as HFu
                            HFu.add_swing_events(f"{d}/{w['dir']}")
                        hit_wins.append(w)
                except Exception:
                    if os.path.exists(f"{d}/{w['dir']}/shot.npz"):
                        hit_wins.append(w)
            drawn = [0]

            def draw(w):
                wd = f"{d}/{w['dir']}"
                if not os.path.exists(f"{wd}/breakdown.mp4"):
                    scratch = f"/tmp/draw_{job}_{w['dir']}"    # the renderer's scratch files, kept apart from the other renders
                    rr = subprocess.run([sys.executable, f"{CODE_DIR}/render.py", wd, f"{wd}/clip.mp4", f"{wd}/breakdown.mp4"] + ([] if prm["slowmo"] else ["30"]),
                                        capture_output=True, text=True, env=dict(env, GROUNDIES_TMP=scratch), cwd="/tmp")
                    if not os.path.exists(f"{wd}/breakdown.mp4"):   # the drawing failed: keep why, so the result can say so and it can be mended
                        open(f"{wd}/render_error.txt", "w").write(((rr.stderr or "") + (rr.stdout or ""))[-3000:])
                    elif os.path.exists(f"{wd}/render_error.txt"):
                        os.remove(f"{wd}/render_error.txt")
                    if os.path.exists(f"{scratch}/game_scene.npz") and not os.path.exists(f"{wd}/study.mp4"):
                        # The same hit again as a 3D study from ten camera views, from what the renderer just worked out.
                        # An extra: whatever goes wrong here (too slow, no hit in the scene, a crash) must not cost the
                        # breakdown, so it is caught and noted, and this hit is simply left out of the study.
                        try:
                            for hk in range(STUDY_HITS_MAX):     # a clip can hold several hits (a rally at one player): a study of each
                                r = subprocess.run([sys.executable, f"{CODE_DIR}/study.py", f"{wd}/study_part.mp4", scratch], capture_output=True, text=True,
                                                   env=dict(env, STUDY_HIT=str(hk), STUDY_EXPORT=f"{wd}/scene_{hk}.bin", STUDY_FIT=f"{wd}/fit_{hk}.bin"), cwd="/tmp", timeout=STUDY_LIMIT)
                                if r.returncode == 0 and os.path.exists(f"{wd}/study_part.mp4"):
                                    os.replace(f"{wd}/study_part.mp4", f"{wd}/study.mp4" if hk == 0 else f"{wd}/study_{hk}.mp4")
                                    try:
                                        rs = subprocess.run([sys.executable, f"{CODE_DIR}/breakdown.py", f"{wd}/steps_part.mp4", scratch],
                                                            capture_output=True, text=True, env=dict(env, STUDY_HIT=str(hk)), cwd="/tmp", timeout=STUDY_LIMIT)
                                        if rs.returncode == 0 and os.path.exists(f"{wd}/steps_part.mp4"):
                                            os.replace(f"{wd}/steps_part.mp4", f"{wd}/steps.mp4" if hk == 0 else f"{wd}/steps_{hk}.mp4")
                                    except Exception:
                                        pass
                                else:
                                    if hk == 0 or "no such hit" not in ((r.stderr or "") + (r.stdout or "")):
                                        open(f"{wd}/study_error.txt", "w").write(((r.stderr or "") + (r.stdout or ""))[-2000:])
                                    break
                        except Exception as e:
                            try:
                                open(f"{wd}/study_error.txt", "w").write(f"{type(e).__name__}: {e}"[-2000:])
                            except Exception:
                                pass
                        if os.path.exists(f"{wd}/study_part.mp4"):
                            os.remove(f"{wd}/study_part.mp4")
                    shutil.rmtree(scratch, ignore_errors=True)
                drawn[0] += 1
                _write_status(job, step=f"Drawn {drawn[0]} of {len(hit_wins)} hits", pct=86 + int(11 * drawn[0] / max(1, len(hit_wins))))
            _write_status(job, step=f"Drawing {len(hit_wins)} hits", pct=86)
            with ThreadPoolExecutor(SIDE_BY_SIDE) as ex:
                list(ex.map(draw, hit_wins))
            _write_status(job, step="Joining the reel", pct=98)
            subprocess.run([sys.executable, f"{CODE_DIR}/hits_first.py", "merge", d], capture_output=True, text=True, env=env, cwd="/tmp")
            has_video = os.path.exists(f"{d}/reel.mp4")
            if has_video:
                os.replace(f"{d}/reel.mp4", f"{d}/breakdown.mp4")
            # each swing's 3D scene, for the page's own-angle viewer, in the order of the hits
            scenes = [f"{w['dir']}/scene_{k}.bin" for w in hit_wins for k in range(STUDY_HITS_MAX) if os.path.exists(f"{d}/{w['dir']}/scene_{k}.bin")]
            json.dump(scenes, open(f"{d}/scenes.json", "w"))
            has_study = _join_studies(d, [f"{d}/{w['dir']}/{n}" for w in hit_wins for n in ["study.mp4"] + [f"study_{k}.mp4" for k in range(1, STUDY_HITS_MAX)]])
            has_steps = _join_studies(d, [f"{d}/{w['dir']}/{n}" for w in hit_wins for n in ["steps.mp4"] + [f"steps_{k}.mp4" for k in range(1, STUDY_HITS_MAX)]], name="steps")
            st = _read_status(job)
            _write_status(job, state="done", step="Done", pct=100, finished=time.time(),
                          summary=dict(mode="hits", frames=p["video_frames"],
                                       gpu_frames=p["gpu_frames"] + p.get("scout_frames", 0), gpu_seconds=st.get("gpu_seconds"), no_video=not has_video, study=has_study, steps=has_steps, scenes=len(scenes),
                                       draw_failed=sum(1 for w in hit_wins if not os.path.exists(f"{d}/{w['dir']}/breakdown.mp4")),
                                       **_score_of(d),
                                       **_result_counts(d, p)))
            return "done"
        _background(job, work, (f"{_urls()[0]}/api/check",), 7200)
        return {"state": "finishing"}

    @api.get("/api/coach/{job}")
    def coach_report(job: str, x_access_code: str = Header(None)):
        """Scores, coach's take and fixes for every swing of a finished job. Worked out from saved measurements: no GPU."""
        need(job, x_access_code)
        rep = _coach(f"{JOBS}/{job}")
        if rep is None:
            raise HTTPException(404, "No swings to coach in this video")
        return JSONResponse(rep, headers={"Cache-Control": "no-store"})

    @api.get("/api/phases/{job}/{n}")
    def phases_video(job: str, n: int, x_access_code: str = Header(None)):
        """The phase breakdown video for swing n: made on first ask (a few seconds, no GPU), then kept."""
        need(job, x_access_code)
        d = f"{JOBS}/{job}"; sw = _swing_list(d)
        if not 0 <= n < len(sw):
            raise HTTPException(404, "No such swing")
        rep = _coach(d); out = f"{d}/phases_{n}_v{rep['version']}_{rep['shot'] or 'any'}.mp4"
        if not os.path.exists(out):
            import phases
            tmp = f"/tmp/phases_{job}_{n}.mp4"
            try:
                phases.make(sw[n]["dir"], sw[n]["k"], rep["swings"][n], tmp)
                import shutil
                shutil.move(tmp, out); data.commit()
            except Exception as e:
                raise HTTPException(500, f"The breakdown video could not be made: {type(e).__name__}: {str(e)[:160]}")
        return FileResponse(out, media_type="video/mp4", filename="groundies-phase-breakdown.mp4")

    @api.post("/api/redraw/{job}")
    def redraw(job: str, x_access_code: str = Header(None)):
        """Draw a finished job again from what the GPU step saved, when its drawing failed. Uses no GPU time."""
        need(job, x_access_code)
        st = _read_status(job)
        if CODE_DIR not in sys.path:
            sys.path.insert(0, CODE_DIR)
        import hits_first as HFr
        if st.get("state") == "done" and HFr.redrawable(f"{JOBS}/{job}", st.get("summary") or {}):
            _write_status(job, state="gpu_done", step="Drawing again", pct=76)
            return finish(job, x_access_code)
        return {"state": st.get("state")}

    @api.get("/api/jobs")
    def jobs(x_access_code: str = Header(None)):
        """The library: every analysis kept on the Volume, newest first."""
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        _reload()
        out = []; todo = []
        for j in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
            if not _job_ok(j):
                continue
            st = _read_status(j)
            if not st:
                continue
            sm = st.get("summary") or {}
            if st.get("state") == "done" and "score" not in sm:      # analysed before there was a coach: scored now from what was saved, once per container
                if j not in _OLD_SCORES:
                    todo.append(j)
                sm = dict(sm, **_OLD_SCORES.get(j, {}))
            out.append(dict(job=j, state=st.get("state"), mode=st.get("mode") or "clip", created=st.get("created"), name=st.get("name"),
                            seconds=st.get("seconds") or round((sm.get("frames") or 0) / 30), hits=sm.get("hits"), players=sm.get("players"), score=sm.get("score"), shot=sm.get("shot"),
                            has_video=st.get("state") == "done" and not sm.get("no_video"), quiet=round(time.time() - st.get("updated", 0))))
        out.sort(key=lambda r: -(r["created"] or 0))
        if todo and not _OLD_BUSY:                       # reading every old job's measurements takes tens of seconds: done behind the list, shown on its next load
            import threading
            _OLD_BUSY.append(1)

            def fill():
                try:
                    for j in todo:
                        _OLD_SCORES[j] = _score_of(f"{JOBS}/{j}")
                finally:
                    _OLD_BUSY.clear()
            threading.Thread(target=fill, daemon=True).start()
        return JSONResponse(out[:60], headers={"Cache-Control": "no-store"})

    @api.post("/api/delete/{job}")
    def delete(job: str, x_access_code: str = Header(None)):
        """Remove one analysis and everything stored for it."""
        need(job, x_access_code)
        if job in _ACTIVE:
            raise HTTPException(409, "Still working on that one")
        if _read_status(job).get("state") in ("gpu_running", "running") and time.time() - _read_status(job).get("updated", 0) < 180:
            _call(f"{_urls()[1]}/stop/{job}", timeout=60)              # the GPU would otherwise carry on without it
        import shutil
        shutil.rmtree(f"{JOBS}/{job}", ignore_errors=True)
        data.commit()
        return {"ok": True}

    @api.get("/api/status/{job}")
    def status(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        return JSONResponse(_read_status(job), headers={"Cache-Control": "no-store"})

    @api.get("/api/shots/{job}")
    def shots(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/shots.json"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return JSONResponse(json.load(open(p)))

    @api.get("/api/scene/{job}/{n}")
    def scene(job: str, n: int, x_access_code: str = Header(None)):
        """One swing's 3D scene for the page's own-angle viewer (layout: study.export)."""
        need(job, x_access_code)
        try:
            names = json.load(open(f"{JOBS}/{job}/scenes.json"))
        except (OSError, ValueError):
            raise HTTPException(404, "Not ready")
        if not 0 <= n < len(names) or not re.fullmatch(r"(w\d+/)?scene_\d+\.bin", names[n]) or not os.path.exists(f"{JOBS}/{job}/{names[n]}"):
            raise HTTPException(404, "No such swing")
        return FileResponse(f"{JOBS}/{job}/{names[n]}", media_type="application/octet-stream")

    def _studio_paths(job, n):
        try:
            names = json.load(open(f"{JOBS}/{job}/scenes.json"))
        except (OSError, ValueError):
            raise HTTPException(404, "Not ready")
        if not 0 <= n < len(names) or not re.fullmatch(r"(w\d+/)?scene_\d+\.bin", names[n]):
            raise HTTPException(404, "No such swing")
        return f"{JOBS}/{job}/studio_{n}.json", f"{JOBS}/{job}/studio_{n}.mp4"

    @api.post("/api/studio/{job}/{n}")
    def studio_start(job: str, n: int, x_access_code: str = Header(None)):
        """Ask for the studio reel of one swing (the standard athletic body, clothed, with a paddle model). It is drawn
        on a GPU only when asked for, because it costs GPU time. Returns its status; asking again while it runs is safe."""
        need(job, x_access_code); _reload()
        sp, vp = _studio_paths(job, n)
        try:
            st = json.load(open(sp))
        except (OSError, ValueError):
            st = None
        if st and (st.get("state") == "done" and os.path.exists(vp) or st.get("state") == "rendering" and time.time() - st.get("updated", 0) < 120):
            return st
        far = _urls()[1].replace("-analyze.", "-studio.")
        r = _call(f"{far}/render/{job}/{n}", timeout=120)
        if not r:
            raise HTTPException(503, "The studio could not be started. Try again in a minute.")
        if r.get("state") == "busy":                           # one reel at a time on a studio GPU; nothing was started for this swing
            raise HTTPException(409, "The studio is drawing another reel. Try again when that one is done.")
        return r

    @api.get("/api/studio/{job}/{n}")
    def studio_get(job: str, n: int, video: int = 0, x_access_code: str = Header(None)):
        need(job, x_access_code); _reload()
        sp, vp = _studio_paths(job, n)
        if video:
            if not os.path.exists(vp):
                raise HTTPException(404, "Not ready")
            return FileResponse(vp, media_type="video/mp4", filename="groundies-studio-reel.mp4")
        try:
            st = json.load(open(sp))
        except (OSError, ValueError):
            st = None
        if CODE_DIR not in sys.path:
            sys.path.insert(0, CODE_DIR)
        import studio_post                                     # no Blender in it: only the rule for a reel that stopped part-way
        return studio_post.status_view(st, time.time(), os.path.exists(vp))

    @api.get("/api/study/{job}")
    def study(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/study.mp4"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return FileResponse(p, media_type="video/mp4", filename="groundies-3d-study.mp4")

    @api.get("/api/steps/{job}")
    def steps(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/steps.mp4"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return FileResponse(p, media_type="video/mp4", filename="groundies-teaching-steps.mp4")

    @api.get("/api/video/{job}")
    def video(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/breakdown.mp4"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return FileResponse(p, media_type="video/mp4", filename="groundies-breakdown.mp4")

    return api


@app.function(image=gpu_image, gpu=GPU_TYPES, cpu=GPU_CPU,
              memory=GPU_RAM_MB,
              volumes={"/models": models, "/data": data}, secrets=[access, stage], timeout=3000,
              max_containers=1, scaledown_window=90, restrict_modal_access=True)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def analyze():
    import json, shutil, subprocess, sys, time
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["x-access-code", "content-type"])

    @api.get("/alive")
    def alive(x_access_code: str = Header(None)):
        """Modal shuts a container down a few minutes after its last request, and the work here runs in the background,
        so these small calls are what keep it going. The container makes them itself (see _beat), and so does the page."""
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        return {"ok": True}

    def core():
        if CODE_DIR not in sys.path:
            sys.path.insert(0, CODE_DIR)
        import gpu_core
        return gpu_core

    def run_hits(job, d, again=0):
        """Whole-video mode, stage 2: 3D body and paddle for the hitter in each clip. Resumable. The hits are shared
        with the worker function's GPUs (see _share_out); if none of them answers, this GPU does them all."""
        p = json.load(open(f"{d}/plan.json"))
        n = len(p["windows"])
        todo = [k for k, w in enumerate(p["windows"])
                if not (os.path.exists(f"{d}/{w['dir']}/shot.npz") or os.path.exists(f"{d}/{w['dir']}/skip.txt"))]
        before = n - len(todo)
        gpu_before = _read_status(job).get("gpu_seconds", 0)
        me = _urls()[1]
        far = me.replace("-analyze.", "-worker.")
        extra = _extra_gpus(p["windows"], todo) if far and far != me else 0         # an address we cannot turn into the worker's: go alone

        def report(count, seconds, gpus):
            step, pct = _hits_progress(p, before, count, n, gpus)
            _write_status(job, step=step, pct=pct, gpu_seconds=round(gpu_before + seconds))

        # The call below can outlast its timeout: Modal answers a request still running at 150 seconds with a redirect
        # that urllib follows, up to about 750 seconds in all. _share_out's patience is what bounds the wait.
        done, gone = _share_out(todo, lambda k: _window(job, k, core()), lambda k: _call(f"{far}/win/{job}/{k}?dir={p['windows'][k]['dir']}", timeout=300),
                                lambda: job in _STOP, extra, report)
        if gone:                                               # an extra GPU, with a fresh view of the Volume, found the job deleted.
            _GONE.add(job)                                     # Stop writing to it, but do not delete on its word alone: if it was
            _STOP.add(job)                                     # wrong, the job goes quiet and Resume picks it up from the Volume.
            return None
        if job in _STOP:                                       # deleted while it ran: leave nothing behind
            shutil.rmtree(d, ignore_errors=True)
            data.commit()
            return None
        if p.get("scout"):
            # The tapped player has been followed through the whole stretch. Find their swings, cut a clip round each,
            # and go round again for the full analysis of those clips.
            if CODE_DIR not in sys.path:                       # not yet there when every piece was already done (a resumed job)
                sys.path.insert(0, CODE_DIR)
            import hits_first
            prm = json.load(open(f"{d}/params.json"))
            _write_status(job, step="Finding your player's swings", pct=45)
            left = _take_in_others(p, d)                       # the other GPUs' results are in their saves, not in this container's copy
            if left and again < 2:                             # some pieces have no result here: do them on this GPU, then come back
                return run_hits(job, d, again + 1)
            p2 = hits_first.swing_plan(d, f"{d}/clip.mp4", None if prm.get("slowmo") else 30.0)
            ns, seen = len(p2.get("swings", [])), p2.get("scout_followed", 0)
            _write_status(job, candidates=ns, pct=45, scout_pieces=len(p["windows"]), scout_pieces_with_player=seen,
                          step=(f"Found {ns} swing{'' if ns == 1 else 's'} by your player" if seen else "Could not find your player in the video"))
            with _LOCK:
                data.commit()                                  # the new clips, for the other GPUs to see
            return run_hits(job, d)
        _write_status(job, state="gpu_done", step="Reading each shot", pct=75)
        return "gpu_done"

    def run_clip(job, d, prm):
        """Clip mode: one short stretch, every player, every frame, then shots and video in the same call."""
        t0 = time.time()
        _write_status(job, step="Preparing the clip", pct=8, started=t0)
        W, H, T = _prepare_clip(d, prm)
        res = core().run_core(d, 4, progress=lambda m: _write_status(job, step=m))
        os.replace(f"{d}/out/shot.npz", f"{d}/shot.npz")
        try:                                                   # clip mode holds the most in memory (every player, every frame):
            json.dump(res, open(f"{d}/timing.json", "w"), default=str)      # the peak that GPU_RAM_MB should be set from
        except Exception:
            pass
        env = dict(os.environ, PYTHONPATH=CODE_DIR)
        _write_status(job, step="Tracking the ball and reading each shot", pct=80)
        a = [sys.executable, f"{CODE_DIR}/shots.py", d, f"{d}/clip.mp4", "auto"] + ([] if prm["slowmo"] else ["30"])
        r1 = subprocess.run(a, capture_output=True, text=True, env=env, cwd="/tmp")
        _write_status(job, step="Drawing the breakdown video", pct=90)
        scratch = f"/tmp/draw_{job}_clip"
        r2 = subprocess.run([sys.executable, f"{CODE_DIR}/render.py", d, f"{d}/clip.mp4", f"{d}/breakdown.mp4"] + ([] if prm["slowmo"] else ["30"]),
                            capture_output=True, text=True, env=dict(env, GROUNDIES_TMP=scratch), cwd="/tmp")
        if not os.path.exists(f"{d}/breakdown.mp4"):
            open(f"{d}/error.txt", "a").write((r2.stderr or "")[-3000:] + "\n")
            raise RuntimeError("Drawing the video failed")
        has_study = has_steps = False; scenes = []
        if os.path.exists(f"{scratch}/game_scene.npz"):
            try:
                r = subprocess.run([sys.executable, f"{CODE_DIR}/study.py", f"{d}/study.mp4", scratch], capture_output=True, text=True,
                                   env=dict(env, STUDY_HIT="0", STUDY_EXPORT=f"{d}/scene_0.bin", STUDY_FIT=f"{d}/fit_0.bin"), cwd="/tmp", timeout=STUDY_LIMIT)
                has_study = r.returncode == 0 and os.path.exists(f"{d}/study.mp4")
                if os.path.exists(f"{d}/scene_0.bin"):
                    scenes = ["scene_0.bin"]; json.dump(scenes, open(f"{d}/scenes.json", "w"))
                rs = subprocess.run([sys.executable, f"{CODE_DIR}/breakdown.py", f"{d}/steps.mp4", scratch],
                                    capture_output=True, text=True, env=dict(env, STUDY_HIT="0"), cwd="/tmp", timeout=STUDY_LIMIT)
                has_steps = rs.returncode == 0 and os.path.exists(f"{d}/steps.mp4")
            except Exception as e:
                open(f"{d}/study_error.txt", "w").write(f"{type(e).__name__}: {e}"[-2000:])
        shutil.rmtree(scratch, ignore_errors=True)
        if r1.returncode != 0:
            open(f"{d}/error.txt", "a").write((r1.stderr or "")[-3000:] + "\n")
        _write_status(job, state="done", step="Done", pct=100, finished=time.time(),
                      summary=dict(mode="clip", players=res.get("players"), frames=res.get("frames"), size=[W, H],
                                   shots_ok=r1.returncode == 0, gpu_seconds=round(time.time() - t0),
                                   study=has_study, steps=has_steps, scenes=len(scenes)))
        return "done"

    @api.post("/stop/{job}")
    def stop(job: str, x_access_code: str = Header(None)):
        """Called when a job is deleted: stop keeping this container up for it, and stop after the clip it is on."""
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if job in _ACTIVE:
            _STOP.add(job)
        return {"ok": True}

    @api.post("/run/{job}")
    def run(job: str, x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if not _job_ok(job):
            raise HTTPException(404, "No such job")
        _reload()
        d = f"{JOBS}/{job}"
        if not os.path.exists(f"{d}/params.json"):
            raise HTTPException(404, "No such job")
        if job in _GONE:                                       # it is on the Volume after all: an extra GPU was wrong to call it deleted
            _GONE.discard(job)
            _STOP.discard(job)
        hits = json.load(open(f"{d}/params.json")).get("mode", "clip") == "hits"
        working = "gpu_running" if hits else "running"
        prm = _claim(job, ("planned" if hits else "uploaded",), working, "Starting the GPU")
        if prm is None:
            return {"state": _read_status(job).get("state")}
        web_url, me = _urls()
        limit = 2700
        if hits:                                               # about 1 GPU-second a frame has been measured; three times that is a hang
            try:
                pl = json.load(open(f"{d}/plan.json"))           # a scouting plan counts only the scouting (every other frame); the
                limit = 900 + 3 * pl["gpu_frames"] * (3 if pl.get("scout") else 1)     # swings' clips after it can add up to the whole video again
            except Exception:
                pass
        _background(job, (lambda: run_hits(job, d)) if hits else (lambda: run_clip(job, d, prm)), (f"{me}/alive", "GET"), limit,
                    {"gpu_done": f"{web_url}/api/finish/{job}"})
        return {"state": working}

    return api


@app.function(image=gpu_image, gpu=GPU_TYPES, cpu=GPU_CPU, memory=GPU_RAM_MB,
              volumes={"/models": models, "/data": data}, secrets=[access, stage], timeout=1800,
              max_containers=EXTRA_GPUS, scaledown_window=60, restrict_modal_access=True)
@modal.asgi_app()
def worker():
    """An extra GPU for whole-video mode. It takes one hit at a time from the GPU that is running the job, and the
    request stays open until that hit is done, so nothing else has to keep this container up."""
    import shutil, sys
    from fastapi import FastAPI, Header, HTTPException

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.post("/win/{job}/{k}")
    @api.get("/win/{job}/{k}")          # not expected to be reached: when a request runs past 150 seconds Modal redirects the caller
    def win(job: str, k: int, dir: str = "", x_access_code: str = Header(None)):   # to a result address that it serves itself, without calling this again
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if not _job_ok(job):
            raise HTTPException(404, "No such job")
        data.reload()                                          # safe: this container does one hit at a time
        d = f"{JOBS}/{job}"
        if not os.path.exists(f"{d}/params.json"):
            return {"state": "gone"}                           # deleted: the GPU running the job stops on this
        if not os.path.exists(f"{d}/plan.json"):
            raise HTTPException(404, "No such job")
        if _read_status(job).get("state") != "gpu_running":
            return {"state": "late"}                           # the job has moved on without this request: do no work for it
        if CODE_DIR not in sys.path:
            sys.path.insert(0, CODE_DIR)
        import gpu_core, json, traceback
        w = json.load(open(f"{d}/plan.json"))["windows"]
        if dir and not (0 <= k < len(w) and w[k]["dir"] == dir):
            return {"state": "late"}                           # asked for a scouting piece, but the plan has since become the swings' clips
        if not 0 <= k < len(w):
            raise HTTPException(404, "No such hit")
        wd = f"{d}/{w[k]['dir']}"
        seconds, fault = 0.0, None
        if not (os.path.exists(f"{wd}/shot.npz") or os.path.exists(f"{wd}/skip.txt")):
            try:
                seconds = _window(job, k, gpu_core, strict=True)
            except Exception:
                fault = traceback.format_exc()                 # a fault here is not "not a hit": the first GPU tries it again
        shutil.rmtree(f"{wd}/out", ignore_errors=True)
        if fault:
            try:
                open(f"{wd}/worker_error.txt", "a").write(fault + "\n")
            except Exception:
                pass
        data.commit()
        data.reload()
        if not os.path.exists(f"{d}/params.json"):             # the job was deleted meanwhile: leave nothing behind
            shutil.rmtree(d, ignore_errors=True)
            data.commit()
            return {"state": "gone"}
        if fault:
            return {"state": "error", "seconds": 0}
        return {"state": "ok" if os.path.exists(f"{wd}/shot.npz") else "skip", "seconds": round(seconds, 1)}

    return api


STUDIO_BEFORE, STUDIO_AFTER = 24, 18        # video frames of the swing kept either side of contact
STUDIO_SUB, STUDIO_FPS = 4, 60              # four drawn frames per video frame at 60 a second: half speed, smooth


@app.function(image=studio_image, gpu=["A10G", "L4", "L40S"], cpu=2, memory=8192, volumes={"/data": data}, secrets=[access, stage],
              timeout=3000, max_containers=2, scaledown_window=60, restrict_modal_access=True)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def studio():
    import json, re, shutil, subprocess, sys, threading, time
    from fastapi import FastAPI, Header, HTTPException

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    busy = threading.Lock()

    @api.get("/alive")
    def alive(x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        return {"ok": True}

    def put(sp, **kw):
        try:
            st = json.load(open(sp))
        except (OSError, ValueError):
            st = {}
        st.update(kw, updated=time.time()); tmp = sp + ".tmp"; json.dump(st, open(tmp, "w")); os.replace(tmp, sp)
        with _LOCK:
            data.commit()
        return st

    def work(job, n, name, sp, vp, me):
        d = f"{JOBS}/{job}"; out = f"/tmp/studio_{job}_{n}"; t0 = time.time()
        try:
            shutil.rmtree(out, ignore_errors=True)
            fit = f"{d}/{name.replace('scene_', 'fit_')}"; src = fit if os.path.exists(fit) else f"{d}/{name}"
            b = open(src, "rb").read(4096 * 64); hn = int.from_bytes(b[:4], "little")
            head = json.loads(open(src, "rb").read(4 + hn)[4:]); hit = int(head["hit"]); F = int(head["frames"])
            f0, f1 = max(0, hit - STUDIO_BEFORE) * STUDIO_SUB, min(F - 1, hit + STUDIO_AFTER) * STUDIO_SUB
            total = f1 - f0 + 1; put(sp, state="rendering", done=0, total=total, fit=src == fit, started=t0, error=None)
            env = dict(os.environ, STUDIO_SUB=str(STUDIO_SUB))
            p = subprocess.Popen([sys.executable, f"{CODE_DIR}/studio.py", src, f"{CODE_DIR}/fit_garments.npz", out, str(f0), str(f1)],
                                 stdout=subprocess.DEVNULL, stderr=open(f"{out}.log", "w"), env=env, cwd="/tmp")
            while p.poll() is None:
                time.sleep(10)
                put(sp, done=len([x for x in os.listdir(out) if x.endswith(".png")]) if os.path.isdir(out) else 0)
                _call(f"{me}/alive", method="GET", timeout=20)          # keeps this container up while it draws
                if time.time() - t0 > 2400:
                    p.kill(); raise RuntimeError("the reel took more than 40 minutes and was stopped")
            if p.returncode != 0:
                raise RuntimeError("drawing failed: " + open(f"{out}.log").read()[-600:])
            meta = json.load(open(f"{out}/meta_{f0:05d}.json"))
            meta["first_all"] = f0; meta["paddle_carried_out"] = [k for i in meta.get("paddle_carried", []) for k in range(i * STUDIO_SUB, (i + 1) * STUDIO_SUB)]
            if CODE_DIR not in sys.path:
                sys.path.insert(0, CODE_DIR)
            import studio_post
            # The numbers shown must be this swing's own. The scene sits in its clip's folder beside that clip's
            # shots.json, whose frames count from the clip's start as the scene's do; the hit is matched by frame.
            ev = None
            try:
                clip_dir = os.path.dirname(f"{d}/{name}")
                at = head["a0"] + hit if head.get("a0") is not None else None
                ev = studio_post.pick_event(json.load(open(f"{clip_dir}/shots.json")).get("events", []), at)
            except Exception:
                pass
            info = studio_post.compose(out, vp + ".part.mp4", ev, meta, fps=STUDIO_FPS)
            os.replace(vp + ".part.mp4", vp)
            put(sp, state="done", done=total, seconds=round(time.time() - t0), device=meta.get("device"), info=info,
                paddle_carried=len(meta.get("paddle_carried", [])), ball_note=meta.get("ball_note"), ball_why=meta.get("ball_why"),
                numbers_from_frame=ev.get("frame") if ev else None)
        except Exception as e:
            put(sp, state="failed", error=f"{type(e).__name__}: {e}"[-900:], seconds=round(time.time() - t0))
        finally:
            shutil.rmtree(out, ignore_errors=True)
            busy.release()

    @api.post("/render/{job}/{n}")
    def render(job: str, n: int, x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if not re.fullmatch(r"[0-9a-f]{16}", job):
            raise HTTPException(404, "No such video")
        _reload()
        try:
            names = json.load(open(f"{JOBS}/{job}/scenes.json"))
        except (OSError, ValueError):
            raise HTTPException(404, "Not ready")
        if not 0 <= n < len(names) or not re.fullmatch(r"(w\d+/)?scene_\d+\.bin", names[n]) or not os.path.exists(f"{JOBS}/{job}/{names[n]}"):
            raise HTTPException(404, "No such swing")
        sp, vp = f"{JOBS}/{job}/studio_{n}.json", f"{JOBS}/{job}/studio_{n}.mp4"
        try:                                                   # another studio container may already be on this very reel
            st = json.load(open(sp))
            if st.get("state") == "rendering" and time.time() - st.get("updated", 0) < 120 or st.get("state") == "done" and os.path.exists(vp):
                return st
        except (OSError, ValueError):
            pass
        if not busy.acquire(blocking=False):
            return {"state": "busy"}
        try:
            me = _urls()[1].replace("-analyze.", "-studio.")
            st = put(sp, state="rendering", done=0, total=0, error=None)
            threading.Thread(target=work, args=(job, n, names[n], sp, vp, me), daemon=True).start()
        except Exception:
            busy.release()                                     # or this container would answer 'busy' for the rest of its life
            raise
        return st

    return api
