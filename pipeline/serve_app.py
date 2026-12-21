"""Groundies self-serve: a web page where you upload a clip and get the breakdown back.

Two web functions, both with restrict_modal_access=True (neither can call other Modal functions):

  web      CPU. Serves the page, takes the upload onto the "groundies-data" Volume, and reads job status and
           results back off it.
  analyze  GPU. The page calls it directly with the job id. It trims the clip, runs gpu_core.run_core, then
           shots.py and render.py, writing progress to the Volume as it goes.

Every request needs the access code held in the Modal Secret "groundies-access" (key ACCESS_CODE).
The pipeline's Python files are read from /data/code on the Volume, so a code change is an upload, not an image build.

Deploy:  modal deploy pipeline/serve_app.py   (then give the web function GROUNDIES_ANALYZE_URL, see README)
"""
import modal

app = modal.App("groundies-serve")

gpu_image = modal.Image.from_id("im-GHBOduN3PKspoJMSJJFHxN").pip_install("fastapi[standard]==0.115.6")
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]==0.115.6")
models = modal.Volume.from_name("groundies-models")
data = modal.Volume.from_name("groundies-data")
access = modal.Secret.from_name("groundies-access")

MAX_SECONDS = 12.0
MAX_UPLOAD_MB = 600
CODE_DIR = "/data/code"
JOBS = "/data/jobs"


def _check(code):
    import hmac, os
    want = os.environ.get("ACCESS_CODE", "").strip()          # stray spaces or a newline from the dashboard don't count
    code = str(code or "").strip()
    return bool(want) and bool(code) and hmac.compare_digest(code.encode(), want.encode())


def _job_ok(job):
    import re
    return bool(re.fullmatch(r"[a-f0-9]{16}", job or ""))


def _write_status(job, **kw):
    import json, os, time
    p = f"{JOBS}/{job}/status.json"
    cur = {}
    if os.path.exists(p):
        try:
            cur = json.load(open(p))
        except Exception:
            cur = {}
    cur.update(kw)
    cur["updated"] = time.time()
    tmp = p + ".tmp"
    json.dump(cur, open(tmp, "w"))
    os.replace(tmp, p)
    data.commit()


@app.function(image=web_image, volumes={"/data": data}, secrets=[access], timeout=900,
              max_containers=2, restrict_modal_access=True)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import json, os, re, secrets, time
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def page():
        data.reload()
        html = open(f"{CODE_DIR}/page.html").read()
        cfg = {}
        if os.path.exists("/data/serve_config.json"):
            cfg = json.load(open("/data/serve_config.json"))
        ver = dict(re.findall(r'(VERSION|UPDATED) = "([^"]+)"', open(f"{CODE_DIR}/version.py").read()))
        return (html.replace("__ANALYZE_URL__", cfg.get("analyze_url", "")).replace("__MAX_SECONDS__", str(int(MAX_SECONDS)))
                .replace("__VERSION__", ver.get("VERSION", "?")).replace("__UPDATED__", ver.get("UPDATED", "?")))

    @api.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(page(), headers={"Cache-Control": "no-store"})

    @api.post("/api/check")
    def check(x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        return {"ok": True}

    @api.post("/api/upload")
    async def upload(request: Request, start: float = 0.0, seconds: float = 8.0, slowmo: int = 0,
                     name: str = "clip.mp4", x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if not (0 <= start < 36000) or not (1.0 <= seconds <= MAX_SECONDS):
            raise HTTPException(400, f"Length must be 1 to {int(MAX_SECONDS)} seconds")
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
        json.dump(dict(start=start, seconds=seconds, slowmo=int(bool(slowmo)), input=f"input{ext}", name=name[:120]),
                  open(f"{d}/params.json", "w"))
        _write_status(job, state="uploaded", step="Uploaded", created=time.time(), mb=round(n / 1e6, 1))
        return {"job": job, "mb": round(n / 1e6, 1)}

    def need(job, code):
        if not _check(code):
            raise HTTPException(401, "Wrong access code")
        if not _job_ok(job):
            raise HTTPException(404, "No such job")
        data.reload()
        if not os.path.exists(f"{JOBS}/{job}/status.json"):
            raise HTTPException(404, "No such job")

    @api.get("/api/status/{job}")
    def status(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        return JSONResponse(json.load(open(f"{JOBS}/{job}/status.json")), headers={"Cache-Control": "no-store"})

    @api.get("/api/shots/{job}")
    def shots(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/shots.json"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return JSONResponse(json.load(open(p)))

    @api.get("/api/video/{job}")
    def video(job: str, x_access_code: str = Header(None)):
        need(job, x_access_code)
        p = f"{JOBS}/{job}/breakdown.mp4"
        if not os.path.exists(p):
            raise HTTPException(404, "Not ready")
        return FileResponse(p, media_type="video/mp4", filename="groundies-breakdown.mp4")

    return api


@app.function(image=gpu_image, gpu=["A10G", "L4", "L40S"], cpu=4, memory=16384,
              volumes={"/models": models, "/data": data}, secrets=[access], timeout=3000,
              max_containers=1, restrict_modal_access=True)
@modal.asgi_app()
def analyze():
    import json, os, subprocess, sys, time, traceback
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST"], allow_headers=["x-access-code", "content-type"])

    @api.post("/run/{job}")
    def run(job: str, x_access_code: str = Header(None)):
        if not _check(x_access_code):
            raise HTTPException(401, "Wrong access code")
        if not _job_ok(job):
            raise HTTPException(404, "No such job")
        data.reload()
        d = f"{JOBS}/{job}"
        if not os.path.exists(f"{d}/params.json"):
            raise HTTPException(404, "No such job")
        st = json.load(open(f"{d}/status.json"))
        if st.get("state") in ("running", "done"):
            return {"state": st["state"]}
        t0 = time.time()
        try:
            prm = json.load(open(f"{d}/params.json"))
            _write_status(job, state="running", step="Preparing the clip", started=t0)
            vf = "fps=30,scale='if(gt(iw,2400),2400,iw)':-2"
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(prm["start"]), "-i", f"{d}/{prm['input']}",
                                "-t", str(prm["seconds"]), "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                                "-crf", "15", "-pix_fmt", "yuv420p", f"{d}/clip.mp4"], capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(f"{d}/clip.mp4"):
                raise RuntimeError("Could not read that video file")
            import cv2
            cap = cv2.VideoCapture(f"{d}/clip.mp4")
            W, H, T = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
            cap.release()
            if T < 20:
                raise RuntimeError("That part of the video is too short. Check the start time.")
            if H > W:
                raise RuntimeError("Upright (portrait) video is not supported yet. Film with the phone sideways.")
            sys.path.insert(0, CODE_DIR)
            import importlib, gpu_core
            importlib.reload(gpu_core)
            res = gpu_core.run_core(d, 4, progress=lambda m: _write_status(job, step=m))
            os.replace(f"{d}/out/shot.npz", f"{d}/shot.npz")
            env = dict(os.environ, PYTHONPATH=CODE_DIR)
            _write_status(job, step="Tracking the ball and reading each shot")
            a = [sys.executable, f"{CODE_DIR}/shots.py", d, f"{d}/clip.mp4", "auto"] + ([] if prm["slowmo"] else ["30"])
            r1 = subprocess.run(a, capture_output=True, text=True, env=env, cwd="/tmp")
            _write_status(job, step="Drawing the breakdown video")
            r2 = subprocess.run([sys.executable, f"{CODE_DIR}/render.py", d, f"{d}/clip.mp4", f"{d}/breakdown.mp4"],
                                capture_output=True, text=True, env=env, cwd="/tmp")
            if not os.path.exists(f"{d}/breakdown.mp4"):
                raise RuntimeError("Drawing the video failed: " + (r2.stderr or "")[-300:])
            summary = dict(players=res.get("players"), frames=res.get("frames"), size=[W, H], shots_ok=r1.returncode == 0,
                           gpu_seconds=round(time.time() - t0))
            if r1.returncode != 0:
                summary["shots_error"] = (r1.stderr or "")[-300:]
            for f_ in (prm["input"],):               # the original upload is not kept
                try:
                    os.remove(f"{d}/{f_}")
                except OSError:
                    pass
            _write_status(job, state="done", step="Done", summary=summary, finished=time.time())
            return {"state": "done"}
        except Exception as e:
            msg = str(e) if isinstance(e, RuntimeError) else "Something went wrong during analysis"
            _write_status(job, state="error", step=msg, detail=traceback.format_exc()[-1500:], finished=time.time())
            return {"state": "error", "message": msg}

    return api
