"""Groundies GPU step as batch functions on Modal.

  run_shot      one clip, up to four players, every frame            (<folder>/clip.mp4 -> <folder>/out/shot.npz)
  run_windows   a hits-first job: the short clips that hits_first.py cut around each hit, one after another
                in a single container so the models load once        (<job>/wNN/clip.mp4 -> <job>/wNN/shot.npz)

Both read the pipeline code from /data/code on the "groundies-data" Volume (gpu_core.py does the work).
SAM 3D Body weights (facebook/sam-3d-body-dinov3, gated on Hugging Face, see its licence) are expected on the
"groundies-models" Volume under /models/sam-3d-body-dinov3/.

Deploy:   modal deploy pipeline/modal_app.py
"""
import modal

app = modal.App("groundies-pipeline")

# Prebuilt image in the project's Modal workspace: torch 2.5.1 + cu124, detectron2,
# SAM 3D Body at /opt/sam-3d-body, SAM 2 at /opt/sam2 with weights at /opt/sam2w/sam2.1_hiera_large.pt.
# An image id only works inside the workspace that built it; rebuild from those parts elsewhere.
image = modal.Image.from_id("im-GHBOduN3PKspoJMSJJFHxN")
models = modal.Volume.from_name("groundies-models")
data = modal.Volume.from_name("groundies-data")
CODE_DIR = "/data/code"


@app.function(image=image, gpu=["A10G", "L4", "L40S"], volumes={"/models": models, "/data": data},
              timeout=2400, restrict_modal_access=True)
def run_shot(clip_dir: str = "/data/clip", max_players: int = 4):
    import sys, traceback
    out = {}
    try:
        data.reload()
        sys.path.insert(0, CODE_DIR)
        import gpu_core
        out = gpu_core.run_core(clip_dir, max_players)
        data.commit()
    except Exception:
        out["error"] = traceback.format_exc()[-2500:]
    return out


@app.function(image=image, gpu=["A10G", "L4", "L40S"], volumes={"/models": models, "/data": data},
              timeout=3000, restrict_modal_access=True)
def run_windows(job_dir: str):
    import sys, os, json, time, traceback
    res = {"windows": []}
    t0 = time.time()
    try:
        data.reload()
        sys.path.insert(0, CODE_DIR)
        import gpu_core
        plan = json.load(open(f"{job_dir}/plan.json"))
        for w in plan["windows"]:
            d = f"{job_dir}/{w['dir']}"
            t1 = time.time()
            try:
                r = gpu_core.run_core(d, int(plan.get("players", 1)), focus=tuple(w["focus"]) if w.get("focus") else None)
                os.replace(f"{d}/out/shot.npz", f"{d}/shot.npz")
                r = {k: r.get(k) for k in ("frames", "players", "focus_gap_px", "paddle_frames", "body_secs", "detect_secs", "paddle_track_secs")}
            except Exception as e:
                r = {"error": str(e)[:300]}
            r["dir"] = w["dir"]; r["secs"] = round(time.time() - t1, 1)
            res["windows"].append(r)
            data.commit()
        res["total_secs"] = round(time.time() - t0, 1)
    except Exception:
        res["error"] = traceback.format_exc()[-2500:]
    return res
