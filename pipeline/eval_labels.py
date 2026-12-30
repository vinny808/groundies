"""Score every labels file against pipeline output.

  python eval_labels.py
  python eval_labels.py --labels labels --runs eval_runs

Looks in pipeline/labels/*.json. For each file stem, looks for a matching folder:

  pipeline/eval_runs/<stem>/ball.npz                 hit candidates (same as eval_hits.py)
  pipeline/eval_runs/<stem>/shots.json               confirmed hits, and face_deg when render.py wrote it
  pipeline/eval_runs/<stem>/shots_from_picture.json  face_deg at hits, from render.py
  pipeline/eval_runs/<stem>/shot.npz                 3D paddles; used for still paddle-angle frames
  pipeline/eval_runs/<stem>/clip.mp4                 optional; only needed if shot.npz is scored

Prints one JSON object per labels file, then a summary across the set.
eval_hits.py is unchanged in how it is called: python eval_hits.py labels/<name>.json <track.npz>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import label_score as LS


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _size_from_plan(run_dir, default=(2346, 1320)):
    plan = _load(os.path.join(run_dir, "plan.json"))
    if plan and plan.get("size"):
        return tuple(plan["size"])
    return default


def score_hits_from_track(labels, track, size):
    import eval_hits
    return eval_hits.score(labels, track, size=size)


def face_series_from_shot(shot_npz):
    """Paddle face pitch in degrees at every frame, same convention as render.py (positive = open)."""
    import numpy as np
    import shotlib as SL

    Z = np.load(shot_npz)
    W, H = [int(v) for v in Z["WH"]]
    shp = tuple(int(x) for x in Z["mshape"])
    masks = np.ascontiguousarray(np.unpackbits(Z["masks"], axis=-1)[..., : shp[3]]).view(bool)
    P, T = shp[0], shp[1]
    f = float(np.median(Z["focal_length"]))
    cam = Z["pred_cam_t"].astype(np.float32)
    k = np.ones(5) / 5
    cam_s = np.stack([np.stack([np.convolve(np.pad(cam[p, :, c], 2, mode="edge"), k, mode="valid") for c in range(3)], 1) for p in range(P)])
    V = Z["pred_vertices"].astype(np.float32) + cam_s[:, :, None, :]
    K = Z["pred_keypoints_3d"].astype(np.float32) + cam[:, :, None, :]
    feet = np.concatenate([np.stack([v[np.argsort(-v[:, 1])[:40]].mean(0) for v in V[p]]) for p in range(P)])
    best = None
    for th in np.radians(np.arange(-60, 60.5, 0.5)):
        d = feet[:, 1] * np.cos(th) + feet[:, 2] * np.sin(th)
        c = np.median(d)
        e = np.median(np.abs(d - c))
        if best is None or e < best[0]:
            best = (e, th, c)
    _, th, _ = best
    down = np.array([0, np.cos(th), np.sin(th)], np.float32)
    right = np.array([1, 0, 0], np.float32)
    fwd = np.cross(right, down)
    Mw = np.stack([right, -down, fwd])
    names = ["Blue", "Orange", "Green", "Pink"]
    series = []
    for p in range(P):
        R = SL.fit_paddle(K[p], masks[p], f, W, H)
        if R is None:
            continue
        Nw = R["N"].astype(np.float32) @ Mw.T
        pitch = np.degrees(np.arcsin(np.clip(Nw[:, 1], -1, 1)))
        series.append(dict(player=names[p] if p < len(names) else str(p), pitch=pitch, measured=R["measured"]))
    return series, T


def preds_from_series(series, frame):
    rows = []
    for s in series:
        if 0 <= frame < len(s["pitch"]):
            rows.append(dict(frame=int(frame), face_deg=float(s["pitch"][frame]), player=s["player"]))
    return rows


def score_one(labels_path, run_dir):
    labels = LS.load_labels(labels_path)
    stem = LS.stem_of(labels_path)
    out = dict(labels=os.path.basename(labels_path), stem=stem, run=run_dir if os.path.isdir(run_dir) else None,
               hits_labelled=len(labels.get("hits") or []), paddle_labelled=len(labels.get("paddle_angles") or []))
    if not os.path.isdir(run_dir):
        out["status"] = "no pipeline output in eval_runs/" + stem
        return out

    tol_label = int(labels.get("tolerance_frames", 6))
    shots = _load(os.path.join(run_dir, "shots.json"))
    if shots:
        pred = LS.hits_from_shots(shots)
        out["confirmed_hits"] = LS.match_hits(LS.hit_frames(labels), pred, tol_label)

    track = os.path.join(run_dir, "ball.npz")
    if os.path.exists(track):
        try:
            out["candidates"] = score_hits_from_track(labels, track, _size_from_plan(run_dir))
        except Exception as e:
            out["candidates_error"] = str(e)[:200]

    paddle_preds = None
    if shots and any(e.get("face_deg") is not None for e in (shots.get("events") or []) if e.get("event") == "hit"):
        paddle_preds = shots
    pic = _load(os.path.join(run_dir, "shots_from_picture.json"))
    if paddle_preds is None and pic:
        paddle_preds = pic
    shot = os.path.join(run_dir, "shot.npz")
    if os.path.exists(shot) and labels.get("paddle_angles"):
        try:
            series, _T = face_series_from_shot(shot)
            rows = []
            for a in labels.get("paddle_angles") or []:
                rows.extend(preds_from_series(series, int(a["frame"])))
            paddle_preds = rows
        except Exception as e:
            out["paddle_error"] = str(e)[:200]
    if labels.get("paddle_angles"):
        if paddle_preds is None:
            out["paddle"] = dict(labelled=len(labels["paddle_angles"]), compared=0,
                                 note="no shot.npz or shots_from_picture.json with face angles")
        else:
            out["paddle"] = LS.score_paddle(labels, paddle_preds)
    out["status"] = "scored"
    return out


def summarise(rows):
    recalls, precs, ferr, perr = [], [], [], []
    for r in rows:
        block = r.get("confirmed_hits") or r.get("candidates")
        if isinstance(block, dict) and "recall" in block:
            if block.get("recall") is not None:
                recalls.append(block["recall"])
            if block.get("precision") is not None:
                precs.append(block["precision"])
            if block.get("contact_frame_error_mean") is not None:
                ferr.append(block["contact_frame_error_mean"])
        pad = r.get("paddle") or {}
        if pad.get("mean_abs_error_deg") is not None:
            perr.append(pad["mean_abs_error_deg"])
    def avg(xs):
        return None if not xs else round(sum(xs) / len(xs), 4)
    return dict(files=len(rows), scored=sum(1 for r in rows if r.get("status") == "scored"),
                mean_recall=avg(recalls), mean_precision=avg(precs),
                mean_contact_frame_error=avg(ferr), mean_paddle_face_error_deg=avg(perr))


def main(argv=None):
    p = argparse.ArgumentParser(description="Score every labels file against pipeline output.")
    p.add_argument("--labels", default=os.path.join(HERE, "labels"))
    p.add_argument("--runs", default=os.path.join(HERE, "eval_runs"))
    args = p.parse_args(argv)
    files = LS.find_label_files(args.labels)
    if not files:
        print(json.dumps(dict(error="no labels JSON in " + args.labels)))
        return 1
    rows = []
    for path in files:
        row = score_one(path, os.path.join(args.runs, LS.stem_of(path)))
        rows.append(row)
        print(json.dumps(row))
    print(json.dumps(dict(summary=summarise(rows))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
