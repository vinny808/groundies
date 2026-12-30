"""Match labelled hits and paddle angles to pipeline output. No OpenCV: safe to import from tests."""
from __future__ import annotations

import json
import os


def load_labels(path):
    with open(path) as f:
        return json.load(f)


def hit_frames(labels):
    return [int(h["frame"]) for h in labels.get("hits") or []]


def match_hits(true_frames, pred_frames, tol):
    """Greedy match: each labelled hit takes the closest unused prediction within tol frames."""
    true_frames = [int(t) for t in true_frames]
    pred_frames = [int(p) for p in pred_frames]
    used = set()
    pairs = []
    missed = []
    for t in true_frames:
        best = None
        for i, p in enumerate(pred_frames):
            if i in used:
                continue
            err = abs(p - t)
            if err <= tol and (best is None or err < best[0]):
                best = (err, i, p)
        if best is None:
            missed.append(t)
        else:
            used.add(best[1])
            pairs.append(dict(label=t, pred=best[2], error=best[2] - t))
    false = [p for i, p in enumerate(pred_frames) if i not in used]
    n_true = len(true_frames)
    n_pred = len(pred_frames)
    n_hit = len(pairs)
    recall = (n_hit / n_true) if n_true else None
    precision = (n_hit / n_pred) if n_pred else (1.0 if n_true == 0 else 0.0)
    abs_err = [abs(p["error"]) for p in pairs]
    mean_err = (sum(abs_err) / len(abs_err)) if abs_err else None
    return dict(
        labelled=n_true,
        predicted=n_pred,
        matched=n_hit,
        recall=None if recall is None else round(recall, 4),
        precision=round(precision, 4),
        missed=missed,
        false_alarms=false,
        pairs=pairs,
        contact_frame_error_mean=None if mean_err is None else round(mean_err, 3),
        contact_frame_error_max=None if not abs_err else int(max(abs_err)),
        tolerance_frames=tol,
    )


def hits_from_shots(shots):
    """Read hit frames from a pipeline shots.json (clip or whole-video)."""
    events = shots.get("events") if isinstance(shots, dict) else shots
    out = []
    for e in events or []:
        if e.get("event") == "hit" or e.get("kind") == "hit":
            out.append(int(e["frame"]))
    return out


def paddle_from_labels(labels):
    rows = []
    for a in labels.get("paddle_angles") or []:
        face = a.get("face_deg")
        if face is None and a.get("degrees") is not None:
            d = abs(float(a["degrees"]))
            oc = a.get("open_closed") or "open"
            face = 0.0 if oc == "flat" else (-d if oc == "closed" else d)
        if face is None:
            continue
        rows.append(dict(frame=int(a["frame"]), face_deg=float(face), player=a.get("player"), note=a.get("note")))
    return rows


def predicted_face_at(preds, frame, player=None, slack=2, fps=30):
    """preds: list of {frame, face_deg, player?} or a dict frame -> face_deg."""
    if isinstance(preds, dict) and ("shots" in preds or "events" in preds):
        rows = []
        src = list(preds.get("shots") or []) + [e for e in (preds.get("events") or []) if e.get("event") == "hit" or e.get("kind") == "hit"]
        for s in src:
            if s.get("face_deg") is None:
                continue
            fr = s.get("frame")
            if fr is None and s.get("time_s") is not None:
                fr = int(round(float(s["time_s"]) * fps))
            if fr is None:
                continue
            rows.append(dict(frame=int(fr), face_deg=float(s["face_deg"]), player=s.get("player")))
        preds = rows
    if isinstance(preds, dict):
        if frame in preds:
            return float(preds[frame])
        if str(frame) in preds:
            return float(preds[str(frame)])
        best = None
        for k, v in preds.items():
            try:
                fk = int(k)
            except (TypeError, ValueError):
                continue
            err = abs(fk - frame)
            if err <= slack and (best is None or err < best[0]):
                best = (err, float(v))
        return None if best is None else best[1]
    def pick(use_player):
        best = None
        for p in preds or []:
            if use_player and player and p.get("player") and str(p.get("player")).lower() != str(player).lower():
                continue
            err = abs(int(p["frame"]) - frame)
            if err <= slack and (best is None or err < best[0]):
                best = (err, float(p["face_deg"]))
        return None if best is None else best[1]
    got = pick(True)
    return got if got is not None else pick(False)


def score_paddle(labels, preds, slack=2):
    labelled = paddle_from_labels(labels)
    fps = float(labels.get("fps") or 30)
    rows = []
    missing = []
    for a in labelled:
        got = predicted_face_at(preds, a["frame"], a.get("player"), slack=slack, fps=fps)
        if got is None:
            missing.append(a["frame"])
            rows.append(dict(frame=a["frame"], labelled=a["face_deg"], predicted=None, error=None))
        else:
            rows.append(dict(frame=a["frame"], labelled=a["face_deg"], predicted=round(got, 2), error=round(got - a["face_deg"], 2)))
    errs = [abs(r["error"]) for r in rows if r["error"] is not None]
    return dict(
        labelled=len(labelled),
        compared=len(errs),
        missing=missing,
        mean_abs_error_deg=None if not errs else round(sum(errs) / len(errs), 2),
        max_abs_error_deg=None if not errs else round(max(errs), 2),
        rows=rows,
    )


def find_label_files(labels_dir):
    if not os.path.isdir(labels_dir):
        return []
    names = [n for n in os.listdir(labels_dir) if n.endswith(".json")]
    names.sort()
    return [os.path.join(labels_dir, n) for n in names]


def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]
