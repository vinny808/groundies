"""Score likely-hit detection against a labels file.  python eval_hits.py labels/<name>.json <track.npz> [more tracks]
A track file holds the whole-video ball path ("ball") and camera-motion matrices ("C") saved by hits_first.plan (ball.npz)."""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ball_track as BT, hits_first as HF

def score(labels, track, size=(2346, 1320)):
    z = np.load(track); ball = z["ball"]; C = list(z["C"]); T = len(C); s = size[0] / 1280.0
    ev, _ = BT.events(ball, C, np.zeros((0, T, 4, 4), bool), s)
    cand = HF.likely_hits(ev, s, ball, size); tol = labels.get("tolerance_frames", 6) + 6
    true = [h["frame"] for h in labels["hits"]]
    found = [t for t in true if any(abs(c["frame"] - t) <= tol for c in cand)]
    false = [c for c in cand if not any(abs(c["frame"] - t) <= tol for t in true)]
    return dict(track=os.path.basename(track), hits_found=f"{len(found)} of {len(true)}", missed=[t for t in true if t not in found],
                false_alarms=len(false), false_at=[(c["frame"], c["why"]) for c in false], candidates=[c["frame"] for c in cand])

if __name__ == "__main__":
    L = json.load(open(sys.argv[1]))
    for t in sys.argv[2:]:
        print(json.dumps(score(L, t)))
