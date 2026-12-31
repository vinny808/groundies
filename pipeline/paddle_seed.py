"""Finding the paddle in the hitter's own hand, so the outline tracker starts from it often and cannot wander off.

What was wrong (measured on the owner's 6-second clip, 179 frames): the only starts the tracker got were COCO
"tennis racket" detections, 3 frames in 179, and nothing tied the tracked outline to the player. It followed the
other player's paddle across the net and lost the hitter's in frames where it was plain to see.

Two things here:
  - seeds: an open-vocabulary detector (OWLv2) looks at an enlarged crop round each of the player's hands and boxes
    "a pickleball paddle". Only confident boxes that touch the hand and are paddle-sized are kept. Checked by eye on
    that clip: boxes scoring 0.45 and over were the paddle; boxes under about 0.35 were often the net, a leg or the
    other player, so those are never used.
  - leash: after tracking, an outline that does not reach the player's hand, or is far too big to be a paddle, is
    dropped for that frame. No paddle is better than somebody else's.
"""
import numpy as np

SEED_MIN = 0.42            # detector score a box needs to start the tracker
WORDS = [["a pickleball paddle", "a paddle", "a table tennis racket"]]
HANDS = ((41, 8, list(range(21, 41))), (62, 7, list(range(42, 62))))     # wrist, elbow, hand points: right, left
CROP = 3.6                 # crop side, in forearm lengths
FORE_MIN = 60.0            # pixels: a shorter forearm in the picture is treated as this long


def hand_boxes(k2):
    """For one frame's 70 picture keypoints: [(hand centre, forearm length in pixels)] for the right and left hand."""
    out = []
    for wr, el, pts in HANDS:
        out.append((k2[pts].mean(0), max(FORE_MIN, float(np.linalg.norm(k2[wr] - k2[el])))))
    return out


def box_ok(box, hand, fore):
    """Is this box a paddle in this hand? It must touch the hand and be paddle-sized against the forearm."""
    x0, y0, x1, y1 = [float(v) for v in box]
    gap = float(np.hypot(max(x0 - hand[0], 0, hand[0] - x1), max(y0 - hand[1], 0, hand[1] - y1)))
    long_, short = max(x1 - x0, y1 - y0), min(x1 - x0, y1 - y0)
    return gap < 0.3 * fore and 0.45 * fore < long_ < 2.4 * fore and short > 0.08 * fore


def spread(frames, most):
    """At most `most` of the given frame numbers, spread evenly through them (first and last kept)."""
    frames = sorted(frames)
    if len(frames) <= most:
        return frames
    return [frames[int(round(i))] for i in np.linspace(0, len(frames) - 1, most)]


def leash(mask, k2, scale=2.0):
    """Keep this frame's outline? mask: h x w at picture / scale. True only if it reaches one of the player's hands
    and is no bigger than a paddle could be."""
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return False
    P = np.stack([(xs + 0.5) * scale, (ys + 0.5) * scale], 1)
    for hand, fore in hand_boxes(k2):
        if float(np.linalg.norm(P - hand, axis=1).min()) < 0.45 * fore and len(xs) * scale * scale < (2.4 * fore) * (1.6 * fore):
            return True
    return False


def holding(mask, k2, scale=2.0):
    """(left, right): which of the player's hands this frame's paddle outline reaches. Both for a two-handed shot."""
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return (False, False)
    P = np.stack([(xs + 0.5) * scale, (ys + 0.5) * scale], 1); out = []
    for hand, fore in hand_boxes(k2):                       # right first, then left
        out.append(bool(float(np.linalg.norm(P - hand, axis=1).min()) < 0.3 * fore))
    return (out[1], out[0])


def holders(masks, K2, reach=12, scale=2.0):
    """For every frame, (left, right): which hands hold the paddle. Each frame's own answer is settled by a vote over
    the two frames either side; a frame with no outline takes the nearest settled frame's answer within `reach`
    frames (the paddle hidden behind the body is still in the hand), and beyond that no hand is said to hold it."""
    T = len(masks); raw = [holding(masks[i], K2[i], scale) for i in range(T)]; seen = [bool(masks[i].any()) for i in range(T)]; vote = [None] * T
    for i in range(T):
        if not seen[i] or not any(raw[i]):
            continue
        w = [raw[j] for j in range(max(0, i - 2), min(T, i + 3)) if seen[j] and any(raw[j])]
        vote[i] = (sum(a for a, _ in w) * 2 >= len(w), sum(b for _, b in w) * 2 >= len(w))
    known = [i for i in range(T) if vote[i] is not None]; out = []
    for i in range(T):
        if vote[i] is not None:
            out.append(vote[i]); continue
        k = min(known, key=lambda q: abs(q - i)) if known else None
        out.append(vote[k] if k is not None and abs(k - i) <= reach else (False, False))
    return out


def load(device="cuda"):
    import os
    os.environ.setdefault("HF_HOME", "/models/hf")
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    name = "google/owlv2-base-patch16-ensemble"
    return Owlv2Processor.from_pretrained(name), Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()


def seeds(model, frames, K2, step=2, least=SEED_MIN):
    """{frame: (score, [x0, y0, x1, y1])}: the best confident paddle box in the player's hand on every `step`-th frame.
    frames: BGR pictures; K2: T x 70 x 2 picture keypoints of one player."""
    import cv2, torch
    proc, mdl = model; out = {}; H, W = frames[0].shape[:2]
    for i in range(0, len(frames), step):
        crops, meta = [], []
        for hand, fore in hand_boxes(K2[i]):
            S = int(min(CROP * fore, W, H)); x0 = int(np.clip(hand[0] - S / 2, 0, W - S)); y0 = int(np.clip(hand[1] - S / 2, 0, H - S))
            crops.append(cv2.cvtColor(frames[i][y0:y0 + S, x0:x0 + S], cv2.COLOR_BGR2RGB)); meta.append((x0, y0, S, hand, fore))
        inp = proc(text=WORDS * len(crops), images=crops, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            o = mdl(**inp)
        res = proc.post_process_object_detection(o, threshold=least, target_sizes=torch.tensor([[m[2], m[2]] for m in meta]).to(mdl.device))
        for r, (x0, y0, S, hand, fore) in zip(res, meta):
            for b, s in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()):
                box = [float(b[0] + x0), float(b[1] + y0), float(b[2] + x0), float(b[3] + y0)]
                if box_ok(box, hand, fore) and (i not in out or s > out[i][0]):
                    out[i] = (float(s), box)
    return out
