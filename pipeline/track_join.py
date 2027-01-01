"""Joining the parts of one person's track, and saying where a followed person was really in the picture.

A player who runs out of the picture and back comes out of the box-overlap linker as two or more short tracks.
When scouting a whole video for swings those parts are one player: they wear the same clothes and are never in view
at the same time. No GPU and no models here, so it can be tested on its own."""
import numpy as np

SCOUT_SHARE = 0.2     # share of a scouting piece a person must be in view for to be followed (0.8 s of a 4 s piece)
PART_MIN = 4          # frames: a part shorter than this says too little about what the person wears
SIZE_RATIO = 2.5      # two parts whose heights differ by more than this where they meet are not the same person
BRIDGE = 8            # frames: a break this short inside a track is bridged (the linker's own reach)


def look_of(tr, frames, look):
    """What the person in a track wears: the mean of look(frame, box) over three of its frames, or None."""
    ks = sorted(tr["boxes"]); pick = sorted({ks[0], ks[len(ks) // 2], ks[-1]})
    ls = [x for x in (look(frames[k], tr["boxes"][k]) for k in pick) if x is not None]
    return np.mean(ls, 0) if ls else None


def _height(tr, k):
    b = tr["boxes"][k]; return float(b[3] - b[1])


def join(tracks, look_of_track, same, same_min):
    """tracks: dicts with "boxes" {frame: box}. Returns the tracks with parts of one person joined: two parts are
    joined when their frames do not overlap, their clothes match (same(look, look) >= same_min, and better than any
    other pairing of either), and their sizes where they meet are within SIZE_RATIO. Short parts (< PART_MIN) and
    ones whose look cannot be read are left alone."""
    parts = [dict(tr) for tr in tracks]
    for tr in parts:
        tr["boxes"] = dict(tr["boxes"])
    looks = [look_of_track(tr) if len(tr["boxes"]) >= PART_MIN else None for tr in parts]
    while True:
        best = None
        for a in range(len(parts)):
            if looks[a] is None:
                continue
            for b in range(a + 1, len(parts)):
                if looks[b] is None:
                    continue
                ka, kb = sorted(parts[a]["boxes"]), sorted(parts[b]["boxes"])
                if not (ka[-1] < kb[0] or kb[-1] < ka[0]):
                    continue                                    # in view at the same time: two people
                first, second = (parts[a], parts[b]) if ka[-1] < kb[0] else (parts[b], parts[a])
                h0 = _height(first, max(first["boxes"])); h1 = _height(second, min(second["boxes"]))
                if max(h0, h1) > SIZE_RATIO * max(1.0, min(h0, h1)):
                    continue
                s = float(same(looks[a], looks[b]))
                if s >= same_min and (best is None or s > best[0]):
                    best = (s, a, b)
        if best is None:
            return parts
        _, a, b = best
        na, nb = len(parts[a]["boxes"]), len(parts[b]["boxes"])
        parts[a]["boxes"].update(parts[b]["boxes"]); ks = sorted(parts[a]["boxes"])
        parts[a]["last"] = ks[-1]; parts[a]["box"] = parts[a]["boxes"][ks[-1]]
        looks[a] = (looks[a] * na + looks[b] * nb) / (na + nb)
        del parts[b]; del looks[b]


def seen(boxes, T, bridge=BRIDGE):
    """For a track's {frame: box}: a T-long array, True where the person was in the picture (a detection at that
    frame, or a break of at most `bridge` frames between two detections). False before, after and in longer breaks,
    where the stored box is only a straight line between the sightings either side."""
    out = np.zeros(T, bool); ks = sorted(k for k in boxes if 0 <= k < T)
    for a, b in zip(ks, ks[1:] + ks[-1:]):
        out[a] = True
        if b - a <= bridge:
            out[a:b + 1] = True
    return out
