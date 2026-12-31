"""Trail callouts read from the paddle path: low-to-high, and how long the backswing is.

Nothing here is hard-coded to a shot name. The path is the same tip (or hand) path the 3D study draws.
"""
from __future__ import annotations

import numpy as np


def _up_of(path):
    """World y is up in the study scene. Callers pass world points."""
    return np.asarray(path, float)[:, 1]


def low_to_high(path, contact, a0=None):
    """'Low to high', 'High to low', or 'Level', from tip height into contact."""
    path = np.asarray(path, float)
    contact = int(np.clip(contact, 0, len(path) - 1))
    a0 = max(0, contact - 12) if a0 is None else int(a0)
    if contact <= a0:
        return None
    y0 = float(np.min(_up_of(path[a0:contact + 1])))
    yc = float(path[contact, 1])
    rise = yc - y0
    if rise >= 0.08:
        return "Low to high"
    if rise <= -0.08:
        return "High to low"
    return "Level"


def backswing_length(path, contact, top=None, a0=None):
    """Path length from the backswing top to contact, and a plain word."""
    path = np.asarray(path, float)
    contact = int(np.clip(contact, 0, len(path) - 1))
    a0 = max(0, contact - 20) if a0 is None else int(a0)
    if top is None:
        sl = path[a0:contact + 1]
        top = a0 + int(np.argmax(np.linalg.norm(sl - path[contact], axis=1))) if len(sl) else contact
    top = int(np.clip(top, a0, contact))
    seg = path[top:contact + 1]
    length = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
    if length >= 1.15:
        word = "Long backswing"
    elif length <= 0.45:
        word = "Short backswing"
    else:
        word = "Medium backswing"
    return dict(top=top, length_m=round(length, 3), label=word)


def from_trail(path, contact, a0=None, top=None):
    """Both callouts for one swing."""
    rise = low_to_high(path, contact, a0)
    back = backswing_length(path, contact, top, a0)
    labels = [x for x in (rise, back["label"]) if x]
    return dict(path_shape=rise, backswing=back, labels=labels)
