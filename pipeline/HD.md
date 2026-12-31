# HD content reel

`hd_render.py` draws one Modal hit as a 1080×1920, 60 fps studio reel: a matte white mannequin from the SAM 3D Body mesh already in `shot.npz`, a dark paddle, a yellow-green ball, a blue court, and the callout style of a teaching reel (kicker, title, joint ring, leader, pill).

It does not find hits and it does not refit the body. The clothing is a shader and a small inflate on the measured mesh; the pose is the measured pose. Motion blur is off.

```
python pipeline/hd_render.py <clip folder> [clip.mp4] [hd.mp4]
python pipeline/hd_render.py --compare <folder A> <folder B> [hd_compare.mp4]
python pipeline/hd_render.py --stills <clip folder> <out dir>
```

Needs headless Blender (`blender` on PATH, or `GROUNDIES_BLENDER`). Eevee is used when a GPU is present; otherwise Cycles.

This is extra GPU time. The upload page leaves it off unless **HD content reel** is ticked, or the owner taps **Make HD content reel** after a job finishes. At most four hits of one job are drawn. The Modal function asks for an L4, with a T4 fallback. Render seconds per hit are written to `hd_timing.json`. Those seconds have not yet been measured on Modal.

Smoothing uses a short median and pins the contact frame, so a one-frame spike is not pulled down the way a mean filter would. The reel plays at half speed, 60 fps, interpolated from the source frames.

Callouts quote only measurements already on the hit. A shoulder-turn card is shown only when that reading is at least 25 degrees.
