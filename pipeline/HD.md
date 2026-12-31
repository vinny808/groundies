# HD content reel

`hd_render.py` draws one Modal hit as a 1080×1920, 60 fps studio reel. The body, colours, paddle, ball and camera side come from the same scene the 3D study and the own-angle viewer use (`game_scene.npz` from `render.py`). The HD path only changes the look: dark studio, blue court, studio lights, Cycles on the GPU, no motion blur, and the callout style. The picture ball is placed with that scene's camera. If the scene mesh sits through its own floor, each frame is shifted so the lower shoe rests on the floor; the pose, paddle and ball move together.

It does not find hits and it does not refit the body. Motion blur is off.

```
python pipeline/hd_render.py <clip folder> [clip.mp4] [hd.mp4]
python pipeline/hd_render.py --compare <folder A> <folder B> [hd_compare.mp4]
python pipeline/hd_render.py --stills <clip folder> <out dir>
```

Needs headless Blender (`blender` on PATH, or `GROUNDIES_BLENDER`). On Modal the HD function sets `GROUNDIES_HD_GPU=1` and uses Cycles with OptiX, then CUDA. Eevee needs an EGL/OpenGL context; Modal GPU containers often expose compute without graphics, so Eevee is not the default there. T4 can run Cycles CUDA. T4 Eevee is not relied on.

This is extra GPU time. The upload page leaves it off unless **HD content reel** is ticked, or the owner taps **Make HD content reel** after a job finishes. At most four hits of one job are drawn. Failures stay in `hd_error.txt` and never change the breakdown. Render seconds, engine, device and GPU name are written to `hd_timing.json`. Those seconds have not yet been measured on Modal.

Smoothing uses a short median and pins the contact frame and the frames either side, so a one-frame spike is not pulled down the way a mean filter would. The reel plays at half speed, 60 fps, interpolated from the source frames, and the picture says **HALF SPEED**. Source frame rate is read from the clip. A clip already marked slow motion is not slowed again.

Callouts quote only measurements already on the hit. A shoulder-turn card is shown only when that reading is at least 25 degrees. Coaching slogans that are not measurements are not drawn.

## Make an HD reel for a finished job

Every request needs the access code in the `X-Access-Code` header. Use the staging or live **web** URL, not the HD function URL.

```
# 1. Start the reel. Returns at once. Does nothing to the breakdown.
curl -X POST "$WEB/api/hd/$JOB" -H "X-Access-Code: $CODE"

# 2. Poll until state is ok (or error).
curl "$WEB/api/hd/$JOB/status" -H "X-Access-Code: $CODE"

# 3. Download the 1080x1920 60 fps reel.
curl "$WEB/api/hd/$JOB" -H "X-Access-Code: $CODE" -o hd.mp4

# 4. Read the timing written by the GPU function.
curl "$WEB/api/hd/$JOB/timing" -H "X-Access-Code: $CODE"
```

`$WEB` is the `web` function URL of `groundies-serve-test` on staging, or `groundies-serve` on production. `$JOB` is the 16-character job id. The job must already be `done` and have `shot.npz`. The HD function is a separate L4 (T4 fallback) container; the first call after a deploy also builds nothing at request time, but a cold start still loads Blender.
