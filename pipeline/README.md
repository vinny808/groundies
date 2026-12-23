# Groundies GPU pipeline

**Version 0.3.0** · Last updated 2026-12-22 (set in `version.py`, shown on the breakdown video and in `shots.json`)

This folder is the rented-GPU route: it takes a short video of a pickleball point and produces 3D bodies,
3D paddles, the ball's path, each hit and bounce, and a shot table with ball speed. It is separate from the
phone-only page at the top of the repo and is not wired into that page yet.

No videos, tracking data or model weights are kept in this repo.

## What runs where

| Step | File | Runs on |
|---|---|---|
| Find players, fit a 3D body to each, outline each paddle | `gpu_core.py` (called by `modal_app.py` and `serve_app.py`) | Modal, one GPU (A10G, L4 or L40S) |
| Whole-video planning, speed and reel | `hits_first.py` | Any CPU |
| Web page, upload, job status and results | `serve_app.py`, `page.html` | Modal, CPU plus the GPU function |
| Track the ball, find hits and bounces | `ball_track.py` | Any CPU |
| Fit a 3D paddle to each outline | `shotlib.py` | Any CPU |
| Court lines, camera, shot table, ball speed | `shots.py`, `speed.py`, `fitball.py` | Any CPU |
| Draw the breakdown video | `render.py` | Any CPU |

## Hits first (whole videos, cheaply)

`hits_first.py` avoids running the expensive 3D on every frame.

1. `plan`: track the ball over the whole video on a CPU (about 90 seconds for a 33-second, 2346-pixel-wide clip on
   two cores), keep the sharp changes in its path that could be a paddle, and cut a short clip around each one
   (22 frames before, up to 60 after).
2. `modal_app.py: run_windows`: run the GPU step on those clips only, by default for the hitter alone
   (the player nearest the ball at the hit). Models stay loaded between clips.
3. `shots.py` on each clip, then `flights`: ball speed and landing from the whole-video ball path, since a
   hit's own clip is too short to see where its ball ends up. Fits that do not match the ball's path are left out.
4. `render.py` on each clip, then `merge`: one shot table for the whole video and one reel of the hits.

On the 33-second test recording: 6 candidate moments, 479 of 987 frames sent to the GPU, 595 GPU-seconds against
1,913 for every frame with all players. Four of the six were confirmed as hits; one was a false alarm (no player
within 1,388 pixels of the ball) and one is probably a real hit that the clip-level check did not confirm.
The self-serve page does not use this path yet.

## Self-serve web page

`serve_app.py` puts the whole thing behind a web page: enter an access code, pick a video, choose the start and a
length of up to 12 seconds, and wait. It shows progress, then the breakdown video and the shot table.

- **Two web functions.** `web` (CPU) serves `page.html`, stores the upload on the `groundies-data` Volume and reads
  status and results back. `analyze` (GPU) is called by the page with the job id and runs everything, writing
  progress to the Volume. Both use `restrict_modal_access=True`, which is why the page calls `analyze` itself
  instead of `web` spawning it.
- **Access code.** Every request needs the value of `ACCESS_CODE` in the Modal Secret `groundies-access`.
  Set it in the Modal dashboard, never in this repo. The page itself is public; nothing behind it is.
- **Code location.** The functions read the pipeline's Python files and `page.html` from `/data/code` on the
  Volume, so updating them is an upload to the Volume, not a redeploy.
- **Config.** `/data/serve_config.json` holds `{"analyze_url": "<the analyze function's URL>"}`.
- **Limits.** 12 seconds per job, 600 MB per upload, landscape video only, one analysis at a time.
  The original upload is deleted when the job finishes; the trimmed clip and results stay on the Volume.

Checked: every endpoint with and without the code; one full job through the deployed app (a 4-second, two-player
clip: 211 seconds, video and shot file returned); a job surviving the caller disconnecting; and the page's whole
flow in headless Chrome against a stand-in server. Not checked: the page against the live app in a real phone
browser, a large phone upload, or normal-speed footage.

## Running it by hand

1. Put the clip on the `groundies-data` Modal Volume as `<folder>/clip.mp4`.
2. `modal deploy pipeline/modal_app.py`, then call `run_shot("/data/<folder>", 4)`. It writes `<folder>/out/shot.npz`.
3. Download `shot.npz` next to the clip in a local folder `D`.
4. `python pipeline/shots.py D D/clip.mp4 auto [real frames per second]` writes `D/shots.json`
   and `D/court.jpg`. `auto` picks a frame where the court lines can be found; a frame number forces one.
   Leave the frame rate out for slow-motion footage of unknown speed and it is estimated from gravity.
5. `python pipeline/render.py D D/clip.mp4 D/breakdown.mp4` draws the video. It uses `shots.json` if it is there.

Needs: Python 3.10+, numpy, opencv-python, scipy, ffmpeg. The Modal step needs SAM 3D Body weights
(`facebook/sam-3d-body-dinov3`, gated on Hugging Face under its own licence) on the `groundies-models` Volume,
and an image with torch, detectron2, SAM 3D Body and SAM 2. `modal_app.py` points at an image id that only
exists in the original Modal workspace.

## How each part works

- **Players.** Mask R-CNN finds every person and racket. People are linked across frames by box overlap.
  A player is an upright person, in view for most of the clip, with a racket next to them.
- **Bodies.** SAM 3D Body gives a full mesh and 70 keypoints per player per frame.
- **Paddle outline.** Confident racket detections next to one player's wrist seed SAM 2, which follows each
  paddle through the clip.
- **3D paddle.** The grip is placed at the finger joints of the paddle hand. The tip comes from the outline's far
  end, and the face turn from how wide the outline looks compared with a real paddle (20 cm). That leaves an
  open-or-closed ambiguity, settled by smoothness over time and, near a hit, by the direction the ball was pushed.
- **Ball.** Small moving yellow blobs, after cancelling camera movement, linked into a path. Stretches that ride
  on a player's wrist are dropped (they are the hand, not the ball).
- **Hits and bounces.** Sharp changes in the ball's path. Next to a paddle it is a hit by that player; a
  downward-to-upward change away from any paddle is a bounce.
- **Court and camera.** Four painted lines of one service box give the ground plane. The camera's zoom comes from
  matching players' known body height. This line picking is tuned to a side-on view and needs generalising.
- **Ball speed.** Each flight is fitted in 3D with gravity and air drag. Speed off the paddle, peak height and
  landing spot come from that fit, and shot type (overhead, lob, drive, drop) comes from the 3D flight.

## What has been checked, and what has not

Checked on a handful of short clips of professional doubles (slow-motion broadcast footage):

- Player picking: the right players out of 110+ detected people on a wide shot; 4 of 4 on one clip, 3 of 4 on
  two others where the fourth drifts out of frame.
- Ball: found in 358 of 360 frames on a 12-second wide rally and 81 of 81 visible frames on a close-up. On one
  clip, tennis-trained WASB and TrackNetV2 models agreed with it on every frame they fired (107 and 96 of 135).
- Hits and bounces: 3 hits and 1 bounce across the clips, each confirmed by eye in close-up frames.
- Ball speed: one smash at 42 mph (39 to 49 depending on assumptions). No radar to compare against.

Not yet reliable:

- **Paddle face angle on wide shots.** Paddles are about 40 pixels long there and the reading jumps by 20 degrees
  or more around contact. It was believable on a close-up (9 degrees open on a low flat return).
- **Forehand or backhand on two-handed shots.** Reported as "side unclear".
- **Court detection for other camera angles**, and the half of the court that is projected rather than fitted.
- **Real-speed footage, other ball colours, dim gyms.** Untested.
- **Cost.** About 0.3 to 0.6 GPU-seconds per player per frame for bodies; a 12-second, three-player clip took
  about 10 minutes of A10G time. Running bodies only around each hit would cut this several-fold.
