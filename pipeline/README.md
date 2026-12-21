# Groundies GPU pipeline

**Version 0.1.0** · Last updated 2026-12-21 (set in `version.py`, shown on the breakdown video and in `shots.json`)

This folder is the rented-GPU route: it takes a short video of a pickleball point and produces 3D bodies,
3D paddles, the ball's path, each hit and bounce, and a shot table with ball speed. It is separate from the
phone-only page at the top of the repo and is not wired into that page yet.

No videos, tracking data or model weights are kept in this repo.

## What runs where

| Step | File | Runs on |
|---|---|---|
| Find players, fit a 3D body to each, outline each paddle | `modal_app.py` | Modal, one GPU (A10G, L4 or L40S) |
| Track the ball, find hits and bounces | `ball_track.py` | Any CPU |
| Fit a 3D paddle to each outline | `shotlib.py` | Any CPU |
| Court lines, camera, shot table, ball speed | `shots.py`, `speed.py`, `fitball.py` | Any CPU |
| Draw the breakdown video | `render.py` | Any CPU |

## Running it

1. Put the clip on the `groundies-data` Modal Volume as `<folder>/clip.mp4`.
2. `modal deploy pipeline/modal_app.py`, then call `run_shot("/data/<folder>", 4)`. It writes `<folder>/out/shot.npz`.
3. Download `shot.npz` next to the clip in a local folder `D`.
4. `python pipeline/shots.py D D/clip.mp4 <reference frame> [real frames per second]` writes `D/shots.json`
   and `D/court.jpg`. The reference frame is any frame with the court lines clearly visible.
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
