# Groundies GPU pipeline

**Version 0.6.1** · Last updated 2026-12-24 (set in `version.py`, shown on the breakdown video and in `shots.json`)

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
| Per-hit stability, moving into the ball, contact zone | `mechanics.py` | Any CPU |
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
The self-serve page's default mode uses this path.

## Self-serve web page

`serve_app.py` puts the whole thing behind a web page: enter an access code, pick a video, and choose one of two modes.

- **Every hit** (default): up to 180 seconds of video. Uses the hits-first path above and returns a reel of the
  hits, zoomed in on each hitter, plus one shot table for the whole video.
- **One short stretch**: up to 12 seconds, every player in 3D on every frame.

How it is built:

- **Two web functions**, both with `restrict_modal_access=True`, so neither can use Modal's API to call the other. `web` (CPU) serves
  `page.html`, stores the upload, and does the CPU stages (`/api/plan`, `/api/finish`). `analyze` (GPU) does
  `/run/{job}`. Each stage starts the next one over HTTP when it finishes, so a job completes with the page closed. The page
  watches the job's status file and asks for the next stage too; whichever request comes first gets it.
- **Stages can be restarted.** Each one skips what is already done, and a stage that has stopped reporting for three
  minutes can be claimed again. Stages run in a background thread. Modal shuts a container down a few minutes after its
  last request, so a working container calls its own address every 25 seconds, up to a time limit set per stage.
  If a container is lost, the page's **Resume** button carries on from the last finished clip. Deleting a job stops it.
- **A container never reloads the Volume under its own running job** (`_ACTIVE` in `serve_app.py`). Doing so pulled
  the job folder out from under the work in testing.
- **Access code.** Every request needs the value of `ACCESS_CODE` in the Modal Secret `groundies-access`.
  Set it in the Modal dashboard, never in this repo. The page itself is public; nothing behind it is.
- **Errors.** The page gets a plain message. Tracebacks and tool output go to `error.txt` in the job folder on the Volume.
- **Code location.** The functions read the pipeline's Python files and `page.html` from `/data/code` on the
  Volume, so updating them is an upload to the Volume. A freshly uploaded file can read back stale for a few
  seconds, so check it before deploying, and restart the app so containers pick it up. GitHub Actions can do
  that upload and refresh; see **Deploying from GitHub** below.
- **Staging.** `GROUNDIES_STAGE=test modal deploy pipeline/serve_app.py` deploys a second copy with its own app
  name, secret (`groundies-access-test`), code folder (`/data/code-test`), jobs folder and config file. Try changes
  there first; the live app is untouched.
- **Config.** `/data/serve_config.json` (or `-test`) holds `{"analyze_url": "<the analyze function's URL>"}`.
- **Library.** `/api/jobs` lists every analysis kept on the Volume and `/api/delete/{job}` removes one. The page shows them
  under "Your videos", saves a result through the phone's share sheet, shows upload progress, and asks the browser to
  keep the screen awake while a job runs.
- **Limits.** 600 MB per upload, landscape video only, one job at a time; a whole-video job spreads its hits over up to six GPUs (`EXTRA_GPUS` in `serve_app.py`). The original upload is deleted
  once it has been trimmed; the trimmed clip and results stay on the Volume.

Checked on the staging copy, by a script that plays the page's part:

- Every endpoint refuses a missing code.
- Whole-video mode on the 33-second test recording: all four labelled hits found, three false alarms dropped
  before the costly GPU steps, 617 GPU-seconds, 21 minutes end to end (5 planning, 10 GPU, 2.5 finishing).
  Speeds of 43 and 41 mph on the two flights that end in a tracked bounce.
- A job whose GPU container was shut down mid-run, and one whose finishing stage crashed, both resumed and completed.
- Clip mode on a 4-second, two-player clip: 216 seconds.
- The page's whole flow, both modes, in headless Chrome against a stand-in server.

Not checked: the page against the live app in a real phone browser, a large phone upload, normal-speed footage,
or any video longer than 33 seconds. The last change (one hit per swing) was checked on saved clips, not by a full run.

## Deploying from GitHub

The live app does not read this repo. It reads `/data/code` on the `groundies-data` Volume. Merging a pull
request does nothing until those files are copied over. The workflow
`.github/workflows/deploy-modal-pipeline.yml` does that copy with Modal's CLI, then deploys and rolls over
the app so containers pick up the new files.

It replaces only the code folder (`/code` for production, `/code-test` for staging). Job folders, config
files, and everything else on the Volume are left alone. After the upload it checks that
`version.py` on the Volume matches the repo, then checks that the live page footer shows the same
`VERSION` and `UPDATED`.

**One-time setup (owner)**

1. Create a Modal token. In a terminal: `pip install modal` and `modal token new`, then copy the token id
   and secret. A service user is better for CI: Modal dashboard → Settings → Service users → Create,
   copy `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (the secret is shown once), and give that user the
   Contributor role on the environment that holds `groundies-serve`.
2. In GitHub: repo **Settings → Secrets and variables → Actions → New repository secret**. Add
   `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Never commit those values.

**When it runs**

- A push to `main` that changes `pipeline/**` deploys **production**.
- **Actions → Deploy GPU pipeline to Modal → Run workflow** lets you pick **staging** or **production**.
  Manual runs default to staging. Staging writes `/data/code-test` and refreshes `groundies-serve-test`.
  Production writes `/data/code` and refreshes `groundies-serve`.

The workflow is not on `main` until this change is merged, so the first manual run is after merge.
Until the two secrets exist, a run fails and does not touch Modal. After adding the secrets, re-run
the failed workflow from the Actions tab, or start a manual staging run.

## Scoring hit detection

`labels/` holds by-eye labels of real hits for test clips (the clips themselves are not in the repo), and
`eval_hits.py labels/<name>.json <job>/ball.npz` scores hit candidates against them. On the one labelled clip the
candidates cover 4 of 4 hits on three different ball tracks of it (two encodings locally, one from the server), with
3 to 9 false alarms. The candidate rules were tuned on this same clip, so that is not yet evidence they generalise.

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
- **Face angle at a hit** (`shotlib.face_reading`, checks in `test_face.py`). Neutral is the face standing straight up and
  down; open means the face that struck the ball tilts up to the sky, closed means down to the ground. Two things the
  picture leaves open are each settled or the reading is withheld. *Which face struck the ball*: the one leading the
  swing (paddle hand's motion, ignored below 1.5 m/s) and the one the ball left from; not always the one towards the
  camera, which is what versions before 0.7.0 assumed. If hand and ball disagree, no reading. *Which way the face is
  turned*: the outline fits two turns equally, so both are worked out. If they are within 20 degrees the reading is
  `good`; if the hand's pose or the ball settles it, `good` (both) or `likely` (one, shown as "about"); if both say the
  same word but differ, `range`; otherwise `unsure` and no number is shown. Not yet checked against a paddle held at a
  known angle.
- **Paddle-hand path.** The centre of the paddle hand from the body model, lightly smoothed, in floor coordinates.
  Its speed is split into forward (the way the chest faces, averaged over the clip), right and up. Per hit: hand speed at
  contact, peak speed, and the swing's length and travel in each direction, measured back to where the hand was nearly still.
  Speeds are real only when the true frame rate is known (`render.py ... <fps>`); for slow motion they are as played.
- **Per-hit mechanics.** Around each contact, `mechanics.py` reads stability (feet, head, knees, COM inside the feet),
  moving into the ball (COM speed toward the target, weight between the feet), and contact zone (in front of the front hip,
  height, lateral offset). Each value has a plain label. Metrics that depend mainly on depth toward the camera are marked
  low confidence. See `MECHANICS.md`.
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
