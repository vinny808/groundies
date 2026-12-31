# Groundies GPU pipeline

**Version 0.16.1** · Last updated 2026-12-31 (set in `version.py`, shown on the breakdown video and in `shots.json`)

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
| HD content reel (optional) | `hd_render.py`, `hd_blender.py` | Modal, one GPU (L4, else T4), headless Blender |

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
- **Limits.** 600 MB per upload, landscape video only. The original upload is deleted
  once it has been trimmed; the trimmed clip and results stay on the Volume. Nothing on the server stops two jobs
  running at once; they would share the same GPUs.
- **Several GPUs for a whole video** (`_share_out` in `serve_app.py`, checks in `test_fanout.py`). The `analyze` container
  hands hits one at a time to up to five `worker` containers (`EXTRA_GPUS`) over HTTP and works through hits itself.
  A worker that fails or does not answer is dropped and its hit goes back in the queue; a hit that has been out for four
  minutes is also done on the first GPU once nothing else is left, so a GPU that never starts cannot stall the job (its
  request can otherwise stay open for about 750 seconds: Modal redirects every 150 seconds and urllib follows four).
  Only "no player near the ball" marks a clip as not a hit; any other fault on a worker sends the hit back to the first
  GPU, and a fault there is skipped and logged in `error.txt`. A worker does nothing for a job that is no longer in the GPU
  stage, and one that finds the job deleted says so, which stops the rest. **None of this has been run on Modal**: the
  checks use stand-in workers. Not covered by them: Volume commits from several containers at once, the redirect itself,
  and cost (each worker loads the models before its first hit and stays up 60 seconds after its last; `gpu_seconds` in the
  summary counts analysis time only, not that).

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
  down; open means the face that struck the ball tilts up to the sky, closed means down to the ground. A number is shown
  only when all of the following hold; otherwise the shot says "face angle not clear" and `face_why` in `shots.json`
  (and the table cell's tooltip) says which one failed.
  - *The frame is the touch.* The reading is taken where the ball's path bends most from one frame to the next
    (`contact_frame`), up to five frames before or three after the detected hit.
  - *The outline is the paddle.* On that frame and one next to it, the fitted paddle drawn back into the picture must
    cover the outline (overlap over union at least 0.5), the outline must start at the paddle hand, and its tip must be
    within a paddle's length of the hand (`ok` from `fit_paddle`).
  - *Which face struck the ball is known.* The one leading the swing (paddle hand's motion, ignored below 1.5 m/s) and
    the one the ball left from; not always the one towards the camera. The hand's speed towards or away from the camera is
    the body model's weakest part, so the answer must be the same with it halved or doubled. Hand and ball disagreeing
    means no reading.
  - *Which way the face is turned is known.* The outline fits two turns equally, so both are worked out. They must be within
    20 degrees of each other, or the ball must pick one. The hand's pose does not count: it was already used to choose
    the fitted turn.
  - *Up is known.* Up from the floor fit and up from the players' own posture (head over ankles) must give readings within
    10 degrees of each other; the reading uses the middle of the two.

  `good` (a plain number) needs hand and ball both, the two turns within 20 degrees, and an outline at least 80 pixels long.
  `likely` is shown as "about"; `range` as "between". Checked on drawn paddles of known angle, fitted and read end to end:
  within 8 degrees close up, within 15 at the 40-pixel size of the broadcast clips. **Not checked against a real paddle held
  at a known angle.** On the five saved real clips the reading is withheld on every hit, in each case because the outline at
  contact is not the paddle (see "What has been checked").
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

- **Paddle face angle.** Looked at frame by frame on the saved clips (0.7.1 review), the first 0.7.0 gave a number on
  fits that did not match the picture: an overhead where the outline at contact was the hand, not the paddle ("about 9 open";
  by eye upright to slightly closed); a backhand read four frames after the touch, with the outline at the touch on the
  player's shorts ("about 31 open"); a forehand whose outline at contact had merged with the ball ("about 6 open"; by eye
  near upright, so plausible); and a paddle hidden behind the body ("about 54 open", with the floor fit 44 degrees out).
  All four are now withheld. Paddles there are 35 to 45 pixels long. No real clip has yet produced a reading that was
  confirmed by eye, and none has been compared with a paddle held at a known angle.
- **The floor fit, and so "up", from one player in a short clip.** It came out between 5 and -44 degrees for the same
  broadcast camera. The face reading now cross-checks it; hand path directions and the 3D views still use it as is.
- **Forehand or backhand on two-handed shots.** Reported as "side unclear".
- **Court detection for other camera angles**, and the half of the court that is projected rather than fitted.
- **Real-speed footage, other ball colours, dim gyms.** Untested.
- **Cost.** About 0.3 to 0.6 GPU-seconds per player per frame for bodies; a 12-second, three-player clip took
  about 10 minutes of A10G time. Running bodies only around each hit would cut this several-fold.


## 3D study (`study.py`, from 0.8.0; reviewed and tightened in 0.8.1)

A second video of each hit, modelled on the look the owner is aiming for: the hit replayed in 3D from named camera
views (orbit, front, front right, close-up, over the right shoulder, right side, ground level, rear right, rear,
rear left, left side, overhead, ball flight, grip close-up), at half speed with a hold on contact. About 25 seconds
of computing per hit on two CPUs before 0.15.0; the extra views and overlays add CPU time only, not GPU.

    GROUNDIES_TMP=/tmp/scene python3 render.py D D/clip.mp4 D/breakdown.mp4      # leaves the 3D scene in /tmp/scene
    python3 study.py out.mp4 /tmp/scene ["Name"] [/tmp/scene2 ["Name 2"]]        # two scenes: side by side, lined up at contact, same scale
    STUDY_VIEWS=check python3 study.py out.mp4 /tmp/scene                        # one view from where the real camera stood: must match the video
    python3 -m unittest test_study                                               # made-up scenes; no footage needed

What is on screen, and what each thing is allowed to claim:

- **View names** are the player's own sides. Forward is the way the hips face during this swing (head and hips from
  `render.py`'s `kp`, worked out in `study.facing`), not the way the hand travels and not the whole clip's average.
  Nothing is mirrored: the scene refuses to load if the 3D and the video disagree in handedness.
- **Body colours come from the video** (`skin`): each point of the body takes the pixels it lands on while it faces the
  camera, with no nearer part of itself, no other reconstructed player and no paddle outline over it. Frames from the
  whole clip are used and a point keeps only the colours that agree with its middle value, so a ball or a passer-by
  in front for a minority of frames is thrown out. About half the body is ever seen; the far side takes the colour of
  the seen surface straight in front of it (within a limb's thickness), and what is left is spread along the surface.
  **Known wrong:** a person the 3D knows nothing about who stands in front for most of the frames a patch is visible
  still gets painted on (there is no outline of the player to test against), and faces are a blur at this size.
- **Ribbon**: the path of the paddle tip, coloured from this swing's slowest to its fastest (the colours are not a
  speed scale shared between players). The tip is taken from the fitted paddle only in frames where it fitted its
  outline (`fits`); between those the tip's place relative to the hand is carried across and that stretch is drawn
  thin and grey. If fewer than 60% of the swing's frames fitted, or any gap is longer than 6 frames, the ribbon
  follows the paddle hand instead and the words on screen say "hand path", captions included. The ribbon goes
  behind the body where it is behind it. The paddle itself is drawn only in frames where it fitted.
- **Tip speed at contact** needs a real frame rate, a tip path, and a fitted paddle in the frame before, at and after
  contact. It is half the distance between the frame before and the frame after, from positions as measured, not from
  the smoothed line (that read 26% low on a made-up 31 mph arc). It has not been checked against a radar or any
  real-speed footage with a clean paddle fit.
- **The ground**: `render.py` fits the floor to the lowest points of the bodies; with one player in a short clip that
  can be 40 degrees out, which made the player lean in every view. `render.py` now also saves the players' own up
  (`upb`); when the two differ by more than 25 degrees the world is stood upright on the player's own up and the video
  says "ground not found: stood upright". The floor's colour is the video's own near the feet; the faint lines are
  one metre apart and are not court lines. No ball, net or court in the 3D scene.
- **Inset**: the real player cut out of the video with the 3D body's own outline (plus the paddle outline), following
  the player. Where another person overlaps the player, that person shows inside the cut-out.
- In the app each hit's study is made in the finishing stage after its breakdown and joined into `study.mp4`
  (`/api/study/{job}`; a switch above the video on the page; Save uses the name of whichever video is showing). A
  study that fails or runs over 300 seconds is left out and never costs the breakdown; parts that do not play are
  dropped before joining. This path has been exercised with tests and a stand-in server, not yet on Modal.

## Choosing which player to follow (from 0.9.0)

In whole-video mode the page lets the user freeze a frame and tap one player. The tap travels with the upload
(`who_x`, `who_y` as shares of the picture, `who_t` seconds into the chosen stretch); the still is saved as `who.png`,
read with OpenCV like every frame it is later compared with. On the GPU the person under the tap is found
(`who.tapped`) and described by the colours of their shirt and shorts (`who.look`).

- **Which person the tap is on**: the box whose middle the tap is nearest to, in that box's own half widths and
  heights. Until 0.10.1 it was the smallest box holding the tap, and on the owner's drill clip (near player with the
  far player behind his shoulders) 9% of taps on the near player's body picked the far player; now 2%, all of them
  taps at shoulder height where the far player really is as near. Tap the middle of the body.
- **A tap from outside the stretch** (the stretch was moved after the tap) is refused by the page at Analyze, and by
  the server (`_who_frame`) with a plain error, rather than quietly using another frame.
- **A tap on nobody**: every scouting piece is turned away before the costly work, nothing is analysed, and the
  page says that no person was found under the tap. (Up to 0.10.0 this README
  said it fell back to "whoever is at the ball"; with swing-finding it did not, it reported no hits without a reason.)
- Limits: players dressed alike cannot be told apart, so no one is chosen. A small far player is recognised less
  often: on the one clip, the near player (as the tapped one) was picked out in 407 of 436 frames looked at and
  nobody in most of the rest; the far player, as the tapped one, in only 198 to 279 of 436, never the wrong person.
  `SAME_MIN` and `MARGIN` come from that one clip.

## Hits from the tapped player's swing (from 0.10.0)

When a player is tapped, hits are no longer looked for in the ball's path (loose balls on a court fool the ball
tracker). Instead (`hits_first.plan(scout=True)`, `wrist_speeds`, `find_swings`, `swing_clips`, `swing_plan`; checks
in `test_swings.py`):

1. **Scout.** The stretch is cut into 4-second pieces at every other frame, and the GPUs follow the tapped player
   through each (`gpu_core` with `pick` and no ball point). A piece where the player is not recognised is lost, with
   any swing in it; the result says in how many pieces the player was followed.
2. **Swings.** Both wrists' speed relative to the hips is read from the body model, over the pieces joined together
   (from 0.10.1; before, each piece was read on its own and a soft swing at the join of two pieces was lost). At each
   moment the faster wrist counts. A swing is a peak at least 0.4 of the clip's own fast swings (the middle one of
   its three fastest peaks) and, on real-speed video, at least `SWING_MIN` = 1.5 m/s. Slow motion has no known
   speeds, so only the first rule applies there. Both numbers are guesses from one clip.
3. **Clips.** A clip is cut round each swing (neighbours share one up to 200 frames; no two clips share a frame, so
   a hit cannot be found twice) and analysed as before, with the swing frames passed on as hints. `shots.py` still
   decides whether each is a hit, from the ball at the paddle.
4. **Every swing is reported** (from 0.10.1; `swing_report`, the `swings` list in the job's `shots.json`). A swing
   with the ball seen at the paddle is a hit, in the table and the video. Any other is listed on the page as "Swing,
   no hit confirmed" with the reason (ball not seen at the paddle, or the clip was set aside and why). They get no
   video yet: the breakdown is drawn from hits only.

Between the two rounds the first GPU saves its files and reloads the Volume to see the other GPUs' scouting
(`_take_in_others`): tried up to four times, and any piece still without a result is done on the first GPU rather
than planned around. This path has unit tests with a stand-in Volume; it has not been confirmed on Modal.

**How good it is, on the one clip checked** (43 s drill, counted by eye by a reviewer from contact sheets): 12 real
hits by the near player (11 fed-ball strokes and one backhand flick of a loose ball). The 16 swing frames found
before 0.10.1 hold 10 of the 12; a dink at about 19.1 s and the backhand at about 35.4 s were missed. Three more
are him handling a loose ball with the paddle, which is contact but not a stroke (flicking a scooped ball up at
33.0 s, catching it at 36.8 s, bumping it at 37.5 s). Three are no contact at all (standing at 5.0 s and 5.9 s,
reaching down for a ball at 31.9 s). So expect soft shots to be missed now and then and some non-hits to be
listed as swings. The swing rule itself was not changed in 0.10.1: there is no saved body data for this clip to
tune it on, and changing it blind would be another guess.

**Cost.** Scouting is half the video's frames on the GPU whatever happens; the swings' clips then add at most the
whole video again, so GPU frames are bounded at about 1.5 times the video's (about 8,100 for the 180 s limit).
The page's cost note for a followed player is an estimate from "about one GPU-second a frame", not a measurement.
The only measured run (before swing-finding) took 22.7 minutes for 43 s.

Known gaps, not fixed: no video for a swing without a confirmed hit; the breakdown video takes its hits from the
ball's change of path only (`render.py`), so a hit that `shots.py` confirmed by "ball at paddle" is in the table but
may not be marked in the video; a late scouting request to an extra GPU is refused once the plan has changed, but
only if it starts after the change.

## Everyone by default, and every swing shown (from 0.11.0)

- **Everyone (opt-in: a tick box on the page, `everyone=1` on upload).** Whole-video mode scouts up to four people in each piece. The same player
  in different pieces is recognised by their clothes (`group_players`, `scout_tracks`); anyone seen in under 30% of
  the pieces is treated as a passer-by. Each player's swings are found and cut into clips as before, and the table
  names them "Player 1" (biggest in the picture) and so on. Tapping a player still limits the run to that player.
  With neither a tap nor the tick box, hits are found from the ball's path as before (`likely_hits`).
  Staging, one 43 s drill clip: 27.9 min and 2,748 GPU-seconds; three "players" were followed where two were on the
  court (people smaller than 0.35 of the biggest player are left out, which was not enough here).
- **Every swing shown.** A swing with no hit beside it used to be listed without video. Now `add_swing_events` adds it
  to the clip's `shots.json` with `ball_seen: false`, `render.py` treats the swing frames in `hints.json` as moments
  to show, and the video and table call it a swing, not a hit, with no ball speed or shot type.
- Not known: how well the clothes grouping holds with four players, or with two dressed alike (they would merge
  into one player or split by piece).

## Your own angle: the 3D viewer on the page (from 0.12.0)

Next to Breakdown and 3D study the page has "3D: your own angle": one swing at a time, drawn in the browser so the
user turns it themselves (drag to turn, pinch or wheel to zoom, two fingers to slide; Front / Side / Back / Top /
Hand buttons; play, pause and a slider through the swing; previous and next swing).

- `study.export` writes each swing's scene as `wNN/scene_K.bin` (about 4 MB: the body in every frame as 16-bit
  points, colours, triangles, the paddle where it was fitted, the path ribbon). The finishing stage lists them in
  `scenes.json`; `/api/scene/{job}/{n}` serves one. The page loads one swing at a time and keeps at most three.
- Drawn with three.js (loaded from cdnjs). The server's z runs away from the camera and three.js's towards the
  viewer, so z is negated on loading; left and right stay as in the video.
- Same honesty rules as the study video: the ribbon says whether it is the paddle tip or the hand, and the paddle
  is not drawn in frames where the fit failed.

## Swing-long angles, teaching steps, and the kinetic chain (from 0.15.0)

Each hit now stores `angles` in `shots.json`: per-frame curves from setup through finish for both knees, both hips,
side bend, elbow, wrist extension and deviation, forearm rotation, shoulder turn, hip turn, and chest-hip separation.
Setup, backswing top, contact and finish are marked. A reading that cannot be trusted is left blank, with a
confidence of `ok`, `low`, `rough` or `withheld`. The page draws the curves and a readout that follows the frame wheel.
None of these has been checked against a measured angle. Depth toward the camera stays the weak axis.

The 3D study draws an arc and a degree number at the joint when the reading is kept, a teaching skeleton on the
body part the view is about, tip and peak speed as `35.6 mph - 15.9 m/s`, contact height, trail callouts read from
the path (low to high, backswing length), and a picture-in-picture of the real clip. Face tilt is drawn only when
the existing face reading is trusted.

`breakdown.py` writes numbered teaching steps (real video left, 3D right): paddle back before the bounce, unit turn,
two-handed grip when both hands are on the paddle, footwork tags, kinetic chain, contact. `chain.py` measures the
order and timing of peak turn of feet, legs, hips, trunk, shoulder, elbow, wrist and hand, and flags an order that
is out of sequence. `footwork.py` finds READY, BOUNCE, paddle-back time against the bounce, and BIG / SMALL steps.

The page can compare two hits, lined up at contact, with the angle differences listed. Compare uses the saved
scenes, so it costs no extra GPU.

## HD content reel (0.16.0; look, GPU path and trigger reviewed in 0.16.1)

An optional studio reel for hits the owner wants to post. See `HD.md`. It reads the SAM 3D Body mesh already saved for the hit, smooths jitter without moving the contact frame, interpolates to 60 fps at half speed (labelled on the picture), and draws a matte white mannequin, a 16 × 7.5 in paddle and a perforated ball in Blender. It is off by default. The page checkbox, or **Make HD content reel** after a job, starts a separate L4 function. On Modal the default engine is Cycles with OptiX or CUDA, because Eevee needs an EGL context that Modal GPU containers often do not expose. T4 can run Cycles CUDA; T4 Eevee is not relied on. Failures stay in `hd_error.txt` and do not change the breakdown. Not yet run on Modal: render seconds per hit still need a staging job.

Trigger a finished job (web URL, access code in `X-Access-Code`):

```
curl -X POST "$WEB/api/hd/$JOB" -H "X-Access-Code: $CODE"
curl "$WEB/api/hd/$JOB/status" -H "X-Access-Code: $CODE"
curl "$WEB/api/hd/$JOB" -H "X-Access-Code: $CODE" -o hd.mp4
curl "$WEB/api/hd/$JOB/timing" -H "X-Access-Code: $CODE"
```

## Short clips, missed hits, and a blank page (0.15.1)

A 1.41 s clip of a real hit came back from the live app with no hits and a blank page. Three things stacked:
the page floored the length to 1 s; on that trim the ball chooser kept a slow yellow blob that lasted more
frames than the real ball; and even on the full clip the contact looked like a bounce that kept going the
same way sideways, so it was dropped. The page now keeps the clip's real length, a track must actually move
to count as the ball, and an upward strike well above the floor is kept. If no hit is confirmed, the clip
is still analysed and the swing is shown as an unconfirmed hit rather than a blank page.

## Joint angles at contact (from 0.13.0; reviewed and cut back in 0.14.1)

`joints.py` (checks in `test_joints.py`), added to every hit by `mechanics.measure_hit`: each knee's bend, the deepest
knee bend in the 15 frames before contact, side bend, elbow bend, wrist extension or flexion, wrist deviation, and
forearm pronation or supination. The table shows knees, side bend, wrist and forearm; every figure in degrees is shown
as "about". None of these has been checked against a measured angle.

A second reviewer recomputed four real hits (pro doubles, hands 29 to 35 pixels long) and looked at the frames. What
that found, and what the app now does about it:

- **Knees.** Left and right are the player's own on all four (checked against the picture, in one case by a sleeve worn
  on one arm). The sizes agree with the picture as far as the eye can tell: a clearly bent leg reads 65 to 70, a nearly
  straight one 15 to 30. Not checked to better than that.
- **Side bend was wrong where it said anything.** It is a lean from the vertical, and "up" is a floor fitted to one
  player's feet (the floor fit already listed under known weak points). On the four hits that "up" was tilted sideways
  in the picture by 9, 13, 31 and 50 degrees; the one side bend that was not "upright" ("12 deg to the right") came
  from the 50. Now the sideways tilt is taken out (the camera is assumed level, so a tilted phone gives side bend an
  error of its own tilt) and side bend is withheld ("floor too unclear to tell") when the tilt was over 10 degrees:
  three of the four. `up_sideways_tilt_deg` is in the hit's row. The lasting fix is to take "up" from the court lines.
- **Forearm rotation carried no information at this size.** Over all 706 frames of the four clips, both arms, through
  an overhead smash and a forehand, it stayed between -32 and +7 degrees; a real forearm turns through far more in a
  swing. "Neutral on all four" was the body model's resting pose. It is now withheld ("hand too small to tell") when
  the hand is under 45 pixels. **Nothing shows that it is any better above 45 pixels**: the owner's own clips (player
  about 450 pixels tall, so a hand of about 49) fall just over the line and will show a figure that has never been
  checked. Film a few seconds with the palm held plainly down, then plainly up, to find out.
- **Wrist extension** did move the way a wrist does through the smash (bent back 45 degrees in the cocked position,
  about 10 at contact, flexed 10 after), so it is kept, as "about". Not checkable by eye at this size.
- **The wrong arm.** The paddle hand is a vote over the clip (`hand_share`, the share of frames that put the paddle
  outline nearer the right wrist). On the smash it was 0.46, the left hand won, and the elbow, wrist and forearm shown
  were those of the arm without the paddle. Between 0.3 and 0.7 (or with no vote at all) the three are now withheld
  ("hitting hand not clear"). The vote itself is unchanged.
- **A hidden hand.** On one hit the player's back was to the camera and the paddle hand in front of the body. Wrist and
  forearm are now withheld when the wrist lies over the trunk in the picture and behind it in depth.
- **Signs and sides.** The first tests built their skeletons with the same rules as the module. `test_joints.CameraSpace`
  places bodies joint by joint in the camera's own space (y down), both hands, facing the camera and away; four
  deliberate mistakes in `joints.py` (pronation sign, extension sign, side-bend side, knees swapped) each fail it.
  `joints.hand_anatomy_ok` checks the module's left/right and palm/back against the hand itself (fingers curl to the
  palm, the thumb grows from the thumb side); every real hand passed. To run it on real data:
  `GROUNDIES_REAL_NPZ=/path/shot.npz python3 -m unittest test_joints.RealData` (no real data is kept here).

Not done: `knee_deepest_deg` looks back 15 frames whatever the frame rate, so it is half a second only on real-speed
video; forehand or backhand (`wing`) was "backhand" on a hit that the frames show as a forehand, which is the older
side rule and not part of this.

## Spending less GPU (from 0.14.0; reviewed in 0.14.1)

- **Scouting skips the paddle outlines.** Following a player to find their swings only needs the body's joints.
  Swing-finding reads only the joints and boxes from a scouting result (`hits_first.wrist_speeds`, `scout_tracks`).
- **Smaller reservations.** GPU machines reserve 2 cores and 16 GB instead of 4 and 32. Modal bills the larger of
  reserved and used, and lets a machine use more than it reserved when the host has it to spare; it does not promise
  that, and says nothing of what happens when the host has none (a limit, which would be an outright kill, is not set).
  0.14.0 reserved 12 GB against an unmeasured peak that arithmetic puts at 9 to 11 GB for a swing's clip and 12 to 17
  GB for a full 12-second clip; 16 GB costs 3% more a second and leaves less to luck. `timing.json` beside each result
  (clip mode too, from 0.14.1) records the real peak memory, GPU memory, GPU type and the seconds each stage took: set
  `GPU_RAM_MB` from those. Writing it can no longer cost a clip (it was written before the result was moved into
  place, inside the same error handling).
- **GPUs by the work, not by the clip.** An extra GPU does no less work; it shortens the wait and costs its start and
  its idle end. `_extra_gpus` adds one for every 300 frames of work (`FRAMES_PER_GPU`), up to five extra. 0.14.0
  counted clips (one GPU per three), which gave a GPU to three 60-frame scouting pieces: nearly as long starting and
  idling as working.
- **The swings' clips are cut in one reading of the video** (`hits_first._cut_many`, four clips to a reading). Each
  clip used to read the video from its start: 75 seconds for eight clips of a 33-second video on two cores, 35 now,
  while every GPU of the job waited, and long enough for the extra GPUs to shut down and load again. Same frames;
  the pictures differ by encoder noise only (as two runs of the old cutter also do).
- The first GPU now stays up 90 seconds after its last request instead of 180.
- **Not GPU, but paid by the second all the same:** the web machine reserved 8 cores and 16 GB and stayed 15 minutes
  after the last request; it is up for as long as the page is open. Now 4 cores reserved and 5 minutes.

Not measured on Modal: any of the above. Guesses that a `timing.json` or a bill would settle: how much of a scouting
piece the paddle outlines were; whether two reserved cores slow the GPU steps (compare `body_secs_per_player_frame`
with the 0.3 to 0.6 seen before); the real memory peak. Looked at and left alone: scouting every third frame instead of
every other (a third off the scouting, but the swing rule was tuned at every other and soft shots are already
missed); a lighter people-detector for scouting; leaving the body mesh out of a scouting result (under a second a
piece); a clip out with an extra GPU for four minutes is also done on the first GPU, so a slow start plus a long clip
can be paid for twice.
