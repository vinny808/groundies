# Groundies

A 3D mechanics breakdown of golf swings and pickleball strokes from a phone video. The video is
processed in the browser; nothing is uploaded.

It tracks the body with MediaPipe Pose, finds the swing or strokes, draws the hand path over
the video, shows a skinned 3D human (with a pickleball paddle), and reports measurements, joint
movements and rule-based coaching tips.

## Run it

It is a static site with no build step. Serve the folder and open it:

```
python3 -m http.server 8000
# then open http://localhost:8000
```

It must be served over http(s); opening `index.html` from disk will not load the tracker.
three.js, the fonts, and the human mesh are bundled with the page.

## Files

| File | What it does |
| --- | --- |
| `index.html` | Page layout and styles. |
| `label.html`, `label.js`, `label-schema.js` | Phone labelling page for hits and known paddle angles. Video stays on the device. See [`docs/labelling.md`](docs/labelling.md). |
| `app.js` | Page logic: decodes video frames, runs the tracker, playback, overlay drawing, joint table and chart. |
| `analysis.js` | Pure functions, no DOM. Swing and stroke detection, metrics, tips, joint-angle series, and synthetic test clips. Runs in Node. |
| `figure.js` | Skinned 3D human, paddle, court, and hand-path trail, drawn with the bundled three.js. The default look is a dark wireframe mannequin. |
| `annotate.js` | Teaching overlays: headline, step caption, label arrows, highlights, and a net guide line. |
| `paddle.js` | Browser paddle finder. Uses the tracked hand as a prior and marks each frame measured or estimated. |
| `court.js` | Court-line check and player placement from the feet in the video. |
| `models/human.glb` | Skinned human mesh built from the MakeHuman CC0 base mesh, rig, weights, and CC0 clothes, hair, eyes, and brows. See `models/LICENSE.txt`. |
| `vendor/three.min.js` | three.js r128, MIT. |
| `fonts/` | Barlow Condensed and Public Sans, SIL Open Font License 1.1. |
| `mp/` | MediaPipe Pose (legacy `@mediapipe/pose` 0.5, Apache 2.0). The binary model files are stored as base64 text (`*.b64.txt`) and decoded by `app.js` at start-up. |
| `tests/` | Node checks with pass/fail assertions: `node tests/analysis.test.js`, `node tests/joint-angles.test.js`, `node tests/paddle-court.test.js`, `node tests/paddle-pose.test.js`, `node tests/label-schema.test.js`. `python3 tests/eval_labels.test.py` checks hit and paddle scoring. `tests/paddle-pose.browser.html` checks the rendered 3D paddle. |
| `experiments/` | Earlier club and paddle trackers. They were not reliable enough to ship; `paddle.js` replaces them. |
| `tools/build_human_glb.py` | Rebuilds `models/human.glb` from the MakeHuman CC0 source files. Not needed to run the page. |

## How it works

1. `app.js` seeks through the video one frame at a time. Each frame goes to MediaPipe Pose,
   which returns 33 picture landmarks and 33 world landmarks (metres, hip-centred). Seeking is
   slower than reading frames during playback, but no frames are dropped and every device
   analyses the same frames. Reading during playback gave 4 frames of 360 on a slow browser.
2. Golf: a coarse first pass finds the swing, then a second pass re-reads only the swing in
   fine steps. Pickleball: 20 seconds are read at 30 samples a second from a chosen start point.
3. For pickleball, each sampled frame is searched for the paddle near each tracked hand.
   The search uses colour and local contrast, and it does not walk back up the forearm.
   The result is smoothed over time. The paddle is drawn on the hand chosen for the stroke.
   The picture angle is lifted into the 3D figure with y flipped (picture y points down) and
   with depth from the apparent length. The grip is seated in the palm. A frame with no
   confident paddle follows the hand more than the forearm.
4. `SwingLab.analyze()` in `analysis.js` returns swings with phases (setup, top, impact,
   finish, or start, contact, finish), metrics, tips, and a degrees-per-frame series for 30
   joint movements.
5. The page draws the overlay, the 3D figure, the joint table and the chart. The default 3D look is a dark wireframe mannequin with an orange paddle, a simple net, and a dark blue background. The clothed figure and court remain available. Teaching overlays can be added on the 3D view and exported as a vertical 1080×1920 clip.

## What has been checked

- Swing phases land on the right frames in four real face-on golf clips (two normal speed,
  two slow motion). Those checks were done before this change.
- Stroke detection found 7 of 8 real strokes in two real pickleball clips, with one false
  stroke. Those checks were done before this change.
- Joint-angle sign conventions (flexion +, extension −, pronation +, and so on) are correct on
  posed test figures.
- The example swing and the example pickleball strokes render as a skinned 3D human. The default 3D look is the wireframe mannequin.
- The paddle finder, smoothing, and court placement are covered by Node tests on synthetic
  pictures. Known paddle poses (up, to the side, toward the camera, face open and closed) are
  checked in Node and in a headless browser against the rendered 3D orientation.
- The skinned human is turned to the tracked shoulders and the mesh wrist is driven to the
  tracked wrist, so the paddle grip can sit in the visible hand.
- A public-domain pickleball clip was decoded offline into still frames. Frames 010, 018, and
  022 show a hanging paddle: the yellow cue runs along the visible paddle, and the 3D paddle
  from the video camera hangs the same way. Frame 012 is motion-blurred; the cue and the 3D
  paddle both point up and outward. Face angle on these frames is only approximate. The clip
  has a second person. A cold pose pass can lock onto the background player, so the app also
  checks side crops and prefers the larger person, then the person nearer the centre or the
  previous frame. No real-person video is stored in the repo.

## Known limits

- Shoulder and hip rotation read low: the tracker loses the far shoulder as the player turns.
- Wrist, forearm, shoulder-rotation and ankle readings rely on small hand and foot points
  and are rough.
- The paddle shaft is measured only when the video shows a clear paddle near the hand. Otherwise
  the paddle follows the hand and forearm, and the page says so.
- A single camera cannot fully separate paddle depth from face angle. Depth comes from apparent
  length, signed by the forearm. A wide outline with the face colour inside the edge means the
  face is toward the camera. The palm is used only when the outline is thin or unclear.
  The overlay draws the detected paddle so the picture cue can be compared with the 3D pose.
- Court lines are used only when several long lines are found. Many phone clips do not show
  enough of the court, so the player is placed from the feet in the picture.
- No golf club tracking and no ball tracking.
- Stroke names (drive, dink, volley) are guessed from hand speed and are inconsistent.
- Angle sizes have not been compared against any reference measurement.
- The human mesh is a generic adult body driven by the tracked joints. It is not a scan of
  the person in the video. The clothes are a simple shirt, shorts, socks, and court shoes.
  The face is a plain MakeHuman face, and the shoes are low-poly.
- MediaPipe Pose returns one person. The crop check prefers the larger, nearer player. It
  does not identify the paddle holder before the body is tracked, and two similar-sized
  players can still be confused.

## What is measured and what is estimated

- Body joints come from MediaPipe Pose.
- The paddle shaft is measured from the picture when the finder is confident, and taken from the
  hand and forearm on other frames. When the outline is wide, the face is drawn toward the
  camera. Face tilt uses the palm only when the outline is thin or unclear.
- Court position comes from the feet in the picture. Court lines are a supporting check, not a
  full court calibration.
- The 3D body is the tracked joints driving a rigged mesh. Depth still comes from one camera.

## Licences

- Human mesh, clothes, hair, eyes, and brows: MakeHuman CC0 1.0. See `models/LICENSE.txt`.
- three.js: MIT.
- Barlow Condensed and Public Sans: SIL Open Font License 1.1.
- MediaPipe Pose: Apache 2.0.

## Notes for collaborators

- Keep `analysis.js` free of DOM code so it stays testable in Node and reusable in other apps.
- Do not commit videos or tracking data of real people.
- Thresholds and target ranges in `analysis.js` are coaching rules of thumb, not validated
  values. Changes to them should be checked against real clips.

## Labelling a test set

Hit rules were tuned on one clip and scored on that same clip. To tell whether a later change helped, label your own footage on [`label.html`](label.html) (also at [vinny808.github.io/groundies/label.html](https://vinny808.github.io/groundies/label.html)). What to film, and how to add the JSON to the repo, is in [`docs/labelling.md`](docs/labelling.md). Score every labels file with `python pipeline/eval_labels.py`.

## GPU pipeline

The rented-GPU route (3D bodies and paddles for up to four players, ball tracking, hits, bounces, shot table and ball speed) lives in [`pipeline/`](pipeline/README.md). It is separate from the phone-only page and not wired into it yet.
