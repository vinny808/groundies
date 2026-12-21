# Groundies

A 3D mechanics breakdown of golf swings and pickleball strokes from a phone video. The video is
processed in the browser; nothing is uploaded.

It tracks the body with MediaPipe Pose, finds the swing or strokes, draws the hand path over
the video, shows a 3D mannequin (with a pickleball paddle), and reports measurements, joint
movements and rule-based coaching tips.

## Run it

It is a static site with no build step. Serve the folder and open it:

```
python3 -m http.server 8000
# then open http://localhost:8000
```

It must be served over http(s); opening `index.html` from disk will not load the tracker.
three.js and the fonts are bundled with the page.

## Files

| File | What it does |
| --- | --- |
| `index.html` | Page layout and styles. |
| `app.js` | Page logic: reads video frames by seeking, runs the tracker, playback, overlay drawing, joint table and chart. |
| `analysis.js` | Pure functions, no DOM. Swing and stroke detection, metrics, tips, joint-angle series, and synthetic test clips. Runs in Node. |
| `figure.js` | 3D mannequin built from simple shapes, paddle, court floor, and hand-path trail, drawn with the bundled three.js. |
| `vendor/three.min.js` | three.js r128, MIT. |
| `fonts/` | Barlow Condensed and Public Sans, SIL Open Font License 1.1. |
| `mp/` | MediaPipe Pose (legacy `@mediapipe/pose` 0.5, Apache 2.0). The binary model files are stored as base64 text (`*.b64.txt`) and decoded by `app.js` at start-up. |
| `tests/` | Node checks with pass/fail assertions: `node tests/analysis.test.js`, `node tests/joint-angles.test.js`. |
| `experiments/` | Work that is not used by the page. See below. |

### Experiments (not loaded by the page)

| Folder or file | What it is | Why it is not in the page |
| --- | --- | --- |
| `experiments/skinned-human/` | A rigged human mesh (`models/human.glb`, MakeHuman CC0), the script that builds it, and the `figure.js` and `app.js` that drove it. | The mesh rendered as stretched, exploded shapes in headless Chrome, on the example swing and on real tracking. That `app.js` also read frames while the video played, which dropped frames on any device slower than real time (4 of 360 in the test run). |
| `experiments/paddle-finder/` | A browser paddle finder (`paddle.js`), court-line check (`court.js`) and their tests: `node experiments/paddle-finder/paddle-court.test.js`, `node experiments/paddle-finder/paddle-pose.test.js`. | Its colour rules are written for a grey paddle with a pink edge, and its skin rule is a narrow RGB range. It has not been shown to work on other paddles or players. |
| `experiments/club.js` | A golf club tracker that scores directions leaving the hands. | Found the club only at setup and early takeaway on real range clips. |
| `experiments/paddle_proto.py` | A paddle finder using background removal. | Found the paddle in about 13% of frames on two real court clips. |

## How it works

1. `app.js` seeks through the video one frame at a time and sends each frame to MediaPipe
   Pose, collecting 33 picture landmarks and 33 world landmarks (metres, hip-centred) per frame.
   Seeking is slower than reading frames during playback, but no frames are dropped and every
   device analyses the same frames.
2. Golf: a coarse first pass finds the swing, then a second pass re-reads only the swing in
   fine steps. Pickleball: 12 seconds are read at 30 samples a second from a chosen start point.
3. `SwingLab.analyze()` in `analysis.js` returns swings with phases (setup, top, impact,
   finish, or start, contact, finish), metrics, tips, and a degrees-per-frame series for 30
   joint movements.
4. The page draws the overlay, the 3D figure, the joint table and the chart.

## What has been checked

- Swing phases land on the right frames in four real face-on golf clips (two normal speed,
  two slow motion).
- Stroke detection found 7 of 8 real strokes in two real pickleball clips, with one false
  stroke.
- Joint-angle sign conventions (flexion +, extension −, pronation +, and so on) are correct on
  posed test figures.
- The 3D mannequin, paddle and court floor render correctly in headless Chrome on the example
  clips and on tracking data from a real court clip.
- Run in desktop Chrome only. Not yet run on a phone.

## Known limits

- Shoulder and hip rotation read low: the tracker loses the far shoulder as the player turns.
- Wrist, forearm, shoulder-rotation and ankle readings rely on small hand and foot points
  and are rough.
- The paddle on the 3D figure is posed from the hand, not measured. It does not show an open
  or closed face correctly.
- The court floor is drawn at full size for scale. The figure always stands just inside the
  near baseline; the player's real position on the court is not measured.
- The mannequin is built from simple shapes placed between tracked joints. It is not a body
  mesh and does not show the player's build.
- No golf club tracking and no ball tracking.
- Stroke names (drive, dink, volley) are guessed from hand speed and are inconsistent.
- Angle sizes have not been compared against any reference measurement.
- MediaPipe Pose returns one person. A second person in the shot can be tracked by mistake.

## Planned direction

The target is a full 3D body with an accurately placed paddle or club, on a 3D court. That
needs work this browser-only version cannot do:

1. 3D body reconstruction on a rented GPU (candidate: Meta SAM 3D Body; check its licence).
2. A trained paddle and club detector, from labelled footage.
3. Court-line detection to place the player on the court.
4. Ball tracking for contact timing, shot direction and landing spots.

## Licences

- Human mesh in `experiments/skinned-human/` (not used by the page): MakeHuman CC0 1.0. See `experiments/skinned-human/models/LICENSE.txt`.
- three.js: MIT.
- Barlow Condensed and Public Sans: SIL Open Font License 1.1.
- MediaPipe Pose: Apache 2.0.

## Notes for collaborators

- Keep `analysis.js` free of DOM code so it stays testable in Node and reusable in other apps.
- Do not commit videos or tracking data of real people.
- Thresholds and target ranges in `analysis.js` are coaching rules of thumb, not validated
  values. Changes to them should be checked against real clips.
- A change to the 3D figure should be checked by looking at the rendered page. The tests do not
  look at the picture, so they can pass while the figure is broken.
