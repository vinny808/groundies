# Swing path analyzer

A web page that analyses golf swings and pickleball strokes from a phone video. The video is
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

## Files

| File | What it does |
| --- | --- |
| `index.html` | Page layout and styles. |
| `app.js` | Page logic: reads video frames, runs the tracker, playback, overlay drawing, joint table and chart. |
| `analysis.js` | Pure functions, no DOM. Swing and stroke detection, metrics, tips, joint-angle series, and synthetic test clips. Runs in Node. |
| `figure.js` | 3D mannequin and paddle, drawn with three.js (loaded from cdnjs). |
| `mp/` | MediaPipe Pose (legacy `@mediapipe/pose` 0.5, Apache 2.0). The binary model files are stored as base64 text (`*.b64.txt`) and decoded by `app.js` at start-up. |
| `tests/` | Node checks: `node tests/analysis.test.js`, `node tests/joint-angles.test.js`. They print results to compare by eye; they are not pass/fail assertions yet. |
| `experiments/` | Not used by the page. `club.js` is a golf club tracker and `paddle_proto.py` a paddle finder; both were tested on real footage and were not reliable enough to ship. |

## How it works

1. `app.js` seeks through the video and sends each frame to MediaPipe Pose, collecting 33
   picture landmarks and 33 world landmarks (metres, hip-centred) per frame.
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
- Run in desktop Chrome only. Not yet run on a phone.

## Known limits

- Shoulder and hip rotation read low: the tracker loses the far shoulder as the player turns.
- Wrist, forearm, shoulder-rotation and ankle readings rely on small hand and foot points
  and are rough.
- The paddle on the 3D figure is posed from the hand, not measured. It does not show an open
  or closed face correctly.
- No golf club tracking and no ball tracking.
- Stroke names (drive, dink, volley) are guessed from hand speed and are inconsistent.
- The 3D figure stays in one spot; the player's position on the court is not measured.
- Angle sizes have not been compared against any reference measurement.

## Planned direction

The target is a full 3D body with an accurately placed paddle or club, on a 3D court. That
needs work this browser-only version cannot do:

1. 3D body reconstruction on a rented GPU (candidate: Meta SAM 3D Body; check its licence).
2. A trained paddle and club detector, from labelled footage.
3. Court-line detection to place the player on the court.
4. Ball tracking for contact timing, shot direction and landing spots.

## Notes for collaborators

- Keep `analysis.js` free of DOM code so it stays testable in Node and reusable in other apps.
- Do not commit videos or tracking data of real people.
- Thresholds and target ranges in `analysis.js` are coaching rules of thumb, not validated
  values. Changes to them should be checked against real clips.
