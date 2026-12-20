const assert = require('assert');
const P = require('../paddle.js');

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const ang = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (Math.hypot(...a) * Math.hypot(...b) || 1)))) * 180 / Math.PI;
function near(actual, expected, deg, label) {
  const d = ang(actual, expected);
  assert.ok(d < deg, label + ' off by ' + d.toFixed(1) + '°, got [' + actual.map(v => v.toFixed(2)) + ']');
}

function handPose(along, palm, wrist) {
  const w = wrist || [0.2, 1.0, 0.1];
  const n = Math.hypot(...along) || 1, u = along.map(v => v / n);
  let across = [u[1] * palm[2] - u[2] * palm[1], u[2] * palm[0] - u[0] * palm[2], u[0] * palm[1] - u[1] * palm[0]];
  const al = Math.hypot(...across) || 1; across = across.map(v => v / al);
  // palm = along × across, so across = palm × along after the right-hand rebuild below.
  across = [palm[1] * u[2] - palm[2] * u[1], palm[2] * u[0] - palm[0] * u[2], palm[0] * u[1] - palm[1] * u[0]];
  const cl = Math.hypot(...across) || 1; across = across.map(v => v / cl);
  return {
    wrist: w,
    elbow: [w[0] - u[0] * 0.25, w[1] - u[1] * 0.25, w[2] - u[2] * 0.25],
    index: [w[0] + u[0] * 0.08 + across[0] * 0.03, w[1] + u[1] * 0.08 + across[1] * 0.03, w[2] + u[2] * 0.08 + across[2] * 0.03],
    pinky: [w[0] + u[0] * 0.075 - across[0] * 0.03, w[1] + u[1] * 0.075 - across[1] * 0.03, w[2] + u[2] * 0.075 - across[2] * 0.03]
  };
}

const MPP = 0.005;                 // 200 px per metre
const FULL = P.PADDLE_LEN / MPP;   // in-plane paddle length in pixels
const SHORT = FULL * 0.14;         // strongly foreshortened, pointing at the camera

// Picture angles: x right, y down. Straight up is -π/2, out to the right is 0.
const up = P.poseFromMeasure({ angle: -Math.PI / 2, length: FULL, open: 0.9 }, handPose([0, 1, 0], [0, 0, 1]), MPP);
near(up.shaft, [0, 1, 0], 12, 'paddle pointing straight up');
near(up.face, [0, 0, 1], 25, 'face-on paddle pointing up');

const side = P.poseFromMeasure({ angle: 0, length: FULL, open: 0.9 }, handPose([1, 0, 0], [0, 0, 1]), MPP);
near(side.shaft, [1, 0, 0], 12, 'paddle pointing straight out to the side');
near(side.face, [0, 0, 1], 25, 'face-on paddle pointing to the side');

const toward = P.poseFromMeasure({ angle: 0, length: SHORT, open: 0.35 }, handPose([0, 0, 1], [0, 1, 0]), MPP);
near(toward.shaft, [0, 0, 1], 18, 'paddle pointing toward the camera');

const awayHand = handPose([0, 0, -1], [0, 1, 0]);
const away = P.poseFromMeasure({ angle: 0, length: SHORT, open: 0.35 }, awayHand, MPP);
near(away.shaft, [0, 0, -1], 18, 'paddle pointing away from the camera');

const openFace = P.poseFromMeasure({ angle: 0, length: FULL, open: 0.12 }, handPose([1, 0, 0], [0, 1, 0]), MPP);
near(openFace.shaft, [1, 0, 0], 12, 'open-face shaft');
near(openFace.face, [0, 1, 0], 20, 'open face');
assert.ok(openFace.face[1] > 0.75, 'open face should look upward');

const closedFace = P.poseFromMeasure({ angle: 0, length: FULL, open: 0.12 }, handPose([1, 0, 0], [0, -1, 0]), MPP);
near(closedFace.face, [0, -1, 0], 20, 'closed face');
assert.ok(closedFace.face[1] < -0.75, 'closed face should look downward');

const camOpen = P.poseFromMeasure({ angle: -Math.PI / 2, length: SHORT, open: 0.2 }, handPose([0, 0, 1], [0, 1, 0]), MPP);
near(camOpen.shaft, [0, 0, 1], 18, 'toward-camera shaft with open face');
near(camOpen.face, [0, 1, 0], 22, 'open face while pointing at the camera');

const camClosed = P.poseFromMeasure({ angle: -Math.PI / 2, length: SHORT, open: 0.2 }, handPose([0, 0, 1], [0, -1, 0]), MPP);
near(camClosed.face, [0, -1, 0], 22, 'closed face while pointing at the camera');

for (const pose of [up, side, toward, openFace, closedFace, camOpen, camClosed]) {
  assert.ok(Math.abs(dot(pose.shaft, pose.face)) < 0.08, 'face must stay perpendicular to the shaft');
  const gripToWrist = Math.hypot(pose.grip[0] - 0.2, pose.grip[1] - 1.0, pose.grip[2] - 0.1);
  assert.ok(gripToWrist < 0.12, 'grip should sit in the palm, not float off the wrist, dist=' + gripToWrist.toFixed(3));
}

const held = P.poseFromHand(handPose([1, 0.15, 0.1], [0, 0, 1]));
near(held.shaft, [1, 0.15, 0.1], 25, 'fallback shaft follows the hand and forearm');
assert.ok(!held.measured);
const heldGrip = Math.hypot(held.grip[0] - 0.2, held.grip[1] - 1.0, held.grip[2] - 0.1);
assert.ok(heldGrip < 0.12, 'fallback grip should sit in the palm');

// Picture y points down: a paddle drawn upward must lift to +Y in the figure.
const picUp = P.pictureShaft(-Math.PI / 2, 1, 0);
near(picUp, [0, 1, 0], 1, 'picture-up maps to figure-up');

// Finder: synthetic paddles at the same known picture angles.
function blank(w, h, v) { const g = new Uint8Array(w * h); g.fill(v); return g; }
function paintPaddle(g, w, h, hx, hy, ang, len, wid, val) {
  const dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
  for (let r = 8; r < len; r++) for (let k = -wid / 2; k <= wid / 2; k++) {
    const x = Math.round(hx + dx * r + nx * k), y = Math.round(hy + dy * r + ny * k);
    if (x >= 0 && y >= 0 && x < w && y < h) g[y * w + x] = val;
  }
}
function angOff(a, b) {
  let d = Math.abs(a - b); if (d > Math.PI) d = 2 * Math.PI - d;
  if (d > Math.PI / 2) d = Math.PI - d;
  return d;
}

const W = 240, H = 200, hx = 120, hy = 110;
for (const [name, angle] of [['up', -Math.PI / 2], ['side', 0], ['down', Math.PI / 2]]) {
  const img = blank(W, H, 40);
  paintPaddle(img, W, H, hx, hy, angle, 70, 28, 210);
  const hit = P.findFrame(img, W, H, { hx, hy, torso: 70 });
  assert.ok(hit.found, name + ' paddle should be found, conf=' + hit.conf);
  assert.ok(angOff(hit.angle, angle) < 0.4, name + ' finder angle off by ' + angOff(hit.angle, angle).toFixed(2));
  assert.ok(hit.length > 20, name + ' finder should report a length');
}

// A horizontal court line beside the hand must not beat the paddle leaving the hand.
{
  const img = blank(W, H, 40);
  paintPaddle(img, W, H, hx, hy, Math.PI / 2, 70, 28, 210);
  for (let x = 20; x < 220; x++) for (let y = hy - 2; y <= hy + 2; y++) img[y * W + x] = 200;
  const hit = P.findFrame(img, W, H, { hx, hy, torso: 70, ex: hx, ey: hy - 40 });
  assert.ok(hit.found, 'paddle beside a court line should still be found');
  assert.ok(angOff(hit.angle, Math.PI / 2) < 0.45, 'court line pulled the angle to ' + hit.angle.toFixed(2));
}

console.log('paddle-pose.test.js passed');
