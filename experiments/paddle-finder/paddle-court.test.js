const assert = require('assert');
const P = require('./paddle.js');
const C = require('./court.js');
const S = require('../../analysis.js');

function blank(w, h, v) { const g = new Uint8Array(w * h); g.fill(v); return g; }
function paintPaddle(g, w, h, hx, hy, ang, len, wid, val) {
  const dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
  for (let r = 8; r < len; r++) for (let k = -wid / 2; k <= wid / 2; k++) {
    const x = Math.round(hx + dx * r + nx * k), y = Math.round(hy + dy * r + ny * k);
    if (x >= 0 && y >= 0 && x < w && y < h) g[y * w + x] = val;
  }
}

const W = 240, H = 180, hx = 110, hy = 100, ang = 0.6;
const img = blank(W, H, 40);
paintPaddle(img, W, H, hx, hy, ang, 70, 28, 210);
const hit = P.findFrame(img, W, H, { hx, hy, torso: 70 });
assert.ok(hit.found, 'synthetic paddle should be found, conf=' + hit.conf);
let dAng = Math.abs(hit.angle - ang); if (dAng > Math.PI) dAng = 2 * Math.PI - dAng;
if (dAng > Math.PI / 2) dAng = Math.PI - dAng;
assert.ok(dAng < 0.45, 'paddle angle off by ' + dAng.toFixed(2));
assert.ok(hit.open > 0.2, 'face-on paddle should read as open, got ' + hit.open);

const empty = P.findFrame(blank(W, H, 40), W, H, { hx, hy, torso: 70 });
assert.ok(!empty.found, 'blank frame must not count as a measured paddle');

const times = [0, 0.03, 0.06, 0.09];
const sm = P.smoothTrack([
  { found: true, conf: 0.8, angle: 0.2, open: 0.7, x: 10, y: 10 },
  { found: false, conf: 0 },
  { found: true, conf: 0.7, angle: 1.4, open: 0.4, x: 20, y: 12 },
  { found: true, conf: 0.7, angle: 1.5, open: 0.4, x: 22, y: 12 }
], times);
assert.strictEqual(sm.found[0], 1);
assert.ok(sm.found[2] === 1 && sm.angle[2] < 1.4, 'smoothing should pull a jump toward the previous angle');

const lifted = P.lift({ angle: 0, length: 80, open: 0.9 }, [0, 1, 0], 0.005);
assert.ok(lifted.measured && lifted.shaft && lifted.face);
const dot = lifted.shaft[0] * lifted.face[0] + lifted.shaft[1] * lifted.face[1] + lifted.shaft[2] * lifted.face[2];
assert.ok(Math.abs(dot) < 0.15, 'face should stay roughly perpendicular to the shaft');
assert.ok(lifted.shaft[0] > 0.9, 'a paddle pointing right in the picture should point right in the figure');

// Court lines: a blank frame is not reliable. A drawn court is.
const blankCourt = C.detectLines(blank(160, 120, 30), 160, 120);
assert.strictEqual(blankCourt.reliable, false);
const drawn = blank(160, 120, 40);
for (let x = 20; x < 140; x++) { drawn[20 * 160 + x] = 230; drawn[100 * 160 + x] = 230; drawn[60 * 160 + x] = 230; }
for (let y = 20; y < 100; y++) { drawn[y * 160 + 20] = 230; drawn[y * 160 + 140] = 230; drawn[y * 160 + 80] = 230; }
const seen = C.detectLines(drawn, 160, 120);
assert.ok(seen.lines.length >= 2, 'drawn lines should produce detections');

const mid = C.placeFromFeet(640, 500, 1280, 720, 280, { reliable: false });
const left = C.placeFromFeet(200, 500, 1280, 720, 280, { reliable: false });
assert.ok(left.x < mid.x, 'feet on the left of the picture should place the player left of centre');
assert.strictEqual(mid.source, 'feet');

const clip = S.synthPickle({ fps: 30 });
const res = S.analyze({ ...clip, sport: 'pickleball', hand: 'right' });
const placed = C.placeTrack(res.track, { reliable: false });
assert.strictEqual(placed.x.length, res.track.T);
assert.ok(placed.source === 'feet');

console.log('paddle-court.test.js passed');
