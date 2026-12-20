const assert = require('assert');
const S = require('../analysis.js');

// A person facing the camera (their right is picture-left, x negative; front is z negative; y is down).
function pose(mod) {
  const w = []; for (let i = 0; i < 33; i++) w.push({ x: 0, y: 0, z: 0, visibility: 1 });
  const set = (j, x, y, z) => { w[j] = { x, y, z, visibility: 1 }; };
  set(11, .2, -.5, 0); set(12, -.2, -.5, 0); set(23, .12, 0, 0); set(24, -.12, 0, 0); set(7, .07, -.72, 0); set(8, -.07, -.72, 0); set(0, 0, -.7, -.1);
  set(25, .12, .45, 0); set(26, -.12, .45, 0); set(27, .12, .9, 0); set(28, -.12, .9, 0); set(29, .12, .95, .05); set(30, -.12, .95, .05); set(31, .12, .97, -.2); set(32, -.12, .97, -.2);
  set(13, .2, -.2, 0); set(15, .2, -.2, -.25); set(14, -.2, -.2, 0); set(16, -.2, -.2, -.25);
  set(20, -.2 + .04, -.2, -.33); set(18, -.2 - .04, -.2, -.33); set(19, .2 - .04, -.2, -.33); set(17, .2 + .04, -.2, -.33);
  mod && mod(set, w); return w;
}
function series(mod) {
  const world = [], fr = [], times = [];
  for (let i = 0; i < 10; i++) { world.push(pose(mod)); fr.push(world[i].map(() => ({ x: .5, y: .5, visibility: 1 }))); times.push(i / 30); }
  const tr = S._buildTrack(fr, times, 100, 100, world);
  const L = S._jointSeries(tr);
  const get = k => L.find(s => s.key === k).values[5];
  return get;
}
function near(actual, expect, tol, label) {
  assert.ok(Math.abs(actual - expect) <= tol, label + ': got ' + actual.toFixed(1) + ', expected ' + expect + ' ± ' + tol);
}

const palmsDown = series(null);
near(palmsDown('rightPron'), 90, 25, 'palms down right pronation');
near(palmsDown('leftPron'), 90, 25, 'palms down left pronation');

const palmsUp = series(s => { s(20, -.24, -.2, -.33); s(18, -.16, -.2, -.33); s(19, .24, -.2, -.33); s(17, .16, -.2, -.33); });
near(palmsUp('rightPron'), -90, 25, 'palms up right pronation');

const thumbs = series(s => { s(20, -.2, -.24, -.33); s(18, -.2, -.16, -.33); s(19, .2, -.24, -.33); s(17, .2, -.16, -.33); });
near(thumbs('rightPron'), 0, 30, 'thumbs up pronation');

const flex = series(s => { s(20, -.16, -.14, -.31); s(18, -.24, -.14, -.31); s(19, .16, -.14, -.31); s(17, .24, -.14, -.31); });
assert.ok(flex('rightWristFlex') > 10, 'hands drop should flex the wrist, got ' + flex('rightWristFlex'));
const ext = series(s => { s(20, -.16, -.26, -.31); s(18, -.24, -.26, -.31); s(19, .16, -.26, -.31); s(17, .24, -.26, -.31); });
assert.ok(ext('rightWristFlex') < -10, 'hands lift should extend the wrist, got ' + ext('rightWristFlex'));

const stand = series(null);
near(stand('rightElbow'), 90, 15, 'neutral elbow');
near(stand('rightKnee'), 0, 20, 'neutral knee');
assert.ok(Math.abs(stand('trunkFlex')) < 15, 'neutral trunk');

const armOut = series(s => { s(14, -.5, -.5, 0); s(16, -.75, -.5, 0); s(20, -.83, -.5, -.04); s(18, -.83, -.5, .04); });
assert.ok(armOut('rightShAbd') > 40, 'arm out to the side should abduct, got ' + armOut('rightShAbd'));

const armFwd = series(s => { s(14, -.2, -.5, -.3); s(16, -.2, -.5, -.55); });
assert.ok(armFwd('rightShFlex') > 40, 'arm forward should flex the shoulder, got ' + armFwd('rightShFlex'));

const knee = series(s => { s(26, -.12, 0.02, -.45); s(28, -.12, .45, -.45); s(30, -.12, .5, -.4); s(32, -.12, .52, -.65); });
assert.ok(knee('rightKnee') > 50, 'bent knee, got ' + knee('rightKnee'));
assert.ok(knee('rightHipFlex') > 20, 'thigh forward, got ' + knee('rightHipFlex'));

const twist = series((s, w) => {
  const a = 40 * Math.PI / 180;
  for (const j of [11, 12]) { const p = w[j]; const x = p.x, z = p.z; p.x = x * Math.cos(a) - z * Math.sin(a); p.z = x * Math.sin(a) + z * Math.cos(a); }
});
assert.ok(Math.abs(twist('twist')) > 25, 'shoulder turn should show as twist, got ' + twist('twist'));

console.log('joint-angles.test.js passed');
