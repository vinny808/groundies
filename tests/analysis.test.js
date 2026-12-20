const assert = require('assert');
const S = require('../analysis.js');

function phasesOk(res, keys) {
  assert.ok(res.swings && res.swings.length, res.error || res.reason || 'no swings');
  for (const s of res.swings) {
    for (const k of keys) assert.ok(Number.isInteger(s.phases[k]), s.name + ' missing ' + k);
    for (let i = 1; i < keys.length; i++) assert.ok(s.phases[keys[i]] >= s.phases[keys[i - 1]], s.name + ' phases out of order');
  }
}

const golf = S.analyze({ ...S.synthGolf(), sport: 'golf', hand: 'right', view: 'face' });
phasesOk(golf, ['start', 'top', 'impact', 'finish']);
assert.ok(golf.angles && golf.angles.length >= 20, 'golf joint series missing');
assert.ok(golf.swings[0].metrics.some(m => m.key === 'tempo'), 'tempo metric missing');

const flawed = S.analyze({ ...S.synthGolf({ back: 0.72, down: 0.3, turn: 70, sway: 0.21 }), sport: 'golf', hand: 'right', view: 'face' });
phasesOk(flawed, ['start', 'top', 'impact', 'finish']);

const g2 = S.synthGolf({ fps: 30 }); delete g2.world;
const golf2d = S.analyze({ ...g2, sport: 'golf', hand: 'right', view: 'dtl' });
phasesOk(golf2d, ['start', 'top', 'impact', 'finish']);
assert.strictEqual(golf2d.angles, null);

const pickle = S.analyze({ ...S.synthPickle({ fps: 30 }), sport: 'pickleball', hand: 'right' });
phasesOk(pickle, ['start', 'impact', 'finish']);
assert.ok(pickle.swings.length >= 2, 'expected several pickleball strokes, got ' + pickle.swings.length);
assert.ok(pickle.handUsed === 'left' || pickle.handUsed === 'right');

// Forearm roll: a pure swing must not count as twist; a 90° roll must read near 78° after the sampled window.
const mk = (roll, sw) => {
  const w = []; for (let i = 0; i < 33; i++) w.push({ x: 0, y: 0, z: 0, visibility: 1 });
  const a = sw * Math.PI / 180, r = roll * Math.PI / 180;
  const d = [Math.cos(a), Math.sin(a), 0], e1 = [0, 0, 1], e2 = [-Math.sin(a), Math.cos(a), 0];
  w[14] = { x: 0, y: 0, z: 0, visibility: 1 };
  w[16] = { x: d[0] * 0.25, y: d[1] * 0.25, z: 0, visibility: 1 };
  const lat = [0, 1, 2].map(k => e1[k] * Math.cos(r) + e2[k] * Math.sin(r));
  w[20] = { x: w[16].x + lat[0] * 0.04, y: w[16].y + lat[1] * 0.04, z: lat[2] * 0.04, visibility: 1 };
  w[18] = { x: w[16].x - lat[0] * 0.04, y: w[16].y - lat[1] * 0.04, z: -lat[2] * 0.04, visibility: 1 };
  return w;
};
function rollOf(fn) {
  const world = [], fr = [], times = [];
  for (let i = 0; i <= 30; i++) { world.push(fn(i)); fr.push(world[i].map(() => ({ x: 0.5, y: 0.5, visibility: 1 }))); times.push(i / 30); }
  const tr = S._buildTrack(fr, times, 100, 100, world);
  return S._forearmRoll(tr, S.ARM.right, 2, 28);
}
assert.ok(Math.abs(Math.abs(rollOf(i => mk(i * 3, 0))) - 78) < 8, 'roll90');
assert.ok(Math.abs(rollOf(i => mk(0, i * 3))) < 8, 'swing only');
assert.ok(Math.abs(Math.abs(rollOf(i => mk(i * 3, i * 3))) - 78) < 12, 'both');

console.log('analysis.test.js passed');
