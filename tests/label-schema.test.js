const assert = require('assert');
const S = require('../label-schema.js');
const fs = require('fs');
const path = require('path');

const old = JSON.parse(fs.readFileSync(path.join(__dirname, '../pipeline/labels/pro_doubles_33s.json'), 'utf8'));
const loaded = S.fromJSON(old);
assert.strictEqual(loaded.hits.length, 4);
assert.strictEqual(loaded.hits[0].frame, 317);
assert.strictEqual(loaded.not_hits.length, 5);
assert.strictEqual(loaded.tolerance_frames, 6);
assert.deepStrictEqual(loaded.paddle_angles, []);

const round = S.toJSON(loaded);
assert.ok(round.hits[0].frame === 317);
assert.ok(round.hits[0].note);
assert.ok(!round.paddle_angles, 'old files stay without paddle_angles when none were marked');

const doc = S.emptyDoc({ video: 'rally.mp4', fps: 30, labelled_by: 'Vince, 2026-12-23' });
doc.hits.push(S.normalizeHit({ frame: 12, player: 'near', wing: 'forehand', shot: 'drive' }));
doc.paddle_angles.push(S.normalizeAngle({ frame: 40, player: 'near', open_closed: 'open', degrees: 30, held_still: true }));
doc.paddle_angles.push(S.normalizeAngle({ frame: 80, open_closed: 'closed', degrees: 15 }));
const exported = S.toJSON(doc);
assert.strictEqual(exported.schema, 2);
assert.strictEqual(exported.hits[0].player, 'near');
assert.strictEqual(exported.hits[0].wing, 'forehand');
assert.strictEqual(exported.hits[0].shot, 'drive');
assert.strictEqual(exported.paddle_angles[0].face_deg, 30);
assert.strictEqual(exported.paddle_angles[1].face_deg, -15);
assert.ok(/open 30 degrees/.test(exported.paddle_angles[0].note));

const again = S.fromJSON(exported);
assert.strictEqual(again.paddle_angles[1].open_closed, 'closed');
assert.strictEqual(S.slug('My Rally.MOV'), 'my_rally');

console.log('label-schema.test.js ok');
