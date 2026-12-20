/* Swing analysis: pure functions, no DOM. Input is body landmarks per sampled frame
   (MediaPipe Pose numbering). `frames` are picture positions (x/y normalised 0..1) and the
   optional `world` are 3D positions in metres centred on the hips (x right, y down, z away
   from the camera). Output is swings, phases, metrics and tips.
   Picture distances are measured in "torso lengths" (mid-shoulder to mid-hip) so results do
   not depend on how far the camera is from the player. */
(function (root) {
  const NOSE = 0, LEAR = 7, REAR = 8, LSH = 11, RSH = 12, LEL = 13, REL = 14, LWR = 15, RWR = 16,
        LHIP = 23, RHIP = 24, LKN = 25, RKN = 26, LAN = 27, RAN = 28;
  const USED = [NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN];
  const USED3 = USED.concat([LEAR, REAR, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32]);
  const ARM = {
    left: { sh: LSH, el: LEL, wr: LWR, hip: LHIP, kn: LKN, an: LAN, pinky: 17, index: 19, thumb: 21, heel: 29, toe: 31 },
    right: { sh: RSH, el: REL, wr: RWR, hip: RHIP, kn: RKN, an: RAN, pinky: 18, index: 20, thumb: 22, heel: 30, toe: 32 }
  };
  const TORSO_METRES = 0.5; // typical adult, used only for the rough mph figure

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const deg = r => r * 180 / Math.PI;
  const wrap = a => ((a + 540) % 360) - 180;
  const median = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = a => Math.hypot(a[0], a[1], a[2]);
  const unit = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const perp = (a, u) => { const d = dot(a, u); return [a[0] - d * u[0], a[1] - d * u[1], a[2] - d * u[2]]; };
  const between = (a, b) => deg(Math.acos(clamp(dot(unit(a), unit(b)), -1, 1)));

  function movingAverage(a, win) {
    const n = a.length, h = Math.floor(win / 2), out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0, c = 0;
      for (let j = Math.max(0, i - h); j <= Math.min(n - 1, i + h); j++) { s += a[j]; c++; }
      out[i] = s / c;
    }
    return out;
  }
  function fillGaps(a, ok) {
    const n = a.length; let last = -1;
    for (let i = 0; i < n; i++) {
      if (!ok[i]) continue;
      if (last < 0) for (let k = 0; k < i; k++) a[k] = a[i];
      else for (let k = last + 1; k < i; k++) a[k] = a[last] + (a[i] - a[last]) * (k - last) / (i - last);
      last = i;
    }
    if (last >= 0) for (let k = last + 1; k < n; k++) a[k] = a[last];
  }

  // Build gap-filled, lightly smoothed tracks for each joint we use.
  function buildTrack(frames, times, W, H, world) {
    const T = frames.length, fps = (T - 1) / Math.max(1e-6, times[T - 1] - times[0]);
    let seen = 0;
    const joints = {}, jvis = {};
    for (const j of USED) {
      const x = new Float64Array(T), y = new Float64Array(T), ok = new Uint8Array(T);
      for (let i = 0; i < T; i++) {
        const p = frames[i] && frames[i][j];
        if (p && (p.visibility === undefined || p.visibility > 0.25)) { x[i] = p.x * W; y[i] = p.y * H; ok[i] = 1; }
      }
      fillGaps(x, ok); fillGaps(y, ok);
      joints[j] = { x: movingAverage(x, 3), y: movingAverage(y, 3) };
      let vs = 0, vn = 0; for (let i = 0; i < T; i++) if (frames[i] && frames[i][j]) { vs += frames[i][j].visibility === undefined ? 1 : frames[i][j].visibility; vn++; }
      jvis[j] = vn ? vs / vn : 0;
    }
    for (let i = 0; i < T; i++) if (frames[i]) seen++;
    const mid = (a, b) => ({
      x: joints[a].x.map((v, i) => (v + joints[b].x[i]) / 2),
      y: joints[a].y.map((v, i) => (v + joints[b].y[i]) / 2)
    });
    const sh = mid(LSH, RSH), hip = mid(LHIP, RHIP);
    const torsoSeries = Array.from(sh.x, (v, i) => Math.hypot(v - hip.x[i], sh.y[i] - hip.y[i]));
    const feetSeen = jvis[LAN] >= 0.6 && jvis[RAN] >= 0.6, feet = mid(LAN, RAN);
    const tr = { T, fps, times, W, H, joints, sh, hip, feet, feetSeen, torso: median(torsoSeries) || 1, coverage: seen / T };
    if (world && world.some(Boolean)) {
      tr.w = {}; tr.vis = {};
      for (const j of USED3) {
        const x = new Float64Array(T), y = new Float64Array(T), z = new Float64Array(T), ok = new Uint8Array(T), vis = new Float64Array(T);
        for (let i = 0; i < T; i++) {
          const p = world[i] && world[i][j];
          if (p) { x[i] = p.x; y[i] = p.y; z[i] = p.z; ok[i] = 1; vis[i] = p.visibility === undefined ? 1 : p.visibility; }
        }
        fillGaps(x, ok); fillGaps(y, ok); fillGaps(z, ok);
        tr.w[j] = { x: movingAverage(x, 3), y: movingAverage(y, 3), z: movingAverage(z, 5) };
        tr.vis[j] = vis;
      }
      tr.feetY = median(Array.from(tr.w[LAN].y, (v, i) => Math.max(v, tr.w[RAN].y[i])));
    }
    return tr;
  }

  // Hand speed relative to the hips, in torso lengths per second.
  function handSeries(tr, sport, hand, smoothSec) {
    const J = tr.joints, T = tr.T;
    const hx = new Float64Array(T), hy = new Float64Array(T);
    const dom = hand === 'left' ? LWR : RWR;
    for (let i = 0; i < T; i++) {
      if (sport === 'golf') { hx[i] = (J[LWR].x[i] + J[RWR].x[i]) / 2; hy[i] = (J[LWR].y[i] + J[RWR].y[i]) / 2; }
      else { hx[i] = J[dom].x[i]; hy[i] = J[dom].y[i]; }
    }
    const sp = new Float64Array(T);
    for (let i = 0; i < T; i++) {
      const a = Math.max(0, i - 1), b = Math.min(T - 1, i + 1), dt = tr.times[b] - tr.times[a] || 1;
      const dx = (hx[b] - tr.hip.x[b]) - (hx[a] - tr.hip.x[a]);
      const dy = (hy[b] - tr.hip.y[b]) - (hy[a] - tr.hip.y[a]);
      sp[i] = Math.hypot(dx, dy) / tr.torso / dt;
    }
    const out = { x: hx, y: hy, speed: sp, smooth: movingAverage(sp, Math.max(3, Math.round(tr.fps * smoothSec) | 1)) };
    if (tr.w) {
      const w = tr.w, pick = (k, i) => sport === 'golf' ? (w[LWR][k][i] + w[RWR][k][i]) / 2 : w[dom][k][i];
      out.w = { x: Float64Array.from({ length: T }, (_, i) => pick('x', i)), y: Float64Array.from({ length: T }, (_, i) => pick('y', i)), z: Float64Array.from({ length: T }, (_, i) => pick('z', i)) };
    }
    return out;
  }

  const frames = (tr, sec) => Math.max(1, Math.round(sec * tr.fps));
  function argBest(a, from, to, better) {
    let k = from;
    for (let i = from; i <= to; i++) if (better(a[i], a[k])) k = i;
    return k;
  }
  function angleAt(tr, a, b, c, i) { // angle at joint b in the picture, degrees
    const J = tr.joints, v1x = J[a].x[i] - J[b].x[i], v1y = J[a].y[i] - J[b].y[i],
          v2x = J[c].x[i] - J[b].x[i], v2y = J[c].y[i] - J[b].y[i];
    const d = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) || 1;
    return deg(Math.acos(clamp((v1x * v2x + v1y * v2y) / d, -1, 1)));
  }

  /* ---------- 3D helpers (need tr.w) ---------- */
  const P3 = (tr, j, i) => [tr.w[j].x[i], tr.w[j].y[i], tr.w[j].z[i]];
  const mid3 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  const angle3 = (tr, a, b, c, i) => between(sub(P3(tr, a, i), P3(tr, b, i)), sub(P3(tr, c, i), P3(tr, b, i)));
  const jointAngle = (tr, a, b, c, i) => tr.w ? angle3(tr, a, b, c, i) : angleAt(tr, a, b, c, i);
  const yaw = (tr, a, b, i) => deg(Math.atan2(tr.w[a].z[i] - tr.w[b].z[i], tr.w[a].x[i] - tr.w[b].x[i]));
  const turned = (tr, a, b, i0, i1) => Math.abs(wrap(yaw(tr, a, b, i1) - yaw(tr, a, b, i0)));
  const handSeen = (tr, s, i) => (tr.vis[s.pinky][i] + tr.vis[s.index][i]) / 2 >= 0.5;
  // Bend at the wrist: 0 means the hand is in line with the forearm.
  function wristBend(tr, s, i) {
    const wr = P3(tr, s.wr, i);
    return between(sub(wr, P3(tr, s.el, i)), sub(mid3(P3(tr, s.index, i), P3(tr, s.pinky, i)), wr));
  }
  // Twist of the forearm about its own axis between two frames, degrees (pronation or supination).
  function forearmRoll(tr, s, i0, i1) {
    const axis = i => unit(sub(P3(tr, s.wr, i), P3(tr, s.el, i)));
    const across = (i, u) => perp(sub(P3(tr, s.index, i), P3(tr, s.pinky, i)), u);
    let total = 0, u0 = axis(i0), p0 = across(i0, u0);
    for (let i = i0 + 1; i <= i1; i++) {
      const u1 = axis(i), p1 = across(i, u1);
      // carry the previous hand direction along with the forearm's own swing, then compare
      const k = cross(u0, u1), s2 = len(k), c = clamp(dot(u0, u1), -1, 1);
      let q = p0;
      if (s2 > 1e-9) { const n = [k[0] / s2, k[1] / s2, k[2] / s2], a = Math.atan2(s2, c), kx = cross(n, p0), d = dot(n, p0);
        q = [0, 1, 2].map(m => p0[m] * Math.cos(a) + kx[m] * Math.sin(a) + n[m] * d * (1 - Math.cos(a))); }
      total += deg(Math.atan2(dot(cross(q, p1), u1), dot(q, p1)));
      u0 = u1; p0 = p1;
    }
    return total;
  }
  /* ---------- Joint movements over time (need tr.w) ----------
     One series of degrees per movement, for every sampled frame. Conventions:
     flexion, abduction, pronation, dorsiflexion and radial deviation are positive;
     extension, adduction, supination, plantarflexion and ulnar deviation are negative.
     "rough" series depend on the small hand and foot points and are the least reliable. */
  function jointSeries(tr) {
    const T = tr.T, vis = tr.vis, list = [], UP = [0, -1, 0];
    const V = (j, i) => P3(tr, j, i), neg = a => [-a[0], -a[1], -a[2]];
    const add = (group, key, label, rough) => { const s = { group, key, label, rough: !!rough, values: new Float32Array(T).fill(NaN) }; list.push(s); return s.values; };
    const signed = (a, b, axis) => deg(Math.atan2(dot(cross(a, b), axis), dot(a, b)));
    const lean = (v, toward, along) => deg(Math.atan2(dot(v, toward), dot(v, along)));
    const S = 'Spine and pelvis', N = 'Head and neck';
    const o = {
      trunkFlex: add(S, 'trunkFlex', 'Trunk forward bend (flexion)'), trunkSide: add(S, 'trunkSide', 'Trunk side bend, to your right +'),
      twist: add(S, 'twist', 'Trunk twist, shoulders against hips'), pelRot: add(S, 'pelvisRot', 'Pelvis rotation from clip start'), pelTilt: add(S, 'pelvisTilt', 'Pelvis side tilt, right hip up +'),
      neckFlex: add(N, 'neckFlex', 'Neck forward bend (flexion)'), neckSide: add(N, 'neckSide', 'Neck side tilt, to your right +'), headTurn: add(N, 'headTurn', 'Head turn against shoulders')
    };
    const A = {}, Lg = {};
    for (const side of ['left', 'right']) {
      const g = side === 'left' ? 'Left arm' : 'Right arm';
      A[side] = { shFlex: add(g, side + 'ShFlex', 'Shoulder flexion + / extension −'), shAbd: add(g, side + 'ShAbd', 'Shoulder abduction + / adduction −'),
        shRot: add(g, side + 'ShRot', 'Shoulder rotation, internal + / external −', true), elbow: add(g, side + 'Elbow', 'Elbow flexion (0 is straight)'),
        pron: add(g, side + 'Pron', 'Forearm pronation + / supination −', true), wFlex: add(g, side + 'WristFlex', 'Wrist flexion + / extension −', true),
        wDev: add(g, side + 'WristDev', 'Wrist radial + / ulnar − deviation', true) };
    }
    for (const side of ['left', 'right']) {
      const g = side === 'left' ? 'Left leg' : 'Right leg';
      Lg[side] = { hipFlex: add(g, side + 'HipFlex', 'Hip flexion + / extension −'), hipAbd: add(g, side + 'HipAbd', 'Hip abduction + / adduction −'),
        knee: add(g, side + 'Knee', 'Knee flexion (0 is straight)'), ankle: add(g, side + 'Ankle', 'Ankle dorsiflexion + / plantarflexion −', true) };
    }
    const yawOf = (l, r) => deg(Math.atan2(r[2] - l[2], r[0] - l[0]));
    let hipYaw0 = null;
    for (let i = 0; i < T; i++) {
      const lh = V(LHIP, i), rh = V(RHIP, i), ls = V(LSH, i), rs = V(RSH, i), pc = mid3(lh, rh), sc = mid3(ls, rs);
      const sp = sub(sc, pc), d = unit(sub(pc, sc));                       // d: along the trunk, shoulders to hips
      const frame = (l, r) => { const a = unit(perp(sub(r, l), d)); return { a, f: cross(a, d) }; }; // a: your right, f: your front
      const chest = frame(ls, rs), pelvis = frame(lh, rh);
      const aH = unit(perp(sub(rh, lh), UP)), fH = cross(UP, aH);
      o.trunkFlex[i] = lean(sp, fH, UP); o.trunkSide[i] = lean(sp, aH, UP);
      o.twist[i] = wrap(yawOf(ls, rs) - yawOf(lh, rh));
      if (hipYaw0 === null) hipYaw0 = yawOf(lh, rh);
      o.pelRot[i] = wrap(yawOf(lh, rh) - hipYaw0);
      o.pelTilt[i] = deg(Math.asin(clamp((lh[1] - rh[1]) / (len(sub(rh, lh)) || 1), -1, 1)));
      const le = V(LEAR, i), re = V(REAR, i), hv = sub(mid3(le, re), sc);
      o.neckFlex[i] = lean(hv, chest.f, neg(d)); o.neckSide[i] = lean(hv, chest.a, neg(d));
      o.headTurn[i] = wrap(yawOf(le, re) - yawOf(ls, rs));
      for (const side of ['left', 'right']) {
        const s = ARM[side], R = side === 'right', a = A[side], g = Lg[side];
        const sh = V(s.sh, i), el = V(s.el, i), wr = V(s.wr, i), u = sub(el, sh), fa = sub(wr, el), fu = unit(fa), uu = unit(u);
        a.shFlex[i] = lean(u, chest.f, d); a.shAbd[i] = lean(u, R ? chest.a : neg(chest.a), d);
        const bend = between(u, fa); a.elbow[i] = bend;
        if (bend > 25) { const ref = perp(chest.f, uu); if (len(ref) > 0.3) { const sg = signed(ref, perp(fa, uu), uu); a.shRot[i] = R ? -sg : sg; } }
        if (vis[s.index][i] >= 0.5 && vis[s.pinky][i] >= 0.5) {
          const ix = V(s.index, i), pk = V(s.pinky, i), p = perp(sub(ix, pk), fu), pF = unit(p), hd = sub(mid3(ix, pk), wr);
          if (bend > 20) { const sg = signed(cross(u, fa), p, fu); a.pron[i] = wrap(R ? -sg - 90 : sg - 90 + 180); }
          const fl = lean(hd, cross(pF, fu), fu); a.wFlex[i] = R ? fl : -fl;
          a.wDev[i] = lean(hd, pF, fu);
        }
        const hp = V(s.hip, i), kn = V(s.kn, i), an = V(s.an, i), th = sub(kn, hp), shank = sub(an, kn);
        g.hipFlex[i] = lean(th, pelvis.f, d); g.hipAbd[i] = lean(th, R ? pelvis.a : neg(pelvis.a), d);
        g.knee[i] = between(th, shank);
        if (vis[s.heel][i] >= 0.5 && vis[s.toe][i] >= 0.5) g.ankle[i] = between(sub(V(s.toe, i), V(s.heel, i)), shank) - 90;
      }
    }
    for (const sres of list) { // steady the curves, leaving gaps where the joint was not visible
      const v = sres.values, out = new Float32Array(T).fill(NaN);
      for (let i = 0; i < T; i++) { if (isNaN(v[i])) continue; let sum = 0, c = 0; for (let k = Math.max(0, i - 2); k <= Math.min(T - 1, i + 2); k++) if (!isNaN(v[k])) { sum += v[k]; c++; } out[i] = sum / c; }
      sres.values = out;
    }
    return list;
  }
  function metric(group, key, label, display, status, note) { return { group, key, label, display, status, note }; }
  const G = { tempo: 'Tempo and speed', rot: 'Rotation', arms: 'Arms and wrists', post: 'Posture and balance', shot: 'Stroke' };
  const ROUGH = ' Rough reading: hand points are small in a full-body video.';

  /* ---------- Golf ---------- */
  function analyzeGolf(tr, hand, view, slowmo) {
    const h = handSeries(tr, 'golf', hand, 0.12), T = tr.T, last = T - 1;
    // A clip can hold more than one burst of hand speed (a practice swing, the end of an earlier
    // swing). Take the fastest one that has a real backswing before it.
    const none = { swings: [], hand: h, reason: 'No full swing found. Film one swing from setup to finish with your whole body in view.' };
    // All of the tests below are about shape, not seconds, so slow-motion clips work too.
    const gmax = h.smooth[argBest(h.smooth, 0, last, (a, b) => a > b)], cands = [];
    for (let i = 1; i < last; i++) if (h.smooth[i] >= Math.max(0.6, 0.15 * gmax) && h.smooth[i] >= h.smooth[i - 1] && h.smooth[i] >= h.smooth[i + 1]) cands.push(i);
    const dist = (i, j) => Math.hypot((h.x[i] - tr.hip.x[i]) - (h.x[j] - tr.hip.x[j]), (h.y[i] - tr.hip.y[i]) - (h.y[j] - tr.hip.y[j])) / tr.torso;
    let peak = -1, impact = 0, top = 0, start = 0;
    for (const c of cands.sort((a, b) => h.smooth[b] - h.smooth[a])) {
      // impact: hands at their lowest while they are still moving fast
      let lo = c, hi = c; while (lo > 0 && h.smooth[lo] > 0.5 * h.smooth[c]) lo--; while (hi < last && h.smooth[hi] > 0.5 * h.smooth[c]) hi++;
      const im = argBest(h.y, lo, hi, (a, b) => a > b);
      if (h.y[im] < tr.hip.y[im] - 0.35 * tr.torso) continue;        // hands are not down by the hips: not an impact
      // top: the highest the hands got before coming down, searching back until they are near the impact spot again
      let tp = im, back = im, risen = false;
      while (back > 0) { back--; if (h.y[back] < h.y[tp]) tp = back; if ((h.y[im] - h.y[tp]) / tr.torso >= 0.5) risen = true; if (risen && dist(back, im) < 0.35) break; }
      if (!risen || back === 0 && dist(0, im) >= 0.35) continue;   // no backswing in the clip before this burst
      const quietC = Math.max(0.1, 0.04 * h.smooth[c]);
      let st = back; while (st > 0 && h.smooth[st] >= quietC) st--;
      peak = c; impact = im; top = tp; start = st; break;
    }
    if (peak < 0) return none;
    const quiet = Math.max(0.1, 0.04 * h.smooth[peak]);
    let f = impact; while (f < last && h.smooth[f] > 0.5 * h.smooth[peak]) f++;
    while (f < last && h.smooth[f] >= quiet) f++;
    const finish = f;

    const J = tr.joints, U = tr.torso, t = tr.times, has3 = !!tr.w;
    const lead = ARM[hand === 'left' ? 'right' : 'left'], trail = ARM[hand === 'left' ? 'left' : 'right'];
    const back = t[top] - t[start], down = t[impact] - t[top];
    const ratio = down > 0 ? back / down : 0;
    const M = [], tips = [];

    const slow = !!slowmo;
    M.push(metric(G.tempo, 'tempo', 'Tempo', ratio.toFixed(1) + ' : 1',
      slow ? 'info' : ratio >= 2.5 && ratio <= 3.5 ? 'good' : 'work',
      slow ? 'Not judged for slow-motion video: phones change the playback speed part-way through the clip, which distorts timing.'
           : `Backswing ${back.toFixed(2)} s, downswing ${down.toFixed(2)} s. Around 3 : 1 is the common target.`));
    if (!slow && ratio > 3.5) tips.push('Your backswing is slow compared with your downswing. Try a smoother, slightly quicker takeaway so the swing feels like one motion.');
    if (!slow && ratio && ratio < 2.5) tips.push('Your downswing starts in a hurry. Finish the backswing fully before you start down; counting "one, two, three, hit" helps.');
    if (!slow) M.push(metric(G.tempo, 'handSpeed', 'Peak hand speed', '~' + Math.round(h.smooth[peak] * TORSO_METRES * 2.237) + ' mph', 'info', 'Rough estimate in the camera plane, assuming a normal-speed video; slow-motion clips read low. Club head speed is several times higher.'));

    // rotation. The body tracker loses the far shoulder as you turn, so these read low; shown without a verdict.
    const LOW = ' This tracker tends to read turn lower than it really is.';
    const width = (a, b, i) => J[a].x[i] - J[b].x[i];
    const est = (a, b, i) => { const w0 = width(a, b, start); return w0 ? deg(Math.acos(clamp(width(a, b, i) / w0, -1, 1))) : 0; };
    const turnAt = (a, b, i) => view === 'face' ? est(a, b, i) : has3 ? turned(tr, a, b, start, i) : null;
    const shT = turnAt(LSH, RSH, top), hipT = turnAt(LHIP, RHIP, top);
    if (shT !== null) {
      M.push(metric(G.rot, 'shoulderTurn', 'Shoulder turn at top', Math.round(shT) + '°', 'info', 'How far your shoulders turned from setup. About 90° is a full turn.' + LOW));
      M.push(metric(G.rot, 'hipTurn', 'Hip turn at top', Math.round(hipT) + '°', 'info', 'How far your hips turned from setup. About 45° is typical.' + LOW));
      M.push(metric(G.rot, 'xFactor', 'Shoulder–hip separation', Math.round(shT - hipT) + '°', 'info', 'Shoulder turn minus hip turn at the top. More separation stores more coil.'));
      M.push(metric(G.rot, 'hipOpen', 'Hips open at impact', Math.round(turnAt(LHIP, RHIP, impact)) + '°', 'info', 'How far your hips have turned at impact compared with setup. Good players are 30° or more open.' + LOW));
    }

    // arms and wrists
    const arm = jointAngle(tr, lead.sh, lead.el, lead.wr, top);
    if (has3 || view === 'face') {
      M.push(metric(G.arms, 'leadArm', 'Lead arm at top', Math.round(arm) + '°', arm >= 150 ? 'good' : 'work', '180° is a straight arm.'));
      if (arm < 150) tips.push('Your lead arm bends at the top. Keep it comfortably extended to hold your swing width.');
    }
    if (has3) {
      if (tr.vis[trail.el][top] >= 0.7 && tr.vis[trail.wr][top] >= 0.7) {
        const tEl = angle3(tr, trail.sh, trail.el, trail.wr, top);
        M.push(metric(G.arms, 'trailElbow', 'Trail elbow at top', Math.round(tEl) + '°', tEl >= 70 && tEl <= 110 ? 'good' : 'work', 'Angle at the trail elbow. Around 90° keeps the club on plane.'));
        if (tEl < 70) tips.push('Your trail arm folds tightly at the top. Keep your hands further from your head for more width.');
      } else M.push(metric(G.arms, 'trailElbow', 'Trail elbow at top', 'Not visible', 'info', 'Your trail arm was hidden behind your body at the top from this angle.'));
      const lArmImp = angle3(tr, lead.sh, lead.el, lead.wr, impact);
      M.push(metric(G.arms, 'leadArmImpact', 'Lead arm at impact', Math.round(lArmImp) + '°', lArmImp >= 155 ? 'good' : 'work', 'A bent lead arm at impact ("chicken wing") costs speed and control.'));
      if (lArmImp < 155) tips.push('Your lead arm is bent at impact. Extend through the ball and let your body keep turning.');
      if (handSeen(tr, lead, top) && handSeen(tr, lead, impact)) {
        const wTop = wristBend(tr, lead, top), wSet = wristBend(tr, lead, start), wImp = wristBend(tr, lead, impact);
        M.push(metric(G.arms, 'wristTop', 'Lead wrist bend at top', Math.round(wTop) + '°', 'info', `Angle between forearm and hand. It was ${Math.round(wSet)}° at setup.` + ROUGH));
        M.push(metric(G.arms, 'wristImpact', 'Lead wrist bend at impact', Math.round(wImp) + '°', 'info', 'Angle between forearm and hand at impact.' + ROUGH));
        const w = frames(tr, 0.1), roll = Math.abs(forearmRoll(tr, lead, Math.max(start, impact - w), Math.min(finish, impact + w)));
        M.push(metric(G.arms, 'roll', 'Forearm roll through impact', Math.round(roll) + '°', 'info', 'Twist of the lead forearm from just before to just after impact (the release).' + ROUGH));
      } else {
        M.push(metric(G.arms, 'wristTop', 'Lead wrist', 'Not visible', 'info', 'Your lead hand was hidden or too small to read. A closer camera or the other angle helps.'));
      }
    }

    // posture and balance
    let sway = 0, lift = 0;
    const fx = i => tr.feetSeen ? tr.feet.x[i] : 0, fy = i => tr.feetSeen ? tr.feet.y[i] : 0; // feet as the fixed point, so camera shake cancels
    for (let i = start; i <= impact; i++) {
      sway = Math.max(sway, Math.abs((J[NOSE].x[i] - fx(i)) - (J[NOSE].x[start] - fx(start))) / U);
      lift = Math.max(lift, Math.abs((J[NOSE].y[i] - fy(i)) - (J[NOSE].y[start] - fy(start))) / U);
    }
    M.push(metric(G.post, 'headSide', 'Head side to side', Math.round(sway * 100) + '%', sway <= 0.15 ? 'good' : 'work', 'Largest sideways head movement before impact, as a share of torso length.'));
    M.push(metric(G.post, 'headUp', 'Head up and down', Math.round(lift * 100) + '%', lift <= 0.12 ? 'good' : 'work', 'Largest rise or dip of the head before impact, as a share of torso length.'));
    if (sway > 0.15) tips.push('Your head drifts sideways during the swing. Turn around your spine instead of sliding; feel your weight stay inside your trail foot.');
    if (lift > 0.12) tips.push('Your head rises or dips before impact. Keep your chest height steady through the ball.');
    if (view === 'face') {
      const hipSway = Math.abs((tr.hip.x[top] - fx(top)) - (tr.hip.x[start] - fx(start))) / U;
      M.push(metric(G.post, 'hipSway', 'Hip slide in backswing', Math.round(hipSway * 100) + '%', hipSway <= 0.12 ? 'good' : 'work', 'Sideways hip movement from setup to the top, as a share of torso length.'));
      if (hipSway > 0.12) tips.push('Your hips slide away from the target in the backswing. Turn your trail hip back instead of sideways.');
    } else {
      const spine = i => deg(Math.atan2(Math.abs(tr.sh.x[i] - tr.hip.x[i]), Math.abs(tr.hip.y[i] - tr.sh.y[i])));
      const a0 = spine(start), a1 = spine(impact), ch = Math.abs(a1 - a0);
      M.push(metric(G.post, 'spine', 'Spine tilt at setup', Math.round(a0) + '°', 'info', 'Forward bend of your torso from vertical.'));
      M.push(metric(G.post, 'posture', 'Posture change at impact', Math.round(ch) + '°', ch <= 8 ? 'good' : 'work', 'How much your forward bend changed between setup and impact.'));
      if (ch > 8) tips.push(a1 < a0 ? 'You stand up through impact. Keep your chest over the ball and let your hips turn instead of moving toward it.' : 'You bend over more at impact than at setup. Hold your setup posture through the strike.');
    }
    const kSet = jointAngle(tr, lead.hip, lead.kn, lead.an, start), kImp = jointAngle(tr, lead.hip, lead.kn, lead.an, impact);
    M.push(metric(G.post, 'knee', 'Lead knee at setup', Math.round(kSet) + '°', kSet >= 140 && kSet <= 170 ? 'good' : 'work', `180° is a straight leg; a light flex of 150–165° is typical. At impact it was ${Math.round(kImp)}°.`));
    if (kSet > 170) tips.push('Your legs are nearly straight at setup. Add a little knee flex for an athletic base.');
    if (!tips.length) tips.push('The measured positions are all inside the target ranges. Film from the other angle to check the rest of the swing.');

    return { hand: h, swings: [{ name: 'Swing', phases: { start, top, impact, finish }, metrics: M, tips }] };
  }

  /* ---------- Pickleball ---------- */
  function analyzePickle(tr, hand, seenFrames) {
    // The paddle hand is the one that moves the most, whatever was chosen on the page.
    const energy = hs => { let e = 0; for (let i = 0; i < hs.smooth.length; i++) e += hs.smooth[i] * hs.smooth[i]; return e; };
    const hR = handSeries(tr, 'pickleball', 'right', 0.07), hL = handSeries(tr, 'pickleball', 'left', 0.07);
    hand = energy(hL) > 1.3 * energy(hR) ? 'left' : energy(hR) > 1.3 * energy(hL) ? 'right' : hand;
    const h = hand === 'left' ? hL : hR, T = tr.T, last = T - 1, J = tr.joints, U = tr.torso, has3 = !!tr.w;
    const sep = frames(tr, 0.7), peaks = [];
    for (let i = 1; i < last; i++) {
      if (h.smooth[i] < 1.8 || h.smooth[i] < h.smooth[i - 1] || h.smooth[i] < h.smooth[i + 1]) continue;
      const prev = peaks[peaks.length - 1];
      if (prev !== undefined && i - prev < sep) { if (h.smooth[i] > h.smooth[prev]) peaks[peaks.length - 1] = i; }
      else peaks.push(i);
    }
    const none = { swings: [], hand: h, handUsed: hand, reason: 'No strokes found. Make sure your whole body and your hitting arm stay in view.' };
    if (!peaks.length) return none;
    const A = ARM[hand === 'left' ? 'left' : 'right'], dom = A.wr;
    const swings = peaks.map(c => {
      const lim = 0.25 * h.smooth[c];
      let s = c, f = c;
      const sFloor = Math.max(0, c - frames(tr, 0.7)), fCap = Math.min(last, c + frames(tr, 0.8));
      // stop at a clear slowdown, or at a dip in speed (the turn between backswing, hit and recovery)
      const dip = i => h.smooth[i] < 0.5 * h.smooth[c] && h.smooth[i] <= h.smooth[i - 1] && h.smooth[i] <= h.smooth[i + 1];
      while (s > sFloor && h.smooth[s] > lim && !(s > 0 && s < c && dip(s))) s--;
      while (f < fCap && h.smooth[f] > lim && !(f < last && f > c && dip(f))) f++;
      const height = (tr.hip.y[c] - J[dom].y[c]) / U;
      const v = h.smooth[c];
      let size = 0;
      for (let i = s + 1; i <= f; i++) size += Math.hypot(h.x[i] - h.x[i - 1], h.y[i] - h.y[i - 1]) / U;
      let lost = 0; for (let i = s; i <= f; i++) if (seenFrames && !seenFrames[i]) lost++;
      if (s === 0 || f === last) return null;                              // cut off by the start or end of the clip
      if (v < 2.2 || size < 0.45 || lost > 0.2 * (f - s + 1)) return null;  // a small move, or the body was lost: not a stroke
      const type = height > 1.25 ? 'Overhead' : v < 4.5 ? 'Dink or soft shot' : size < 1.6 ? 'Volley or punch' : 'Drive';
      const sx = J[RSH].x[s] - J[LSH].x[s], sy = J[RSH].y[s] - J[LSH].y[s], sw = Math.hypot(sx, sy);
      let side = '';
      if (sw > 0.35 * U && type !== 'Overhead') {
        const proj = ((J[dom].x[s] - tr.sh.x[s]) * sx + (J[dom].y[s] - tr.sh.y[s]) * sy) / sw;
        side = (hand === 'left' ? -proj : proj) > 0 ? 'forehand' : 'backhand';
      }
      const knee = Math.min(jointAngle(tr, LHIP, LKN, LAN, c), jointAngle(tr, RHIP, RKN, RAN, c));
      let head = 0;
      for (let i = s; i <= f; i++) head = Math.max(head, Math.hypot((J[NOSE].x[i] - tr.hip.x[i]) - (J[NOSE].x[s] - tr.hip.x[s]), (J[NOSE].y[i] - tr.hip.y[i]) - (J[NOSE].y[s] - tr.hip.y[s])) / U);
      if (head > 1.2) return null;                                          // the tracking jumped
      const zone = height < 0 ? 'Below hip' : height < 0.5 ? 'Waist' : height < 1 ? 'Chest' : 'Above shoulder';
      const soft = type.startsWith('Dink') || type.startsWith('Volley');
      const M = [], tips = [];
      M.push(metric(G.shot, 'type', 'Likely stroke', type + (side ? ', ' + side : ''), 'info', 'Guessed from hand speed, swing size and contact height.'));
      M.push(metric(G.shot, 'contact', 'Contact height', zone, 'info', 'Where your hand was when it moved fastest.'));
      M.push(metric(G.shot, 'swingLen', 'Swing size', size.toFixed(1) + '×', soft ? (size <= 1.8 ? 'good' : 'work') : 'info', 'Hand travel during the stroke, in torso lengths.' + (soft ? ' Soft shots work best under about 1.8.' : '')));
      M.push(metric(G.shot, 'handSpeed', 'Peak hand speed', '~' + Math.round(v * TORSO_METRES * 2.237) + ' mph', 'info', 'Rough estimate in the camera plane.'));
      if (soft && size > 1.8) tips.push('Your swing is big for a soft shot. Shorten the backswing and push the ball from the shoulder with a quiet wrist.');
      if (has3) {
        const rot = turned(tr, LSH, RSH, s, f);
        M.push(metric(G.rot, 'shoulderRot', 'Shoulder rotation', Math.round(rot) + '°', soft ? 'info' : (rot >= 25 ? 'good' : 'work'), 'How far your shoulders turned during the stroke.' + (soft ? '' : ' Drives and overheads get their power from this turn.')));
        if (!soft && rot < 25) tips.push('This is an arm-only swing. Turn your shoulders back early and rotate through the ball for easier power.');
        const elbow = angle3(tr, A.sh, A.el, A.wr, c);
        M.push(metric(G.arms, 'elbow', 'Elbow at contact', Math.round(elbow) + '°', type === 'Overhead' ? (elbow >= 150 ? 'good' : 'work') : 'info', '180° is a straight arm.' + (type === 'Overhead' ? ' Reach up to hit overheads at full stretch.' : '')));
        if (type === 'Overhead' && elbow < 150) tips.push('Your arm is bent at contact on the overhead. Hit it at full reach, slightly in front of you.');
        if (handSeen(tr, A, c)) {
          let lo = 1e9, hi = -1e9;
          for (let i = s; i <= f; i++) { const b = wristBend(tr, A, i); lo = Math.min(lo, b); hi = Math.max(hi, b); }
          const move = hi - lo, roll = Math.abs(forearmRoll(tr, A, s, f));
          M.push(metric(G.arms, 'wrist', 'Wrist bend at contact', Math.round(wristBend(tr, A, c)) + '°', 'info', 'Angle between forearm and hand. 0° is a straight wrist.' + ROUGH));
          M.push(metric(G.arms, 'wristMove', 'Wrist movement', Math.round(move) + '°', soft ? (move <= 25 ? 'good' : 'work') : 'info', 'How much the wrist angle changed during the stroke.' + (soft ? ' Soft shots want a quiet wrist.' : '') + ROUGH));
          M.push(metric(G.arms, 'roll', 'Forearm roll', Math.round(roll) + '°', soft ? (roll <= 40 ? 'good' : 'work') : 'info', 'Twist of the forearm during the stroke (pronation or supination). Topspin drives and overheads use a lot; dinks use little.' + ROUGH));
          if (soft && (move > 25 || roll > 40)) tips.push('Your wrist and forearm are busy on this soft shot. Lock the wrist and lift from the shoulder so the paddle face stays steady.');
        } else {
          M.push(metric(G.arms, 'wrist', 'Wrist', 'Not visible', 'info', 'Your hitting hand was hidden or too small to read in this stroke.'));
        }
      }
      M.push(metric(G.post, 'knee', 'Knee bend', Math.round(knee) + '°', height < 0.4 ? (knee <= 150 ? 'good' : 'work') : 'info', '180° is a straight leg. Low balls need bent knees.'));
      M.push(metric(G.post, 'head', 'Head steadiness', Math.round(head * 100) + '%', head <= 0.2 ? 'good' : 'work', 'Head movement relative to your hips during the stroke.'));
      if (height < 0.4 && knee > 150) tips.push('You reach down for this ball with straight legs. Bend your knees to get under it and keep your back upright.');
      if (head > 0.2) tips.push('Your head moves a lot during the stroke. Keep your eyes level and watch the ball onto the paddle.');
      if (!tips.length) tips.push('This stroke is inside the target ranges for the things measured.');
      return { name: `${type.split(' ')[0]}${side ? ' ' + side : ''}`, phases: { start: s, impact: c, finish: f }, metrics: M, tips };
    }).filter(Boolean);
    swings.forEach((sw, n) => { sw.name = `${n + 1}. ${sw.name}`; });
    if (!swings.length) return none;
    return { hand: h, handUsed: hand, swings };
  }

  function analyze(input) {
    const { frames: fr, times, width, height, sport, hand, view, world, slowmo } = input;
    if (!fr || fr.length < 8) return { error: 'The clip is too short to analyse.' };
    const tr = buildTrack(fr, times, width, height, world);
    if (tr.coverage < 0.4) return { error: 'Your body was visible in fewer than half of the frames. Film with your whole body in view, from head to feet.' };
    const r = sport === 'golf' ? analyzeGolf(tr, hand, view, slowmo) : analyzePickle(tr, hand, fr.map(Boolean));
    return { track: tr, hand: r.hand, swings: r.swings, reason: r.reason, handUsed: r.handUsed, angles: tr.w ? jointSeries(tr) : null };
  }

  /* ---------- Synthetic clips: used for the example on the page and for tests ---------- */
  function blankFrame() { const f = []; for (let i = 0; i < 33; i++) f.push({ x: 0.5, y: 0.5, visibility: 0 }); return f; }
  const ease = u => u * u * (3 - 2 * u);
  // Collects 3D points in "torso units" around the hips, then writes both picture and world frames.
  function rig(W, H, U, cx, hipY) {
    const pts = {};
    return {
      set(j, x, y, z) { pts[j] = [x, y, z || 0]; },
      get: j => pts[j],
      hand(s, bendDeg, rollDeg) { // hand points from forearm direction, wrist bend and roll
        const wr = pts[s.wr], d = unit(sub(wr, pts[s.el])), b = bendDeg * Math.PI / 180, r = rollDeg * Math.PI / 180;
        let side = unit(perp([0, 0, 1], d)); if (len(perp([0, 0, 1], d)) < 1e-6) side = [1, 0, 0];
        const up = cross(d, side);
        const dir = [0, 1, 2].map(k => d[k] * Math.cos(b) + up[k] * Math.sin(b));
        const lat = [0, 1, 2].map(k => side[k] * Math.cos(r) + cross(dir, side)[k] * Math.sin(r));
        const at = (a, l) => [0, 1, 2].map(k => wr[k] + dir[k] * a + lat[k] * l);
        pts[s.index] = at(0.18, 0.06); pts[s.pinky] = at(0.16, -0.06); pts[s.thumb] = at(0.1, 0.09);
      },
      out() {
        const f = blankFrame(), w = blankFrame();
        for (const j in pts) {
          const p = pts[j];
          f[j] = { x: (cx + p[0] * U) / W, y: (hipY + p[1] * U) / H, visibility: 0.95 };
          w[j] = { x: p[0] * TORSO_METRES, y: p[1] * TORSO_METRES, z: p[2] * TORSO_METRES, visibility: 0.95 };
        }
        return [f, w];
      }
    };
  }

  function synthGolf(opts) {
    const o = Object.assign({ fps: 60, back: 0.9, down: 0.3, sway: 0.04, turn: 88, hipTurn: 42 }, opts);
    const W = 720, H = 1280, U = 220, R = 1.05, fr = [], world = [], times = [];
    const t0 = 0.5, t1 = t0 + o.back, t2 = t1 + o.down, t3 = t2 + 0.5, end = t3 + 0.4, rad = Math.PI / 180;
    for (let i = 0; i <= Math.round(end * o.fps); i++) {
      const t = i / o.fps; let th, turn, k, open = 0;
      if (t < t0) { th = 0; k = 0; turn = 0; }
      else if (t < t1) { k = ease((t - t0) / o.back); th = 150 * k; turn = k; }
      else if (t < t2) { const u = (t - t1) / o.down; k = 1 - u * u; th = 150 * k; turn = k; open = u; }
      else if (t < t3) { const u = (t - t2) / 0.5; k = 0; th = -160 * (1 - (1 - u) * (1 - u)); turn = -(1 - (1 - u) * (1 - u)) * 0.95; open = 1; }
      else { th = -160; turn = -0.95; k = 0; open = 1; }
      const g = rig(W, H, U, 360, 700), a = th * rad;
      const shA = turn * o.turn * rad, hipA = (t < t2 ? turn * o.hipTurn - open * 35 * (1 - turn) : -35 + turn * 50) * rad;
      g.set(LSH, 0.42 * Math.cos(shA), -1, 0.42 * Math.sin(shA)); g.set(RSH, -0.42 * Math.cos(shA), -1, -0.42 * Math.sin(shA));
      g.set(LHIP, 0.3 * Math.cos(hipA), 0, 0.3 * Math.sin(hipA)); g.set(RHIP, -0.3 * Math.cos(hipA), 0, -0.3 * Math.sin(hipA));
      const nx = -o.sway * Math.max(0, k);
      g.set(NOSE, nx, -1.45, -0.18); g.set(LEAR, nx + 0.15, -1.47, 0); g.set(REAR, nx - 0.15, -1.47, 0);
      g.set(LKN, 0.36, 0.78, -0.12); g.set(RKN, -0.36, 0.78, -0.12); g.set(LAN, 0.32, 1.57, 0); g.set(RAN, -0.32, 1.57, 0);
      g.set(29, 0.32, 1.7, 0.08); g.set(30, -0.32, 1.7, 0.08); g.set(31, 0.4, 1.72, -0.42); g.set(32, -0.4, 1.72, -0.42);
      const hx = -R * Math.sin(a), hy = -0.55 + R * Math.cos(a) * 0.9;
      g.set(LWR, hx + 0.03, hy, -0.5); g.set(RWR, hx - 0.03, hy, -0.5);
      const ls = g.get(LSH), rs = g.get(RSH), lw = g.get(LWR), rw = g.get(RWR);
      g.set(LEL, (ls[0] + lw[0]) / 2, (ls[1] + lw[1]) / 2, (ls[2] + lw[2]) / 2);
      g.set(REL, (rs[0] + rw[0]) / 2 - 0.3 * Math.abs(turn), (rs[1] + rw[1]) / 2 + 0.25 * Math.abs(turn), (rs[2] + rw[2]) / 2 + 0.1);
      const roll = t < t2 ? 50 * k : -90 * Math.min(1, (t - t2) / 0.25);
      g.hand(ARM.left, 10 + 35 * k, roll); g.hand(ARM.right, 15 + 40 * k, roll);
      const [f, w] = g.out(); fr.push(f); world.push(w); times.push(t);
    }
    return { frames: fr, world, times, width: W, height: H };
  }

  function synthPickle(opts) {
    const o = Object.assign({ fps: 60 }, opts);
    const W = 1280, H = 720, U = 130, fr = [], world = [], times = [];
    const rest = [0.45, -0.1];
    const strokes = [
      { at: 0.8, back: [0.95, -0.2], fin: [-0.7, -1.0], dur: 0.22, bend: 0.3, turn: 55, roll: 80, flick: 20 },  // drive
      { at: 2.4, back: [0.6, 0.35], fin: [0.3, -0.05], dur: 0.3, bend: 0.9, turn: 5, roll: 70, flick: 35 },     // dink, wristy
      { at: 4.0, back: [0.6, -1.9], fin: [-0.2, -0.9], dur: 0.15, bend: 0.2, turn: 40, roll: 110, flick: 30 }   // overhead
    ];
    const lerp = (p, q, u) => [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u];
    for (let i = 0; i <= Math.round(5.2 * o.fps); i++) {
      const t = i / o.fps; let p = rest, bend = 0.3, turn = 0, roll = 0, flick = 0;
      for (const s of strokes) {
        const a = s.at - 0.35, b = s.at, c = s.at + s.dur, d = c + 0.4;
        if (t >= a && t < b) { const u = ease((t - a) / 0.35); p = lerp(rest, s.back, u); bend = 0.3 + (s.bend - 0.3) * u; turn = s.turn * 0.5 * u; }
        else if (t >= b && t < c) { const u = ease((t - b) / s.dur); p = lerp(s.back, s.fin, u); bend = s.bend; turn = s.turn * (0.5 - u); roll = s.roll * u; flick = s.flick * u; }
        else if (t >= c && t < d) { const u = ease((t - c) / 0.4); p = lerp(s.fin, rest, u); bend = s.bend + (0.3 - s.bend) * u; turn = -s.turn * 0.5 * (1 - u); roll = s.roll * (1 - u); flick = s.flick * (1 - u); }
      }
      const hy = (bend - 0.3) * 0.25, g = rig(W, H, U, 640, 380), ta = turn * Math.PI / 180;
      // player seen from behind: right shoulder on the right of the picture
      g.set(RSH, 0.42 * Math.cos(ta), hy - 1, 0.42 * Math.sin(ta)); g.set(LSH, -0.42 * Math.cos(ta), hy - 1, -0.42 * Math.sin(ta));
      g.set(RHIP, 0.3, hy, 0); g.set(LHIP, -0.3, hy, 0);
      g.set(NOSE, 0, hy - 1.45, 0.18); g.set(REAR, 0.15, hy - 1.47, 0); g.set(LEAR, -0.15, hy - 1.47, 0);
      const drop = 0.85 * (1 - bend * 0.3);
      g.set(RKN, 0.32 + bend * 0.25, hy + drop, 0.25 * bend); g.set(LKN, -0.32 - bend * 0.25, hy + drop, 0.25 * bend);
      g.set(RAN, 0.36, hy + drop * 2, 0); g.set(LAN, -0.36, hy + drop * 2, 0);
      g.set(30, 0.36, hy + drop * 2 + 0.13, -0.08); g.set(29, -0.36, hy + drop * 2 + 0.13, -0.08); g.set(32, 0.42, hy + drop * 2 + 0.15, 0.42); g.set(31, -0.42, hy + drop * 2 + 0.15, 0.42);
      g.set(RWR, p[0], hy + p[1], 0.3); g.set(REL, (0.42 + p[0]) / 2 + 0.1, (hy - 1 + hy + p[1]) / 2 + 0.12, 0.2);
      g.set(LWR, -0.5, hy - 0.2, 0.3); g.set(LEL, -0.55, hy - 0.6, 0.1);
      g.hand(ARM.right, 15 + flick, roll); g.hand(ARM.left, 10, 0);
      const [f, w] = g.out(); fr.push(f); world.push(w); times.push(t);
    }
    return { frames: fr, world, times, width: W, height: H };
  }

  const api = { analyze, synthGolf, synthPickle, _jointSeries: jointSeries, _forearmRoll: forearmRoll, _buildTrack: buildTrack, ARM };
  root.SwingLab = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
