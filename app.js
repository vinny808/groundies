/* Page logic: reads the chosen video frame by frame, runs body tracking (MediaPipe Pose,
   loaded from this page's own mp/ folder), hands the landmarks to SwingLab.analyze and
   draws the result. With no video chosen it shows a synthetic example swing. */
(function () {
  const $ = id => document.getElementById(id);
  const vid = $('vid'), cv = $('overlay'), ctx = cv.getContext('2d'), stage = $('stage');
  const COLORS = { back: '#d7e23a', down: '#ff7a59', follow: '#ffffff' };
  const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];
  const MAX_SECONDS = 60, MAX_SAMPLES = 360, PICKLE_FPS = 30, PICKLE_SECONDS = 20;

  const st = { yaw: 0.38 + Math.PI, pitch: -0.06, three: false, joint: 'twist', mode: 'example', input: null, result: null, swing: 0, t: 0, playing: false, rate: 0.5, busy: false, cancel: false, lastTick: 0, look: 'wireframe', ann: [], exporting: false };
  let pose = null, onPose = null, fig = null, figTried = false;
  const teachCv = $('teach'), teachCtx = teachCv.getContext('2d');

  const pick = name => document.querySelector(`input[name="${name}"]:checked`).value;
  function say(text) { const m = $('msg'); m.textContent = text || ''; m.hidden = !text; }

  /* ---------- analysis and results ---------- */
  function exampleInput() {
    return pick('sport') === 'golf'
      ? SwingLab.synthGolf({ back: 0.72, down: 0.3, turn: 70, sway: 0.21 })
      : SwingLab.synthPickle();
  }
  function run() {
    const sport = pick('sport');
    $('viewField').hidden = $('slowRow').hidden = sport !== 'golf'; $('startRow').hidden = sport === 'golf';
    updateNotes();
    if (st.mode === 'example') st.input = exampleInput();
    const res = SwingLab.analyze(Object.assign({}, st.input, { sport, hand: pick('hand'), view: pick('view'), slowmo: $('slowmo').checked }));
    if (res.track && window.CourtPlace) res.track.place = CourtPlace.placeTrack(res.track, st.input && st.input.court);
    if (res.track && st.input && (st.input.paddleLeft || st.input.paddleRight || st.input.paddle)) {
      const left = st.input.paddleLeft, right = st.input.paddleRight;
      // Keep the paddle on the hand that analysis chose. The other hand often holds a ball,
      // and a cue found there does not follow the paddle.
      if (left && right) res.track.paddle = res.handUsed === 'left' ? left : right;
      else res.track.paddle = st.input.paddle;
    }
    else if (res.track && sport !== 'golf' && window.PaddleTrack && st.mode === 'example') {
      res.track.paddle = PaddleTrack.synthFromTrack(res.track, (res.handUsed || pick('hand')) === 'left' ? 0 : 1);
    }
    st.result = res; st.swing = 0;
    if (res.error) { say(res.error); renderEmpty(); return; }
    say(res.swings.length ? '' : res.reason);
    if (res.handUsed && st.mode === 'video') $(res.handUsed === 'left' ? 'handLeft' : 'handRight').checked = true; // show the hand that was found
    sizeStage(st.input.width, st.input.height); sizeFigure();
    renderSwing();
    seek(res.swings.length ? res.track.times[res.swings[0].phases.start] : 0);
  }
  function renderEmpty() { $('secAngles').hidden = true; $('metrics').replaceChildren(); $('tips').replaceChildren(); $('phases').replaceChildren(); $('swingList').hidden = true; $('secMetrics').hidden = $('secTips').hidden = true; }

  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function renderSwing() {
    const res = st.result, sw = res.swings[st.swing], golf = pick('sport') === 'golf';
    const list = $('swingList'); list.replaceChildren(); list.hidden = res.swings.length < 2;
    res.swings.forEach((s, i) => {
      const b = el('button', '', s.name); b.type = 'button'; b.setAttribute('aria-pressed', i === st.swing);
      b.onclick = () => { st.swing = i; renderSwing(); seek(res.track.times[s.phases.start]); };
      list.append(b);
    });
    $('legend').replaceChildren(...(golf
      ? [['back', 'Backswing'], ['down', 'Downswing'], ['follow', 'Follow-through'], ['head', 'Head height at setup']]
      : [['down', 'Swing to contact'], ['follow', 'Follow-through']]).map(([k, label]) => {
        const li = el('li'), i = el('i'); i.style.background = COLORS[k] || '#6fe3ff'; if (k === 'follow') i.style.outline = '1px solid var(--line)';
        li.append(i, label); return li;
      }));
    if (!sw) { renderEmpty(); return; }
    $('secMetrics').hidden = $('secTips').hidden = false;
    const names = golf ? { start: 'Setup', top: 'Top', impact: 'Impact', finish: 'Finish' } : { start: 'Start', impact: 'Contact', finish: 'Finish' };
    $('phases').replaceChildren(...Object.keys(names).map(k => {
      const b = el('button', '', names[k]); b.type = 'button';
      b.onclick = () => { pause(); seek(res.track.times[sw.phases[k]]); };
      return b;
    }));
    $('metricsTitle').textContent = res.swings.length > 1 ? 'Measurements for stroke ' + (st.swing + 1) : 'Measurements';
    const groups = new Map();
    for (const m of sw.metrics) {
      if (!groups.has(m.group)) { const box = el('div'), grid = el('div', 'grid'); box.append(el('h3', '', m.group), grid); groups.set(m.group, { box, grid }); }
      const d = el('div', 'm ' + m.status);
      d.append(el('span', 'k', m.label), el('span', 'v', m.display));
      if (m.status !== 'info') d.append(el('span', 's', m.status === 'good' ? 'On target' : 'Work on this'));
      d.append(el('span', 'n', m.note));
      groups.get(m.group).grid.append(d);
    }
    $('metrics').replaceChildren(...[...groups.values()].map(g => g.box));
    $('tips').replaceChildren(...sw.tips.map(t => el('li', '', t)));
    renderAngles(); loadTrail();
  }

  /* ---------- joint movements: table, chart ---------- */
  let nowCells = [], lastNow = -1;
  const fmt = v => (v === undefined || isNaN(v)) ? '–' : Math.round(v) + '°';
  const phaseNames = () => pick('sport') === 'golf' ? { start: 'Setup', top: 'Top', impact: 'Impact', finish: 'Finish' } : { start: 'Start', impact: 'Contact', finish: 'Finish' };
  function renderAngles() {
    const res = st.result, sw = res.swings[st.swing], list = res.angles;
    $('secAngles').hidden = !list || !sw; if (!list || !sw) return;
    const names = phaseNames(), cols = Object.keys(names).slice(0, 3);
    const head = el('tr'); head.append(el('th', '', 'Movement'), el('th', '', 'Now'), ...cols.map(c => el('th', '', names[c])));
    $('angles').tHead.replaceChildren(head);
    const body = $('angles').tBodies[0]; body.replaceChildren(); nowCells = []; let group = '';
    if (!list.some(s => s.key === st.joint)) st.joint = list[0].key;
    for (const s of list) {
      if (s.group !== group) { group = s.group; const g = el('tr', 'group'), th = el('th', '', group); th.colSpan = cols.length + 2; g.append(th); body.append(g); }
      const r = el('tr', 'jr'); r.dataset.key = s.key; r.tabIndex = 0;
      const now = el('td', 'now', '–');
      r.append(el('td', s.rough ? 'rough' : '', (s.rough ? '≈ ' : '') + s.label), now, ...cols.map(c => el('td', '', fmt(s.values[sw.phases[c]]))));
      r.onclick = () => selectJoint(s.key);
      r.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectJoint(s.key); } };
      body.append(r); nowCells.push([now, s.values]);
    }
    lastNow = -1; selectJoint(st.joint);
  }
  function selectJoint(key) {
    st.joint = key;
    const s = st.result.angles.find(a => a.key === key);
    $('angles').querySelectorAll('tr.jr').forEach(r => r.classList.toggle('sel', r.dataset.key === key));
    $('jointName').textContent = s.group + ': ' + s.label.replace(/^≈ /, '');
    if (fig) fig.highlight(key);
    lastNow = -1; draw();
  }
  function updateNow(i) {
    if (i === lastNow || !st.result || !st.result.angles) return;
    lastNow = i; for (const [cell, v] of nowCells) cell.textContent = fmt(v[i]);
    drawChart();
  }
  function drawChart() {
    const c = $('jointChart'), res = st.result, sw = res.swings[st.swing], s = res.angles.find(a => a.key === st.joint);
    const Wc = c.clientWidth, Hc = c.clientHeight; if (!sw || !s || !Wc) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(Wc * dpr)) { c.width = Math.round(Wc * dpr); c.height = Math.round(Hc * dpr); }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, Wc, Hc);
    const css = getComputedStyle(document.documentElement), col = n => css.getPropertyValue(n).trim();
    const tr = res.track, ph = sw.phases, pad = Math.max(2, Math.round((ph.finish - ph.start) * 0.12)), i0 = Math.max(0, ph.start - pad), i1 = Math.min(tr.T - 1, ph.finish + pad);
    let lo = Infinity, hi = -Infinity;
    for (let i = i0; i <= i1; i++) { const v = s.values[i]; if (!isNaN(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    g.font = '12px "Public Sans", sans-serif'; g.fillStyle = col('--muted');
    if (lo === Infinity) { g.fillText('This joint was not visible during the swing.', 12, Hc / 2); return; }
    if (hi - lo < 10) { const m = (hi + lo) / 2; lo = m - 5; hi = m + 5; }
    const L = 42, R = 12, Tp = 20, B = 12, t0 = tr.times[i0], t1 = tr.times[i1] > t0 ? tr.times[i1] : t0 + 1;
    const X = t => L + (t - t0) / (t1 - t0) * (Wc - L - R), Yv = v => Tp + (hi - v) / (hi - lo) * (Hc - Tp - B);
    g.textAlign = 'right'; g.textBaseline = 'middle'; g.strokeStyle = col('--line'); g.lineWidth = 1;
    for (const v of (lo < 0 && hi > 0 ? [hi, 0, lo] : [hi, lo])) {
      if (v === 0 && (Yv(0) - Yv(hi) < 14 || Yv(lo) - Yv(0) < 14)) continue;
      g.fillText(Math.round(v) + '°', L - 6, Yv(v)); g.beginPath(); g.moveTo(L, Yv(v)); g.lineTo(Wc - R, Yv(v)); g.stroke();
    }
    const names = phaseNames(); g.textBaseline = 'top';
    for (const k of Object.keys(names)) {
      const x = X(tr.times[ph[k]]); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, Tp - 4); g.lineTo(x, Hc - B); g.stroke(); g.setLineDash([]);
      g.textAlign = x < L + 24 ? 'left' : x > Wc - R - 24 ? 'right' : 'center'; g.fillText(names[k], x, 3);
    }
    g.strokeStyle = col('--pine'); g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); let pen = false;
    for (let i = i0; i <= i1; i++) { const v = s.values[i]; if (isNaN(v)) { pen = false; continue; } const x = X(tr.times[i]), y = Yv(v); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }
    g.stroke();
    const t = Math.max(t0, Math.min(t1, st.t)), k = sampleAt(tr, t).i, v = s.values[k];
    g.strokeStyle = col('--work'); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(t), Tp - 4); g.lineTo(X(t), Hc - B); g.stroke();
    if (!isNaN(v)) { g.fillStyle = col('--work'); g.beginPath(); g.arc(X(t), Yv(v), 4, 0, 7); g.fill(); }
  }

  /* ---------- 3D mannequin (three.js), with the flat figure as a fallback ---------- */
  function getFigure() {
    const canvas = $('three');
    if (!figTried) {
      if (stage.clientWidth < 2 || stage.clientHeight < 2) return null;
      figTried = true;
      const fresh = document.createElement('canvas');
      fresh.id = 'three';
      canvas.replaceWith(fresh);
      try { fig = window.Figure ? Figure.create(fresh) : null; } catch (e) { fig = null; }
      if (fig) { loadTrail(); if (st.result && st.result.angles) fig.highlight(st.joint); }
    }
    return fig;
  }
  const RGB = { back: [0.84, 0.89, 0.23], down: [1, 0.48, 0.35], follow: [1, 1, 1] };
  function loadTrail() {
    const res = st.result; if (!fig || !res || !res.hand || !res.hand.w) return;
    const sw = res.swings[st.swing]; if (!sw) { fig.setTrail([], [], res.track.feetY); return; }
    const ph = sw.phases, h = res.hand.w, top = ph.top === undefined ? ph.start : ph.top, pts = [], cols = [];
    for (let q = ph.start; q <= ph.finish; q++) { pts.push([h.x[q], h.y[q], h.z[q]]); cols.push(q < top ? RGB.back : q < ph.impact ? RGB.down : RGB.follow); }
    fig.setTrail(pts, cols, res.track.feetY);
  }
  function sizeFigure() {
    if (!(fig && st.three)) return;
    const w = Math.max(2, stage.clientWidth), h = Math.max(2, stage.clientHeight);
    fig.resize(w, h);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    teachCv.width = Math.round(w * dpr); teachCv.height = Math.round(h * dpr);
    teachCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function drawTeach() {
    if (!st.three || !window.TeachOverlay) { teachCtx.clearRect(0, 0, teachCv.width, teachCv.height); return; }
    const w = stage.clientWidth, h = stage.clientHeight;
    TeachOverlay.draw(teachCtx, w, h, st.ann, fig && fig.anchors ? fig.anchors() : null);
  }
  function renderAnnList() {
    const list = $('annList'); if (!list) return;
    list.replaceChildren(...st.ann.map((item, i) => {
      const li = el('li');
      const label = item.type === 'headline' ? 'Headline: ' + item.text
        : item.type === 'caption' ? 'Caption: ' + item.text
        : item.type === 'label' ? 'Label: ' + item.text
        : item.type === 'highlight' ? 'Highlight: ' + item.target
        : 'Net guide line';
      const b = el('button', '', 'Remove'); b.type = 'button';
      b.onclick = () => { st.ann.splice(i, 1); renderAnnList(); draw(); };
      li.append(el('span', '', label), b); return li;
    }));
  }
  function updateNotes() {
    const pickle = pick('sport') !== 'golf', on = st.three && fig && pickle;
    const note = $('paddleNote'), court = $('courtNote');
    if (!on) { note.hidden = true; if (court) court.hidden = true; return; }
    const tr = st.result && st.result.track, i = tr ? sampleAt(tr, st.t).i : 0;
    const measured = !!(tr && tr.paddle && tr.paddle.found && tr.paddle.found[i] && !tr.paddle.example);
    note.hidden = false;
    note.textContent = measured
      ? 'Paddle measured from the video. The shaft follows the paddle in this frame, and the face uses the seen width plus the hand.'
      : (tr && tr.paddle && tr.paddle.example)
        ? 'Example paddle, seated in the hand and lined up with the forearm. This is not a measurement from a video.'
        : 'Paddle estimated from the hand and forearm. The face was not clear enough to measure in this frame.';
    if (court) {
      court.hidden = false;
      const src = tr && tr.place && tr.place.source;
      court.textContent = src === 'court' || src === 'court-feet'
        ? 'Court lines were visible, and the player is placed from the feet against those lines.'
        : 'Court lines were not clear enough to measure, so the player is placed from the feet in the video.';
    }
  }

  /* ---------- drawing ---------- */
  function sizeStage(W, H) {
    const k = Math.min(1, 960 / Math.max(W, H));
    cv.width = Math.round(W * k); cv.height = Math.round(H * k);
    stage.style.aspectRatio = W + ' / ' + H;
    stage.style.maxWidth = Math.round(540 * W / H) + 'px';
    stage.dataset.aspect = W + ' / ' + H;
    stage.dataset.maxw = String(Math.round(540 * W / H));
  }
  function sampleAt(tr, t) {
    const T = tr.times; let lo = 0, hi = T.length - 1;
    if (t <= T[0]) return { i: 0, u: 0 };
    if (t >= T[hi]) return { i: hi, u: 0 };
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
    return { i: lo, u: (t - T[lo]) / (T[hi] - T[lo] || 1) };
  }
  /* 3D figure: world landmarks turned by the chosen angle and drawn far-to-near. */
  const LIMBS = [[11, 13, .075], [13, 15, .06], [12, 14, .075], [14, 16, .06], [23, 25, .11], [25, 27, .085], [24, 26, .11], [26, 28, .085]];
  const HANDS = [[15, 17, 19], [16, 18, 20]];
  function draw3d(res) {
    const tr = res.track, w = tr.w, { i, u } = sampleAt(tr, st.t), j2 = Math.min(i + 1, tr.T - 1);
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const scale = Math.min(cv.height / 2.3, cv.width / 1.7), ox = cv.width / 2, oy = cv.height * 0.5 + 0.12 * scale;
    const turn = p => { const x = p[0] * cy + p[2] * sy, z = -p[0] * sy + p[2] * cy, y = p[1] * cp - z * sp; return [ox + x * scale, oy + y * scale, p[1] * sp + z * cp]; };
    const at = (j, q) => [w[j].x[q], w[j].y[q], w[j].z[q]];
    const J = j => { const a = at(j, i), b = at(j, j2); return turn([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u]); };
    ctx.clearRect(0, 0, cv.width, cv.height); ctx.fillStyle = '#0b100e'; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.strokeStyle = '#26332d'; ctx.lineWidth = 2;
    for (const r of [0.45, 0.9]) { ctx.beginPath(); for (let k = 0; k <= 48; k++) { const a = k / 48 * 6.2832, p = turn([Math.cos(a) * r, tr.feetY, Math.sin(a) * r]); k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); } ctx.stroke(); }
    const shade = z => { const k = Math.max(0, Math.min(1, (z + 0.45) / 0.9)), c = v => Math.round(v[0] + (v[1] - v[0]) * k); return `rgb(${c([242, 112])},${c([246, 128])},${c([243, 120])})`; };
    const parts = [];
    const limb = (a, b, width) => parts.push({ z: (a[2] + b[2]) / 2, draw() {
      for (const [extra, color] of [[5, '#0b100e'], [0, shade(this.z)]]) { ctx.strokeStyle = color; ctx.lineWidth = width * scale + extra; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
    } });
    for (const [a, b, width] of LIMBS) limb(J(a), J(b), width);
    for (const [wr, pk, ix] of HANDS) { const p = J(pk), q = J(ix); limb(J(wr), [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2], .055); }
    const ls = J(11), rs = J(12), lh = J(23), rh = J(24);
    parts.push({ z: (ls[2] + rs[2] + lh[2] + rh[2]) / 4, draw() {
      ctx.fillStyle = ctx.strokeStyle = shade(this.z); ctx.lineWidth = .1 * scale;
      ctx.beginPath(); ctx.moveTo(ls[0], ls[1]); ctx.lineTo(rs[0], rs[1]); ctx.lineTo(rh[0], rh[1]); ctx.lineTo(lh[0], lh[1]); ctx.closePath(); ctx.fill(); ctx.stroke();
    } });
    const le = J(7), re = J(8), head = [(le[0] + re[0]) / 2, (le[1] + re[1]) / 2, (le[2] + re[2]) / 2];
    parts.push({ z: head[2], draw() { ctx.fillStyle = shade(this.z); ctx.strokeStyle = '#0b100e'; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(head[0], head[1], .11 * scale, 0, 7); ctx.fill(); ctx.stroke(); } });
    parts.sort((a, b) => b.z - a.z).forEach(p => p.draw());

    const sw = res.swings[st.swing], h = res.hand.w; if (!sw || !h) return;
    const ph = sw.phases, end = Math.min(i, ph.finish), H = q => turn([h.x[q], h.y[q], h.z[q]]);
    const seg = (from, to, color) => {
      if (to <= from) return;
      ctx.strokeStyle = color; ctx.lineWidth = 4; ctx.beginPath(); let p = H(from); ctx.moveTo(p[0], p[1]);
      for (let q = from + 1; q <= to; q++) { p = H(q); ctx.lineTo(p[0], p[1]); }
      ctx.stroke();
    };
    if (i >= ph.start) {
      const top = ph.top === undefined ? ph.start : ph.top;
      seg(ph.start, Math.min(end, top), COLORS.back); seg(top, Math.min(end, ph.impact), COLORS.down); seg(ph.impact, end, COLORS.follow);
    }
  }
  function draw() {
    const res = st.result; if (!res || !res.track) { ctx.clearRect(0, 0, cv.width, cv.height); return; }
    updateNow(sampleAt(res.track, st.t).i);
    if (st.three && res.track.w) {
      const f = getFigure();
      if (!f) { if (!figTried) requestAnimationFrame(draw); return draw3d(res); }
      if (!f.ready()) { requestAnimationFrame(draw); return; }
      const s3 = sampleAt(res.track, st.t), sw3 = res.swings[st.swing], pickle = pick('sport') !== 'golf';
      if (f.setLook && f.look && f.look() !== st.look) f.setLook(st.look);
      f.setView(-st.yaw, st.pitch);
      f.update(res.track, s3.i, s3.u, { paddle: pickle ? ((res.handUsed || pick('hand')) === 'left' ? 0 : 1) : -1,
        trailUpTo: sw3 && s3.i >= sw3.phases.start ? Math.min(s3.i, sw3.phases.finish) - sw3.phases.start + 1 : 0 });
      drawTeach();
      updateNotes();
      return;
    }
    const tr = res.track, k = cv.width / tr.W, { i, u } = sampleAt(tr, st.t), j2 = Math.min(i + 1, tr.T - 1);
    const P = j => [(tr.joints[j].x[i] * (1 - u) + tr.joints[j].x[j2] * u) * k, (tr.joints[j].y[i] * (1 - u) + tr.joints[j].y[j2] * u) * k];
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (st.mode === 'example') {
      ctx.fillStyle = '#0b100e'; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.strokeStyle = '#26332d'; ctx.lineWidth = 2; ctx.beginPath();
      const gy = Math.max(P(27)[1], P(28)[1]) + 8; ctx.moveTo(0, gy); ctx.lineTo(cv.width, gy); ctx.stroke();
    }
    const lw = Math.max(3, cv.width / 160);
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.lineWidth = lw;
    for (const [a, b] of BONES) { const p = P(a), q = P(b); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
    const n = P(0); ctx.beginPath(); ctx.arc(n[0], n[1], tr.torso * k * 0.22, 0, 7); ctx.stroke();

    const sw = res.swings[st.swing]; if (!sw) return;
    const ph = sw.phases, h = res.hand, end = Math.min(i, ph.finish);
    if (ph.top !== undefined && i >= ph.start && i <= ph.finish) { // where the head was at setup, measured from the feet
      const s0 = ph.start, fy = q => tr.feetSeen ? tr.feet.y[q] : 0, y0 = (tr.joints[0].y[s0] - fy(s0) + fy(i)) * k, x0 = tr.joints[0].x[i] * k, half = tr.torso * k * 0.9;
      ctx.save(); ctx.setLineDash([lw * 2, lw * 2]); ctx.strokeStyle = '#6fe3ff'; ctx.lineWidth = Math.max(2, lw * 0.6);
      ctx.beginPath(); ctx.moveTo(x0 - half, y0); ctx.lineTo(x0 + half, y0); ctx.stroke(); ctx.restore();
    }
    const seg = (from, to, color) => {
      if (to <= from) return;
      ctx.strokeStyle = color; ctx.lineWidth = lw * 1.5; ctx.beginPath(); ctx.moveTo(h.x[from] * k, h.y[from] * k);
      for (let q = from + 1; q <= to; q++) ctx.lineTo(h.x[q] * k, h.y[q] * k);
      ctx.stroke();
    };
    if (i >= ph.start) {
      const top = ph.top === undefined ? ph.start : ph.top;
      seg(ph.start, Math.min(end, top), COLORS.back);
      seg(top, Math.min(end, ph.impact), COLORS.down);
      seg(ph.impact, end, COLORS.follow);
      for (const key of ['top', 'impact']) {
        const q = ph[key]; if (q === undefined || q > end) continue;
        ctx.fillStyle = '#0b100e'; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(h.x[q] * k, h.y[q] * k, lw * 1.6, 0, 7); ctx.fill(); ctx.stroke();
      }
    }
    drawPaddleOverlay(tr, i, u, k, res);
  }
  function drawPaddleOverlay(tr, i, u, k, res) {
    if (pick('sport') === 'golf' || !tr.paddle) return;
    const j2 = Math.min(i + 1, tr.T - 1);
    const found = tr.paddle.found[i] || (u > 0.5 && tr.paddle.found[j2]);
    const src = tr.paddle.found[i] ? i : j2;
    const held = tr.paddle.held === 15 || tr.paddle.held === 16 ? tr.paddle.held : ((res.handUsed || pick('hand')) === 'left' ? 15 : 16);
    const wr = held, el = held === 15 ? 13 : 14;
    const hx = (tr.joints[wr].x[i] * (1 - u) + tr.joints[wr].x[j2] * u) * k;
    const hy = (tr.joints[wr].y[i] * (1 - u) + tr.joints[wr].y[j2] * u) * k;
    let ang, length, width, measured = false;
    if (found) {
      ang = tr.paddle.angle[src];
      length = (tr.paddle.length ? tr.paddle.length[src] : tr.torso * 0.8) * k;
      width = (tr.paddle.width ? tr.paddle.width[src] : length / k * 0.45) * k;
      measured = !tr.paddle.example;
    } else if (tr.joints[el]) {
      const ex = (tr.joints[el].x[i] * (1 - u) + tr.joints[el].x[j2] * u) * k;
      const ey = (tr.joints[el].y[i] * (1 - u) + tr.joints[el].y[j2] * u) * k;
      ang = Math.atan2(hy - ey, hx - ex);
      length = tr.torso * 0.8 * k;
      width = length * 0.45;
    } else return;
    const dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
    const tipX = hx + dx * length, tipY = hy + dy * length;
    ctx.save();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = measured ? '#d7e23a' : 'rgba(215,226,58,.7)';
    ctx.fillStyle = measured ? 'rgba(215,226,58,.18)' : 'rgba(215,226,58,.08)';
    ctx.lineWidth = Math.max(2, k * 2);
    if (!measured) ctx.setLineDash([6, 5]);
    const hw = Math.max(6, width / 2);
    ctx.beginPath();
    ctx.moveTo(hx + nx * hw * 0.35, hy + ny * hw * 0.35);
    ctx.lineTo(hx + dx * length * 0.32 + nx * hw, hy + dy * length * 0.32 + ny * hw);
    ctx.lineTo(tipX + nx * hw, tipY + ny * hw);
    ctx.lineTo(tipX - nx * hw, tipY - ny * hw);
    ctx.lineTo(hx + dx * length * 0.32 - nx * hw, hy + dy * length * 0.32 - ny * hw);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(tipX, tipY); ctx.stroke();
    ctx.fillStyle = measured ? '#d7e23a' : '#fff';
    ctx.beginPath(); ctx.arc(hx + dx * length * 0.55, hy + dy * length * 0.55, Math.max(3, k * 3), 0, 7); ctx.fill();
    ctx.restore();
  }

  /* ---------- playback ---------- */
  const duration = () => { const tr = st.result && st.result.track; return tr ? tr.times[tr.T - 1] : 0; };
  function seek(t) {
    st.t = Math.max(0, Math.min(duration(), t));
    if (st.mode === 'video' && !st.busy) vid.currentTime = st.t;
    syncScrub(); draw();
  }
  function syncScrub() { const d = duration(); $('scrub').value = d ? Math.round(st.t / d * 1000) : 0; }
  function pause() { st.playing = false; if (st.mode === 'video') vid.pause(); $('play').textContent = 'Play'; }
  function play() {
    if (st.busy || !duration()) return;
    if (st.t >= duration() - 0.02) seek(0);
    st.playing = true; $('play').textContent = 'Pause';
    if (st.mode === 'video') { vid.playbackRate = st.rate; vid.play().catch(pause); }
  }
  function tick(now) {
    const dt = Math.min(0.1, (now - st.lastTick) / 1000); st.lastTick = now;
    if (st.playing) {
      if (st.mode === 'video') { st.t = vid.currentTime; if (vid.ended || st.t >= duration()) pause(); }
      else { st.t += dt * st.rate; if (st.t >= duration()) { st.t = duration(); pause(); } }
      syncScrub(); draw();
    }
    requestAnimationFrame(tick);
  }

  /* ---------- body tracking on a chosen video ---------- */
  // The tracker's model files are binary. They are stored beside the page as base64 text
  // (mp/<name>.b64.txt) and handed to the tracker when it asks for the original file names.
  const MODEL_FILES = ['pose_landmark_full.tflite', 'pose_solution_packed_assets.data', 'pose_web.binarypb'];
  const modelBytes = {};
  const modelFor = url => { const n = String(url).split('?')[0].split('/').pop(); return modelBytes[n]; };
  async function loadModelFiles() {
    if (modelBytes[MODEL_FILES[0]]) return;
    await Promise.all(MODEL_FILES.map(async name => {
      const r = await fetch('mp/' + name + '.b64.txt');
      if (!r.ok) throw new Error('model file missing');
      const bin = atob(await r.text()), bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      modelBytes[name] = bytes;
    }));
    const realFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
      const hit = modelFor(typeof input === 'string' ? input : input.url);
      return hit ? Promise.resolve(new Response(hit.slice().buffer, { status: 200 })) : realFetch(input, init);
    };
    const RealXHR = window.XMLHttpRequest;
    window.XMLHttpRequest = function () {
      const x = new RealXHR(), open = x.open, send = x.send; let hit = null;
      x.open = function (method, url, ...rest) { hit = modelFor(url); return open.call(x, method, url, ...rest); };
      x.send = function (body) {
        if (!hit) return send.call(x, body);
        Object.defineProperty(x, 'status', { value: 200 });
        Object.defineProperty(x, 'response', { value: hit.slice().buffer });
        setTimeout(() => { if (x.onload) x.onload({ loaded: hit.length, total: hit.length }); });
      };
      return x;
    };
  }
  async function getPose() {
    if (pose) return pose;
    if (typeof Pose === 'undefined') throw new Error('tracker script missing');
    await loadModelFiles();
    const p = new Pose({ locateFile: f => 'mp/' + f });
    p.setOptions({ modelComplexity: 1, smoothLandmarks: true, enableSegmentation: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    p.onResults(r => { if (onPose) onPose([r.poseLandmarks || null, r.poseWorldLandmarks || null]); });
    await p.initialize();
    return (pose = p);
  }
  const once = (target, ok, bad, ms) => new Promise((res, rej) => {
    const done = f => v => { clearTimeout(timer); target.removeEventListener(ok, a); if (bad) target.removeEventListener(bad, b); f(v); };
    const a = done(res), b = done(() => rej(new Error(bad)));
    const timer = ms ? setTimeout(done(res), ms) : 0;
    target.addEventListener(ok, a); if (bad) target.addEventListener(bad, b);
  });
  async function trackVideo(file) {
    pause(); say(''); st.busy = true; st.cancel = false;
    $('showVideo').checked = true; setThree(false);
    $('busy').hidden = false; $('busyText').textContent = 'Starting body tracking'; $('prog').value = 0;
    $('badge').textContent = 'Your video';
    try {
      if (vid.src) URL.revokeObjectURL(vid.src);
      vid.src = URL.createObjectURL(file); vid.hidden = false;
      try { await once(vid, 'loadeddata', 'error', 15000); }
      catch (e) { throw new Error('This browser cannot play that video. Try a different clip, or re-save it as MP4.'); }
      if (!vid.videoWidth) throw new Error('This browser cannot play that video. Try a different clip, or re-save it as MP4.');
      try { await vid.play(); } catch (e) { /* not needed everywhere */ }
      vid.pause();
      const W = vid.videoWidth, H = vid.videoHeight, dur = Math.min(isFinite(vid.duration) ? vid.duration : MAX_SECONDS, MAX_SECONDS);
      st.mode = 'video'; st.result = null; sizeStage(W, H); ctx.clearRect(0, 0, cv.width, cv.height);
      let p;
      try { p = await getPose(); }
      catch (e) { throw new Error('Body tracking could not start in this browser. Try the latest Safari or Chrome.'); }
      // Read frames between t0 and t1 and track the body in each.
      // Prefer decoding by playing the clip: seeking frame by frame is slow and can land between frames.
      const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
      const grabGray = (maxDim) => {
        const scale = Math.min(1, (maxDim || 320) / Math.max(W, H));
        work.width = Math.max(2, Math.round(W * scale)); work.height = Math.max(2, Math.round(H * scale));
        wctx.drawImage(vid, 0, 0, work.width, work.height);
        const img = wctx.getImageData(0, 0, work.width, work.height);
        return { gray: PaddleTrack.toGray(img.data, work.width * work.height), rgba: img.data, w: work.width, h: work.height, scale };
      };
      const nextVideoFrame = () => new Promise(resolve => {
        if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback((now, meta) => resolve(meta.mediaTime));
        else vid.addEventListener('timeupdate', () => resolve(vid.currentTime), { once: true });
      });
      let lastPersonX = null;
      const torsoOf = (lm) => Math.hypot((lm[11].x + lm[12].x) / 2 - (lm[23].x + lm[24].x) / 2, (lm[11].y + lm[12].y) / 2 - (lm[23].y + lm[24].y) / 2);
      const personScore = (lm) => {
        if (!lm) return -1e9;
        const cx = (lm[11].x + lm[12].x + lm[23].x + lm[24].x) / 4;
        let score = torsoOf(lm) * 3 - Math.abs(cx - 0.5);
        if (lastPersonX != null) score -= Math.abs(cx - lastPersonX) * 1.4;
        return score;
      };
      const sendPose = (image) => new Promise((res, rej) => { onPose = res; p.send({ image }).catch(rej); });
      const cropPose = async (x0, x1) => {
        const sx = Math.round(W * x0), sw = Math.max(2, Math.round(W * (x1 - x0)));
        work.width = sw; work.height = H;
        wctx.drawImage(vid, sx, 0, sw, H, 0, 0, sw, H);
        const [lm, wl] = await sendPose(work);
        onPose = null;
        if (!lm) return null;
        const mapped = lm.map(q => ({ x: (sx + q.x * sw) / W, y: q.y, z: q.z * sw / W, visibility: q.visibility }));
        return { lm: mapped, wl };
      };
      // MediaPipe Pose returns one person. On this kind of clip it can lock onto the
      // player in the background. Prefer the larger person, then the one nearer the centre
      // or the previous frame, which is usually the player holding the paddle up front.
      const readPerson = async () => {
        const full = await sendPose(vid);
        onPose = null;
        const cands = [];
        if (full[0]) cands.push({ lm: full[0], wl: full[1] });
        const cx = full[0] ? (full[0][23].x + full[0][24].x) / 2 : 0.5;
        const jumped = lastPersonX != null && Math.abs(cx - lastPersonX) > 0.16;
        if (!full[0] || lastPersonX == null || jumped || torsoOf(full[0]) < 0.18) {
          for (const span of [[0, 0.74], [0.26, 1]]) {
            const hit = await cropPose(span[0], span[1]);
            if (hit) cands.push(hit);
          }
        }
        let best = null;
        for (const c of cands) if (!best || personScore(c.lm) > personScore(best.lm)) best = c;
        if (best) lastPersonX = (best.lm[23].x + best.lm[24].x) / 2;
        return best ? [best.lm, best.wl] : [null, null];
      };
      const sampleSeek = async (t0, t1, step, label, onFrame) => {
        const n = Math.max(2, Math.floor((t1 - t0) / step)), frames = [], world = [], times = [];
        const copy = a => a ? a.map(q => ({ x: q.x, y: q.y, z: q.z, visibility: q.visibility })) : null;
        for (let i = 0; i < n; i++) {
          if (st.cancel) throw new Error('cancelled');
          const t = t0 + i * step;
          if (Math.abs(vid.currentTime - t) > 1e-3 || vid.seeking) { vid.currentTime = t; await once(vid, 'seeked', null, 3000); }
          const [lm, wl] = await readPerson();
          frames.push(copy(lm)); world.push(lm ? copy(wl) : null); times.push(vid.currentTime || t);
          if (onFrame) onFrame(lm, frames.length - 1);
          $('prog').value = (i + 1) / n; $('busyText').textContent = `${label}: frame ${i + 1} of ${n}`;
        }
        return { frames, world, times, width: W, height: H };
      };
      // Frames are read by seeking, one at a time. Reading them while the video plays drops
      // frames whenever tracking is slower than real time (4 of 360 on a slow browser), and the
      // paddle picture is then taken from a later frame than the body pose.
      const sample = (t0, t1, step, label, onFrame) => sampleSeek(t0, t1, step, label, onFrame);
      const samplePlaying = async (t0, t1, step, label, onFrame) => { // kept for reference, not used
        const copy = a => a ? a.map(q => ({ x: q.x, y: q.y, z: q.z, visibility: q.visibility })) : null;
        const frames = [], world = [], times = [];
        const nWant = Math.max(2, Math.floor((t1 - t0) / step));
        try {
          if (Math.abs(vid.currentTime - t0) > 0.05) { vid.currentTime = t0; await once(vid, 'seeked', null, 3000); }
          vid.playbackRate = 1;
          await vid.play();
          let nextT = t0, guard = 0;
          while (times.length < nWant && vid.currentTime < t1 - 1e-3 && guard++ < nWant * 8) {
            if (st.cancel) { vid.pause(); throw new Error('cancelled'); }
            const mediaT = await nextVideoFrame();
            if (mediaT + 1e-3 < nextT) continue;
            const [lm, wl] = await readPerson();
            frames.push(copy(lm)); world.push(lm ? copy(wl) : null); times.push(mediaT);
            if (onFrame) onFrame(lm, frames.length - 1);
            nextT += step;
            $('prog').value = times.length / nWant; $('busyText').textContent = `${label}: frame ${times.length} of ${nWant}`;
          }
          vid.pause();
          if (times.length >= 2) return { frames, world, times, width: W, height: H };
        } catch (e) {
          vid.pause();
          if (e && e.message === 'cancelled') throw e;
        }
        return sampleSeek(t0, t1, step, label, onFrame);
      };
      const golf = pick('sport') === 'golf'; let later = '';
      const paddleLeft = [], paddleRight = [];
      const onPickleFrame = (lm) => {
        const miss = { found: false, conf: 0 };
        if (!window.PaddleTrack || !lm) { paddleLeft.push(miss); paddleRight.push(miss); return; }
        const g = grabGray(640);
        const torso = Math.hypot((lm[11].x + lm[12].x) / 2 - (lm[23].x + lm[24].x) / 2, (lm[11].y + lm[12].y) / 2 - (lm[23].y + lm[24].y) / 2) * g.h;
        const sx = g.w / W, sy = g.h / H, s = (sx + sy) / 2 || 1;
        const measure = (j) => {
          if (!lm[j]) return miss;
          const elbow = j === 15 ? 13 : 14;
          const hit = PaddleTrack.findFrame(g.gray, g.w, g.h, {
            hx: lm[j].x * g.w, hy: lm[j].y * g.h, torso, rgba: g.rgba,
            ex: lm[elbow] ? lm[elbow].x * g.w : null, ey: lm[elbow] ? lm[elbow].y * g.h : null
          });
          if (hit && hit.found) {
            hit.x /= sx; hit.y /= sy; hit.length /= s; hit.width /= s; hit.hand = j;
            return hit;
          }
          return miss;
        };
        paddleLeft.push(measure(15));
        paddleRight.push(measure(16));
      };
      // First pass covers the clip. Short clips are read at full detail straight away.
      const coarse = dur <= 6 ? Math.max(1 / 60, dur / MAX_SAMPLES) : Math.max(golf ? 1 / 8 : 1 / PICKLE_FPS, dur / Math.max(MAX_SAMPLES, golf ? MAX_SAMPLES : Math.ceil(dur * PICKLE_FPS)));
      let input;
      if (golf) input = await sample(0, dur, coarse, coarse > 1 / 30 ? 'Finding your swing' : 'Tracking');
      else { // pickleball: cover the clip. Strokes are quick, so keep about 30 samples a second.
        const full = isFinite(vid.duration) ? vid.duration : dur, from = Math.max(0, Math.min(+$('startAt').value || 0, full - 1));
        const span = Math.min(PICKLE_SECONDS, full - from), step = 1 / PICKLE_FPS;
        input = await sample(from, from + span, step, 'Tracking', onPickleFrame);
        if (paddleRight.length === input.frames.length) {
          input.paddleLeft = PaddleTrack.smoothTrack(paddleLeft, input.times);
          input.paddleRight = PaddleTrack.smoothTrack(paddleRight, input.times);
          input.paddle = input.paddleRight;
        }
        if (full > from + span + 0.5) later = `Analysed ${Math.round(from)}–${Math.round(from + span)} s of a ${Math.round(full)} s video. Change "Start at" and choose the video again to see another part.`;
      }
      // Court lines: try a few frames. If they are not reliable, placement falls back to the feet.
      if (!golf && window.CourtPlace) {
        try {
          const g = grabGray();
          input.court = CourtPlace.detectLines(g.gray, g.w, g.h);
        } catch (e) { input.court = { reliable: false }; }
      }
      if (golf && coarse > 1 / 30) {
        // Second pass: read only the swing itself, in fine steps.
        const found = SwingLab.analyze(Object.assign({}, input, { sport: 'golf', hand: pick('hand'), view: pick('view') }));
        const sw = found.swings && found.swings[0];
        if (sw) {
          const t0 = Math.max(0, input.times[sw.phases.start] - 0.5), t1 = Math.min(dur, input.times[sw.phases.finish] + 0.4);
          input = await sample(t0, t1, Math.max(1 / 60, (t1 - t0) / 300), 'Tracking the swing');
        }
      }
      st.input = input;
      st.busy = false; $('busy').hidden = true;
      run();
      if (later) say(later); else if (golf && vid.duration > MAX_SECONDS + 0.5) say(`Only the first ${MAX_SECONDS} seconds were searched for a swing.`);
    } catch (e) {
      st.busy = false; $('busy').hidden = true;
      st.mode = 'example'; vid.hidden = true; vid.removeAttribute('src'); vid.load();
      $('badge').textContent = 'Example data, not your video';
      run();
      if (e.message !== 'cancelled') say(e.message || 'Something went wrong while reading the video.');
    }
  }

  /* ---------- wiring ---------- */
  $('file').addEventListener('change', e => { const f = e.target.files[0]; if (f) trackVideo(f); e.target.value = ''; });
  $('cancel').onclick = () => { st.cancel = true; };
  $('play').onclick = () => (st.playing ? pause() : play());
  $('scrub').addEventListener('input', e => { pause(); seek(e.target.value / 1000 * duration()); });
  $('slowmo').addEventListener('change', () => { if (!st.busy) { pause(); run(); } });
  for (const name of ['sport', 'hand', 'view']) document.querySelectorAll(`input[name="${name}"]`).forEach(r => r.addEventListener('change', () => { if (!st.busy) { pause(); run(); } }));
  document.querySelectorAll('input[name="rate"]').forEach(r => r.addEventListener('change', () => { st.rate = +pick('rate'); if (st.mode === 'video') vid.playbackRate = st.rate; }));

  function setThree(on) {
    st.three = on; stage.classList.toggle('three', on); $('viewAngles').hidden = !on;
    if ($('lookField')) $('lookField').hidden = !on;
    if ($('teachCard')) $('teachCard').hidden = !on;
    if (on) { stage.style.aspectRatio = '9 / 16'; stage.style.maxWidth = '360px'; }
    else if (stage.dataset.aspect) { stage.style.aspectRatio = stage.dataset.aspect; stage.style.maxWidth = stage.dataset.maxw + 'px'; }
    $('three').hidden = !on;
    const useGl = on && !!getFigure();
    $('three').hidden = !useGl; cv.hidden = useGl; vid.style.visibility = on ? 'hidden' : '';
    teachCv.hidden = !useGl;
    if (on && useGl && fig.setLook) fig.setLook(st.look);
    updateNotes();
    sizeFigure(); draw();
  }
  document.querySelectorAll('input[name="stageView"]').forEach(r => r.addEventListener('change', () => setThree(pick('stageView') === '3d')));
  $('viewAngles').querySelectorAll('button').forEach(b => b.onclick = () => {
    if (b.id === 'teachCam') { st.yaw = 0.38 + Math.PI; st.pitch = -0.06; if (fig && fig.teachingView) fig.teachingView(); draw(); return; }
    st.yaw = b.dataset.yaw * Math.PI / 180; st.pitch = b.dataset.pitch * Math.PI / 180; draw();
  });
  document.querySelectorAll('input[name="look"]').forEach(r => r.addEventListener('change', () => {
    st.look = pick('look');
    if (st.look === 'wireframe') { st.yaw = 0.38 + Math.PI; st.pitch = -0.06; }
    else { st.yaw = 0.5; st.pitch = 0.14; }
    if (fig && fig.setLook) fig.setLook(st.look);
    draw();
  }));
  function addAnn(item) { st.ann.push(item); renderAnnList(); draw(); }
  $('addHeadline').onclick = () => { const text = $('annHeadline').value.trim(); if (text) addAnn({ type: 'headline', text }); };
  $('addCaption').onclick = () => { const text = $('annCaption').value.trim(); if (text) addAnn({ type: 'caption', n: String(st.ann.filter(a => a.type === 'caption').length + 1), text }); };
  $('addLabel').onclick = () => { const text = $('annLabel').value.trim(); if (text) addAnn({ type: 'label', text, target: $('annTarget').value }); };
  $('addHighlight').onclick = () => addAnn({ type: 'highlight', target: $('annTarget').value === 'paddle' ? 'paddle' : 'wrist' });
  $('addGuide').onclick = () => addAnn({ type: 'guide' });
  $('loadSampleAnn').onclick = () => { st.ann = TeachOverlay.defaults(); renderAnnList(); draw(); };
  $('clearAnn').onclick = () => { st.ann = []; renderAnnList(); draw(); };
  $('exportReel').onclick = () => exportReel();

  async function exportReel() {
    if (st.exporting || !st.result || !st.result.track) return;
    const f = getFigure(); if (!f) { say('3D view is not available in this browser.'); return; }
    if (!st.three) { $('show3d').checked = true; setThree(true); }
    const res = st.result, sw = res.swings[st.swing], tr = res.track;
    const t0 = sw ? tr.times[sw.phases.start] : tr.times[0];
    const t1 = sw ? tr.times[sw.phases.finish] : tr.times[tr.T - 1];
    const W = 1080, H = 1920, fps = 30;
    const out = document.createElement('canvas'); out.width = W; out.height = H;
    const octx = out.getContext('2d');
    const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || '';
    let rec;
    const stream = out.captureStream(0);
    const vtrack = stream.getVideoTracks()[0];
    try { rec = mime ? new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6000000 }) : new MediaRecorder(stream); }
    catch (e) { say('This browser cannot record a clip.'); return; }
    const chunks = [];
    rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
    const done = new Promise(resolve => { rec.onstop = resolve; });
    st.exporting = true; pause();
    $('exportNote').textContent = 'Exporting…';
    const prev = { w: stage.clientWidth, h: stage.clientHeight };
    f.resize(W, H);
    rec.start(200);
    const dur = Math.max(0.4, t1 - t0);
    const frames = Math.max(8, Math.round(dur / Math.max(0.25, st.rate) * fps));
    try {
      for (let k = 0; k <= frames; k++) {
        const t = t0 + (t1 - t0) * (k / frames);
        st.t = t;
        const s3 = sampleAt(tr, t), sw3 = res.swings[st.swing], pickle = pick('sport') !== 'golf';
        f.setView(-st.yaw, st.pitch);
        f.update(tr, s3.i, s3.u, { paddle: pickle ? ((res.handUsed || pick('hand')) === 'left' ? 0 : 1) : -1,
          trailUpTo: sw3 && s3.i >= sw3.phases.start ? Math.min(s3.i, sw3.phases.finish) - sw3.phases.start + 1 : 0 });
        octx.drawImage(f.canvas(), 0, 0, W, H);
        if (window.TeachOverlay) TeachOverlay.draw(octx, W, H, st.ann, f.anchors(), false);
        if (vtrack && vtrack.requestFrame) vtrack.requestFrame();
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
        await new Promise(r => setTimeout(r, 80));
      }
      await new Promise(r => setTimeout(r, 250));
      if (rec.requestData) rec.requestData();
    } finally {
      rec.stop(); await done;
      f.resize(Math.max(2, prev.w), Math.max(2, prev.h));
      st.exporting = false; sizeFigure(); draw();
    }
    const blob = new Blob(chunks, { type: mime || 'video/webm' });
    if (!blob.size) { say('The clip could not be recorded in this browser.'); $('exportNote').textContent = 'Export failed.'; return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = (mime || blob.type).indexOf('mp4') >= 0 ? 'groundies-reel.mp4' : 'groundies-reel.webm';
    a.click();
    $('exportNote').textContent = 'Saved ' + a.download + ' (' + W + '×' + H + ').';
  }
  let dragX = null;
  stage.addEventListener('pointerdown', e => { if (st.three && e.target.tagName === 'CANVAS') { dragX = e.clientX; e.target.setPointerCapture(e.pointerId); } });
  stage.addEventListener('pointermove', e => { if (dragX !== null) { st.yaw += (e.clientX - dragX) * 0.012; dragX = e.clientX; draw(); } });
  for (const ev of ['pointerup', 'pointercancel']) stage.addEventListener(ev, () => { dragX = null; });
  window.addEventListener('resize', () => { sizeFigure(); lastNow = -1; draw(); });

  run();
  // rest on a mid-swing frame so the first view shows the path overlay
  if (st.result && st.result.swings[0]) { const p = st.result.swings[0].phases; seek(st.result.track.times[p.finish]); }
  requestAnimationFrame(t => { st.lastTick = t; requestAnimationFrame(tick); });
  window.__swing = st; window.__swingRun = run; // for debugging in the console
})();
