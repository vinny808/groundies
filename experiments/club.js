/* Club and paddle tracking from picture evidence. Pure functions, no DOM.
   Idea: the club is a thin straight object that starts at the hands. For each frame we test
   every direction around the hands and score how much "club-like" evidence lies along it:
   pixels that differ from the still background (the club is the fastest-moving thing in the
   shot) plus thin-line contrast for when the club is at rest. Body parts are masked out using
   the tracked skeleton. A best path through the per-frame scores is then chosen so the angle
   changes smoothly over time. */
(function (root) {
  const NA = 240, STEP = 2 * Math.PI / NA;

  function toGray(rgba, n) {
    const g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return g;
  }
  // Per-pixel median of a handful of frames: the scene without the moving club.
  function background(grays) {
    const n = grays[0].length, k = grays.length, out = new Uint8Array(n), v = new Uint8Array(k);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < k; j++) { let x = grays[j][i], m = j; while (m > 0 && v[m - 1] > x) { v[m] = v[m - 1]; m--; } v[m] = x; }
      out[i] = v[k >> 1];
    }
    return out;
  }
  // How far (dx, dy) the picture has slid relative to ref, for hand-held cameras. Coarse search, then fine.
  function shiftTo(ref, gray, w, h) {
    const cost = (dx, dy) => { let s = 0; for (let y = 16; y < h - 16; y += 6) for (let x = 16, i = y * w + 16; x < w - 16; x += 6, i += 6) s += Math.abs(gray[i + dy * w + dx] - ref[i]); return s; };
    let bx = 0, by = 0, bc = cost(0, 0);
    for (let dy = -12; dy <= 12; dy += 3) for (let dx = -12; dx <= 12; dx += 3) { const c = cost(dx, dy); if (c < bc) { bc = c; bx = dx; by = dy; } }
    const cx = bx, cy = by;
    for (let dy = cy - 2; dy <= cy + 2; dy++) for (let dx = cx - 2; dx <= cx + 2; dx++) { const c = cost(dx, dy); if (c < bc) { bc = c; bx = dx; by = dy; } }
    return [bx, by];
  }
  function shifted(gray, w, h, dx, dy) {
    if (!dx && !dy) return gray;
    const out = new Uint8Array(gray.length);
    for (let y = 0; y < h; y++) { const sy = Math.min(h - 1, Math.max(0, y + dy)); for (let x = 0; x < w; x++) out[y * w + x] = gray[sy * w + Math.min(w - 1, Math.max(0, x + dx))]; }
    return out;
  }
  // Background from frames lined up with the first one.
  function alignedBackground(grays, w, h) {
    return background(grays.map((g, i) => { if (!i) return g; const [dx, dy] = shiftTo(grays[0], g, w, h); return shifted(g, w, h, dx, dy); }));
  }
  function boxBlur3(src, w, h) {
    const tmp = new Uint8Array(src.length), out = new Uint8Array(src.length);
    for (let y = 0; y < h; y++) for (let x = 0, i = y * w; x < w; x++, i++) tmp[i] = (src[i - (x > 0)] + src[i] + src[i + (x < w - 1)]) / 3;
    for (let y = 0; y < h; y++) for (let x = 0, i = y * w; x < w; x++, i++) out[i] = (tmp[i - (y > 0 ? w : 0)] + tmp[i] + tmp[i + (y < h - 1 ? w : 0)]) / 3;
    return out;
  }
  function paintCapsule(mask, w, h, c) {
    const x0 = Math.max(0, Math.floor(Math.min(c.ax, c.bx) - c.r)), x1 = Math.min(w - 1, Math.ceil(Math.max(c.ax, c.bx) + c.r));
    const y0 = Math.max(0, Math.floor(Math.min(c.ay, c.by) - c.r)), y1 = Math.min(h - 1, Math.ceil(Math.max(c.ay, c.by) + c.r));
    const dx = c.bx - c.ax, dy = c.by - c.ay, l2 = dx * dx + dy * dy || 1, r2 = c.r * c.r;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const t = Math.max(0, Math.min(1, ((x - c.ax) * dx + (y - c.ay) * dy) / l2)), ex = x - c.ax - t * dx, ey = y - c.ay - t * dy;
      if (ex * ex + ey * ey <= r2) mask[y * w + x] = 1;
    }
  }

  /* One frame. o: { hx, hy, torso, capsules, kind: 'club'|'paddle', prior: angle|null, prev: gray|null }
     Returns score per direction and how far along each direction the evidence continues. */
  function scanFrame(gray, bg, w, h, o) {
    const n = w * h, diff = new Uint8Array(n);
    const [sx, sy] = shiftTo(bg, gray, w, h), so = sy * w + sx;   // bg[i] matches gray[i + so]
    for (let y = 14; y < h - 14; y++) for (let x = 14, i = y * w + 14; x < w - 14; x++, i++) diff[i + so] = Math.abs(gray[i + so] - bg[i]);
    const fg = boxBlur3(diff, w, h), mask = new Uint8Array(n);
    for (const c of o.capsules) paintCapsule(mask, w, h, c);
    const club = o.kind === 'club', U = o.torso;
    const r0 = (club ? 0.3 : 0.15) * U, rS = (club ? 1.7 : 0.8) * U, rMax = (club ? 2.8 : 0.95) * U;
    const band = club ? [0] : [-0.14 * U, -0.07 * U, 0, 0.07 * U, 0.14 * U];
    const off = Math.max(3, Math.round(U * 0.045));
    const score = new Float32Array(NA), end = new Float32Array(NA);
    for (let a = 0; a < NA; a++) {
      const ang = a * STEP, dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
      if (!club && o.prior !== null) { let d = Math.abs(ang - o.prior) % (2 * Math.PI); if (d > Math.PI) d = 2 * Math.PI - d; if (d > 1.9) continue; }
      let sum = 0, cnt = 0, span = 0, lastGood = r0, gap = 0, open = true;
      for (let r = r0; r <= rMax; r++) {
        let e = 0, used = 0;
        for (const b of band) {
          const x = Math.round(o.hx + dx * r + nx * b), y = Math.round(o.hy + dy * r + ny * b);
          if (x < off || y < off || x >= w - off || y >= h - off) continue;
          const i = y * w + x; if (mask[i]) continue;
          let v;
          if (club) { // thin evidence only: a line that differs from both of its sides
            const ia = Math.round(y + ny * off) * w + Math.round(x + nx * off), ib = Math.round(y - ny * off) * w + Math.round(x - nx * off);
            const moving = Math.max(0, fg[i] - Math.max(fg[ia], fg[ib]));
            const still = Math.max(0, Math.abs(gray[i] - (gray[ia] + gray[ib]) / 2) - Math.abs(gray[ia] - gray[ib]));
            v = Math.min(1, moving / 18) + 0.5 * Math.min(1, still / 24);
          } else v = Math.min(1, fg[i] / 36);
          e += v; used++;
        }
        if (r <= rS) span++;
        if (!used) { if (r <= rS && club) { /* hidden behind the body: unknown */ } continue; }
        e /= used;
        if (r <= rS) { sum += e; cnt++; }
        if (open) { if (e >= 0.3) { lastGood = r; gap = 0; } else if (++gap > 0.22 * U) open = false; }
      }
      score[a] = cnt >= span * 0.4 ? sum / cnt : 0;
      end[a] = lastGood;
    }
    if (!club && o.prior !== null) for (let a = 0; a < NA; a++) { // favour directions that continue the forearm
      let d = Math.abs(a * STEP - o.prior) % (2 * Math.PI); if (d > Math.PI) d = 2 * Math.PI - d;
      score[a] = score[a] * Math.exp(-d * d / 1.6) + 0.05 * Math.exp(-d * d / 0.5);
    }
    return { score, end };
  }

  /* Best smooth path through all frames. scans[i] may be null (no body found). */
  function solve(scans, times, kind, torso) {
    const T = scans.length, club = kind === 'club';
    const E = scans.map(s => {
      if (!s) return null;
      const sorted = Float32Array.from(s.score).sort(), med = sorted[NA >> 1];
      return Float32Array.from(s.score, v => v - med);
    });
    const best = new Array(T), from = new Array(T);
    let prev = null, prevT = 0;
    for (let t = 0; t < T; t++) {
      if (!E[t]) { best[t] = null; continue; }
      const cur = new Float32Array(NA), back = new Int16Array(NA).fill(-1);
      if (!prev) cur.set(E[t]);
      else {
        const dt = Math.max(1e-3, times[t] - prevT), reach = Math.min(NA / 2 - 1, Math.ceil(((club ? 45 : 60) * dt + 0.12) / STEP));
        for (let a = 0; a < NA; a++) {
          let bv = -1e9, bk = a;
          for (let d = -reach; d <= reach; d++) {
            const k = (a + d + NA) % NA, v = prev[k] - 0.35 * (d / reach) * (d / reach);
            if (v > bv) { bv = v; bk = k; }
          }
          cur[a] = bv + E[t][a]; back[a] = bk;
        }
      }
      best[t] = cur; from[t] = back; prev = cur; prevT = times[t];
    }
    const angle = new Float64Array(T), length = new Float64Array(T), conf = new Uint8Array(T), strength = new Float32Array(T);
    let a = -1;
    for (let t = T - 1; t >= 0; t--) {
      if (!best[t]) continue;
      if (a < 0) { a = 0; for (let k = 1; k < NA; k++) if (best[t][k] > best[t][a]) a = k; }
      // refine between direction steps
      const e = E[t], l = e[(a + NA - 1) % NA], c = e[a], r = e[(a + 1) % NA], den = l - 2 * c + r;
      angle[t] = (a + (den < 0 ? 0.5 * (l - r) / den : 0)) * STEP;
      strength[t] = c; conf[t] = c >= (club ? 0.16 : 0.1) ? 1 : 0;
      length[t] = scans[t].end[a];
      if (from[t][a] >= 0) a = from[t][a];
    }
    // club length: steady value from the confident frames, shortened only when the picture says so
    const lens = []; for (let t = 0; t < T; t++) if (conf[t]) lens.push(length[t]);
    lens.sort((x, y) => x - y);
    const full = lens.length ? lens[Math.floor(lens.length * 0.8)] : (club ? 2.0 : 0.8) * torso;
    for (let t = 0; t < T; t++) length[t] = club ? Math.max(0.5 * full, Math.min(full, conf[t] ? length[t] : full)) : 0.8 * torso;
    // drop isolated detections: a real club is seen in runs of frames
    for (let t = 0; t < T; t++) if (conf[t] && !(t > 0 && conf[t - 1]) && !(t < T - 1 && conf[t + 1])) conf[t] = 0;
    let seen = 0; for (let t = 0; t < T; t++) seen += conf[t];
    return { angle, length, conf, strength, full, coverage: T ? seen / T : 0 };
  }

  // Skeleton parts to hide from the search, in working-picture pixels. lm: 33 landmarks {x,y} in pixels.
  function bodyCapsules(lm, torso, kind) {
    const c = (a, b, r) => ({ ax: lm[a].x, ay: lm[a].y, bx: lm[b].x, by: lm[b].y, r: r * torso });
    const midS = { x: (lm[11].x + lm[12].x) / 2, y: (lm[11].y + lm[12].y) / 2 }, midH = { x: (lm[23].x + lm[24].x) / 2, y: (lm[23].y + lm[24].y) / 2 };
    const out = [c(11, 13, 0.17), c(13, 15, 0.14), c(12, 14, 0.17), c(14, 16, 0.14),
      { ax: midS.x, ay: midS.y, bx: midH.x, by: midH.y, r: 0.42 * torso },
      { ax: lm[0].x, ay: lm[0].y, bx: lm[0].x, by: lm[0].y, r: 0.3 * torso }];
    out.push(c(23, 25, 0.2), c(25, 27, 0.16), c(24, 26, 0.2), c(26, 28, 0.16), c(23, 24, 0.25));
    return out;
  }

  const api = { NA, toGray, background, alignedBackground, shiftTo, scanFrame, solve, bodyCapsules };
  root.ClubTrack = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
