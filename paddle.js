/* Pickleball paddle finder. Pure functions, no DOM.
   The older experiments failed for concrete reasons:
   - experiments/club.js scores rays leaving the hand. A paddle is a wide face, not a thin
     club, so the score locks onto the forearm, court lines, or motion smear. It returns only
     a 2D angle, never the face direction, and a still paddle has little motion evidence.
   - experiments/paddle_proto.py needs a quiet background and a blob that does not touch the
     body. The hand mask covers the grip, motion blur breaks the fill test, and a face seen
     edge-on is rejected as too thin. It also never runs in the browser.
   This tracker uses the tracked hand as a prior, looks for a paddle-sized face or edge near
   that hand, estimates face openness from the apparent width, and smooths the result. Frames
   that are not confident stay unmarked so the figure can fall back to the hand pose. */
(function (root) {
  const PADDLE_LEN = 0.40;   // metres, typical paddle
  const PADDLE_WID = 0.20;

  function toGray(rgba, n) {
    const g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return g;
  }

  function sample(gray, w, h, x, y) {
    const ix = x | 0, iy = y | 0;
    if (ix < 1 || iy < 1 || ix >= w - 1 || iy >= h - 1) return -1;
    return gray[iy * w + ix];
  }

  /* Hand prior in working-picture pixels. torso is the shoulder-to-hip length in the same pixels. */
  function findFrame(gray, w, h, prior) {
    const hx = prior.hx, hy = prior.hy, U = Math.max(12, prior.torso || 40);
    const reach = 1.15 * U;
    const x0 = Math.max(2, Math.floor(hx - reach)), x1 = Math.min(w - 3, Math.ceil(hx + reach));
    const y0 = Math.max(2, Math.floor(hy - reach)), y1 = Math.min(h - 3, Math.ceil(hy + reach));
    if (x1 - x0 < 8 || y1 - y0 < 8) return { found: false, conf: 0 };

    // Local contrast: a paddle face is a compact region that differs from the court around the hand.
    let sum = 0, cnt = 0;
    for (let y = y0; y <= y1; y += 2) for (let x = x0; x <= x1; x += 2) { sum += gray[y * w + x]; cnt++; }
    const mean = cnt ? sum / cnt : 128;

    const NA = 36, STEP = Math.PI / NA; // undirected axis, 5 degree steps
    let best = null;
    for (let a = 0; a < NA; a++) {
      const ang = a * STEP, dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
      // Walk out from the hand along both directions; the paddle runs one way, the forearm the other.
      for (const sign of [1, -1]) {
        const sx = dx * sign, sy = dy * sign;
        let len = 0, wide = 0, hits = 0, miss = 0;
        const maxLen = 0.95 * U, minLen = 0.28 * U;
        for (let r = 0.08 * U; r <= maxLen; r += 1.5) {
          const cx = hx + sx * r, cy = hy + sy * r;
          let row = 0, rowN = 0, half = 0;
          for (let k = -0.28 * U; k <= 0.28 * U; k += 1.5) {
            const v = sample(gray, w, h, cx + nx * k, cy + ny * k);
            if (v < 0) continue;
            rowN++;
            if (Math.abs(v - mean) > 18) { row++; if (Math.abs(k) > half) half = Math.abs(k); }
          }
          if (rowN && row / rowN >= 0.28) { hits++; miss = 0; len = r; wide += half; }
          else if (++miss > 3) break;
        }
        if (len < minLen || hits < 4) continue;
        const width = (wide / hits) * 2;
        const aspect = width / Math.max(1, len);
        // A paddle face is wider than a forearm and shorter than a club.
        if (aspect < 0.12 || aspect > 0.85) continue;
        const score = hits * (0.4 + aspect) * (len / U);
        if (!best || score > best.score) {
          best = { score, ang: Math.atan2(sy, sx), len, width, aspect, hits };
        }
      }
    }
    if (!best || best.score < 3.2) return { found: false, conf: 0 };

    // Face openness: a paddle seen face-on is about half as wide as it is long.
    const open = Math.max(0, Math.min(1, best.aspect / (PADDLE_WID / PADDLE_LEN)));
    const conf = Math.max(0, Math.min(1, (best.score - 3.2) / 8));
    return {
      found: conf >= 0.28,
      conf,
      x: hx + Math.cos(best.ang) * best.len * 0.55,
      y: hy + Math.sin(best.ang) * best.len * 0.55,
      angle: best.ang,
      length: best.len,
      width: best.width,
      open,
      source: conf >= 0.28 ? 'measured' : 'estimated'
    };
  }

  function wrapPi(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }
  function angDiff(a, b) {
    let d = wrapPi(a - b);
    if (d > Math.PI / 2) d -= Math.PI;
    if (d < -Math.PI / 2) d += Math.PI;
    return d;
  }

  /* Smooth confident frames and mark the rest as estimated. */
  function smoothTrack(frames, times) {
    const T = frames.length;
    const angle = new Float64Array(T), open = new Float64Array(T), conf = new Float64Array(T);
    const found = new Uint8Array(T), x = new Float64Array(T), y = new Float64Array(T);
    let last = null;
    for (let i = 0; i < T; i++) {
      const f = frames[i];
      if (f && f.found) {
        if (last) {
          const d = angDiff(f.angle, last.angle);
          angle[i] = last.angle + d * 0.45;
          open[i] = last.open * 0.55 + f.open * 0.45;
          x[i] = last.x * 0.4 + f.x * 0.6;
          y[i] = last.y * 0.4 + f.y * 0.6;
        } else {
          angle[i] = f.angle; open[i] = f.open; x[i] = f.x; y[i] = f.y;
        }
        conf[i] = f.conf; found[i] = 1;
        last = { angle: angle[i], open: open[i], x: x[i], y: y[i] };
      } else if (last && i > 0 && found[i - 1] && (times[i] - times[i - 1]) < 0.08) {
        // Carry a confident pose across a single missed frame, then drop back to the hand.
        angle[i] = last.angle; open[i] = last.open; x[i] = last.x; y[i] = last.y;
        conf[i] = Math.max(0, conf[i - 1] - 0.25); found[i] = conf[i] >= 0.28 ? 1 : 0;
        if (!found[i]) last = null;
      } else {
        last = null;
      }
    }
    let n = 0; for (let i = 0; i < T; i++) n += found[i];
    return { angle, open, conf, found, x, y, coverage: T ? n / T : 0 };
  }

  /* Lift a measured 2D paddle into the figure's 3D frame.
     grip: [x,y,z] of the hand, scale: metres per pixel, cam: rough camera axes. */
  function lift(meas, grip, metresPerPx) {
    const lenM = PADDLE_LEN;
    const dir2 = [Math.cos(meas.angle), Math.sin(meas.angle)];
    // Apparent length shorter than the hand-to-tip scale means the paddle points toward or away from the camera.
    const apparent = Math.max(1e-3, meas.length * metresPerPx);
    const foreshort = Math.max(-0.85, Math.min(0.85, Math.sqrt(Math.max(0, 1 - Math.min(1, apparent / lenM) ** 2))));
    const shaft = [dir2[0], -dir2[1], foreshort];
    const sl = Math.hypot(shaft[0], shaft[1], shaft[2]) || 1;
    shaft[0] /= sl; shaft[1] /= sl; shaft[2] /= sl;
    // Face normal: perpendicular to the shaft in the picture, tipped by how open the face is.
    const side = [-dir2[1], -dir2[0], 0];
    const face = [
      side[0] * meas.open,
      side[1] * meas.open,
      (meas.open >= 0.5 ? 1 : -1) * Math.sqrt(Math.max(0, 1 - meas.open * meas.open))
    ];
    // Keep the face perpendicular to the shaft.
    const d = face[0] * shaft[0] + face[1] * shaft[1] + face[2] * shaft[2];
    face[0] -= d * shaft[0]; face[1] -= d * shaft[1]; face[2] -= d * shaft[2];
    const fl = Math.hypot(face[0], face[1], face[2]) || 1;
    face[0] /= fl; face[1] /= fl; face[2] /= fl;
    const across = [
      shaft[1] * face[2] - shaft[2] * face[1],
      shaft[2] * face[0] - shaft[0] * face[2],
      shaft[0] * face[1] - shaft[1] * face[0]
    ];
    return {
      position: [grip[0] + shaft[0] * 0.06, grip[1] + shaft[1] * 0.06, grip[2] + shaft[2] * 0.06],
      shaft, face, across, measured: true
    };
  }

  const api = { PADDLE_LEN, PADDLE_WID, toGray, findFrame, smoothTrack, lift };
  root.PaddleTrack = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
