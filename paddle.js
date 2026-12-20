/* Pickleball paddle finder and 3D pose. Pure functions, no DOM.
   The older experiments failed for concrete reasons:
   - experiments/club.js scores rays leaving the hand. A paddle is a wide face, not a thin
     club, so the score locks onto the forearm, court lines, or motion smear. It returns only
     a 2D angle, never the face direction, and a still paddle has little motion evidence.
   - experiments/paddle_proto.py needs a quiet background and a blob that does not touch the
     body. The hand mask covers the grip, motion blur breaks the fill test, and a face seen
     edge-on is rejected as too thin. It also never runs in the browser.
   This tracker uses the tracked hand as a prior, looks for a paddle-sized face or edge near
   that hand, estimates face-on amount from the apparent width, and smooths the result.
   poseFromMeasure lifts that picture cue into the figure frame: x right, y up, z toward the
   camera. poseFromHand seats the paddle in the palm along the forearm when the finder is
   not confident. */
(function (root) {
  const PADDLE_LEN = 0.40;   // metres, typical paddle
  const PADDLE_WID = 0.20;
  const GRIP_CENTRE = 0.065; // metres from the butt to the middle of the grip
  const PALM_ALONG = 0.07;   // metres from the wrist to the middle of the palm

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = a => Math.hypot(a[0], a[1], a[2]);
  const unit = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const perp = (a, u) => sub(a, scale(u, dot(a, u)));
  const mid = (a, b) => scale(add(a, b), 0.5);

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
        let lenPx = 0, wide = 0, hits = 0, miss = 0;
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
          if (rowN && row / rowN >= 0.28) { hits++; miss = 0; lenPx = r; wide += half; }
          else if (++miss > 3) break;
        }
        if (lenPx < minLen || hits < 4) continue;
        const width = (wide / hits) * 2;
        const aspect = width / Math.max(1, lenPx);
        // A paddle face is wider than a forearm and shorter than a club.
        if (aspect < 0.12 || aspect > 0.85) continue;
        const score = hits * (0.4 + aspect) * (lenPx / U);
        if (!best || score > best.score) {
          best = { score, ang: Math.atan2(sy, sx), len: lenPx, width, aspect, hits };
        }
      }
    }
    if (!best || best.score < 3.2) return { found: false, conf: 0 };

    // Face-on amount: a paddle seen face-on is about half as wide as it is long.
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
    const length = new Float64Array(T), width = new Float64Array(T);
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
          length[i] = last.length * 0.4 + (f.length || last.length) * 0.6;
          width[i] = last.width * 0.4 + (f.width || last.width) * 0.6;
        } else {
          angle[i] = f.angle; open[i] = f.open; x[i] = f.x; y[i] = f.y;
          length[i] = f.length || 0; width[i] = f.width || 0;
        }
        conf[i] = f.conf; found[i] = 1;
        last = { angle: angle[i], open: open[i], x: x[i], y: y[i], length: length[i], width: width[i] };
      } else if (last && i > 0 && found[i - 1] && (times[i] - times[i - 1]) < 0.08) {
        // Carry a confident pose across a single missed frame, then drop back to the hand.
        angle[i] = last.angle; open[i] = last.open; x[i] = last.x; y[i] = last.y;
        length[i] = last.length; width[i] = last.width;
        conf[i] = Math.max(0, conf[i - 1] - 0.25); found[i] = conf[i] >= 0.28 ? 1 : 0;
        if (!found[i]) last = null;
      } else {
        last = null;
      }
    }
    let n = 0; for (let i = 0; i < T; i++) n += found[i];
    return { angle, open, conf, found, x, y, length, width, coverage: T ? n / T : 0 };
  }

  /* Figure frame: x right, y up, z toward the camera.
     Picture frame: x right, y down. World landmarks use y down and z away from the camera,
     and the figure already flips those, so a picture direction (dx, dy) maps to (dx, -dy). */
  function pictureShaft(angle, inPlane, depth) {
    return unit([Math.cos(angle) * inPlane, -Math.sin(angle) * inPlane, depth]);
  }

  function palmNormal(hand) {
    const knuckles = mid(hand.index, hand.pinky);
    const along = unit(sub(knuckles, hand.wrist));
    let across = sub(hand.index, hand.pinky);
    across = perp(across, along);
    if (len(across) < 1e-6) across = [1, 0, 0];
    else across = unit(across);
    return unit(cross(along, across));
  }

  function handAxes(hand) {
    const knuckles = mid(hand.index, hand.pinky);
    const handDir = unit(sub(knuckles, hand.wrist));
    const forearm = unit(sub(hand.wrist, hand.elbow));
    return { knuckles, handDir, forearm, palm: palmNormal(hand) };
  }

  function faceFromShaft(shaft, faceOn, palm) {
    const cam = [0, 0, 1];
    let towardCam = perp(cam, shaft);
    const camAmt = len(towardCam);
    towardCam = camAmt > 1e-5 ? unit(towardCam) : [0, 1, 0];
    if (dot(towardCam, palm) < 0) towardCam = scale(towardCam, -1);

    let fromPalm = perp(palm, shaft);
    fromPalm = len(fromPalm) > 1e-5 ? unit(fromPalm) : towardCam;
    if (dot(fromPalm, palm) < 0) fromPalm = scale(fromPalm, -1);

    // Face-on: the face looks toward the camera, signed by the palm.
    // Edge-on, or shaft along the camera: the palm sets open (up) versus closed (down).
    const wCam = clamp(faceOn, 0, 1) * camAmt;
    const wPalm = (1 - clamp(faceOn, 0, 1)) + (1 - camAmt);
    let face = add(scale(towardCam, wCam), scale(fromPalm, wPalm));
    if (len(face) < 1e-5) face = fromPalm;
    face = unit(perp(face, shaft));
    if (dot(face, palm) < 0) face = scale(face, -1);
    return face;
  }

  function packPose(origin, shaft, face, measured) {
    face = unit(perp(face, shaft));
    const across = unit(cross(face, shaft));
    face = unit(cross(shaft, across));
    const grip = add(origin, scale(shaft, GRIP_CENTRE));
    return { origin, grip, shaft, face, across, measured: !!measured };
  }

  function defaultHand(grip) {
    return {
      wrist: grip,
      elbow: [grip[0], grip[1] - 0.25, grip[2]],
      index: [grip[0] + 0.025, grip[1] + 0.07, grip[2]],
      pinky: [grip[0] - 0.025, grip[1] + 0.065, grip[2]]
    };
  }

  /* Seat the paddle in the palm, shaft continuing the forearm and hand. */
  function poseFromHand(hand) {
    const ax = handAxes(hand);
    const shaft = unit(add(scale(ax.forearm, 0.62), scale(ax.handDir, 0.38)));
    const face = faceFromShaft(shaft, 0.35, ax.palm);
    const palm = add(hand.wrist, scale(ax.handDir, PALM_ALONG));
    const origin = sub(palm, scale(shaft, GRIP_CENTRE));
    return packPose(origin, shaft, face, false);
  }

  /* Lift a measured picture paddle into the figure frame and seat the grip in the palm.
     meas: angle (picture, y down), length and width in the same pixels as metresPerPx, open 0..1.
     Depth comes from apparent length versus a 40 cm paddle, signed by the forearm. */
  function poseFromMeasure(meas, hand, metresPerPx) {
    const ax = handAxes(hand);
    const mpp = Math.max(1e-6, metresPerPx || 0.004);
    const expectedPx = PADDLE_LEN / mpp;
    const apparent = Math.max(1, meas.length || expectedPx);
    const inPlane = clamp(apparent / expectedPx, 0.12, 1);
    const depthMag = Math.sqrt(Math.max(0, 1 - inPlane * inPlane));
    const toward = ax.forearm[2] * 0.7 + ax.handDir[2] * 0.3;
    const depthSign = toward >= 0 ? 1 : -1;
    const shaft = pictureShaft(meas.angle || 0, inPlane, depthSign * depthMag);
    const faceOn = meas.open == null ? 0.7 : meas.open;
    const face = faceFromShaft(shaft, faceOn, ax.palm);
    const palm = add(hand.wrist, scale(ax.handDir, PALM_ALONG));
    const origin = sub(palm, scale(shaft, GRIP_CENTRE));
    return packPose(origin, shaft, face, true);
  }

  /* Kept for older callers. Prefer poseFromMeasure. */
  function lift(meas, grip, metresPerPx, hand) {
    const pose = poseFromMeasure(meas, hand || defaultHand(grip), metresPerPx);
    return {
      position: pose.origin,
      grip: pose.grip,
      shaft: pose.shaft,
      face: pose.face,
      across: pose.across,
      measured: true
    };
  }

  /* Build a picture-space paddle track from the tracked hand, for the example clip. */
  function synthFromTrack(tr, side) {
    const wr = side === 0 ? 15 : 16, el = side === 0 ? 13 : 14;
    const frames = [];
    for (let i = 0; i < tr.T; i++) {
      const hx = tr.joints[wr].x[i], hy = tr.joints[wr].y[i];
      const ex = tr.joints[el] ? tr.joints[el].x[i] : hx, ey = tr.joints[el] ? tr.joints[el].y[i] : hy + 20;
      const ang = Math.atan2(hy - ey, hx - ex);
      const length = Math.max(18, tr.torso * (PADDLE_LEN / 0.5));
      frames.push({
        found: true, conf: 0.55, angle: ang, length, width: length * 0.48, open: 0.8,
        x: hx + Math.cos(ang) * length * 0.55, y: hy + Math.sin(ang) * length * 0.55
      });
    }
    const track = smoothTrack(frames, tr.times);
    track.example = true;
    return track;
  }

  const api = {
    PADDLE_LEN, PADDLE_WID, GRIP_CENTRE, PALM_ALONG,
    toGray, findFrame, smoothTrack, lift, poseFromMeasure, poseFromHand, synthFromTrack, pictureShaft
  };
  root.PaddleTrack = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
