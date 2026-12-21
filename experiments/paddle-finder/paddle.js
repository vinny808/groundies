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

  function pix(gray, rgb, w, h, x, y) {
    const ix = x | 0, iy = y | 0;
    if (ix < 1 || iy < 1 || ix >= w - 1 || iy >= h - 1) return null;
    if (rgb) {
      const i = (iy * w + ix) * 4;
      return [rgb[i], rgb[i + 1], rgb[i + 2]];
    }
    const g = gray[iy * w + ix];
    return [g, g, g];
  }
  function cdist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
  function isSkin(c) {
    return c && c[0] > 95 && c[1] > 40 && c[2] > 20 && c[0] > c[1] && c[1] > c[2] && (c[0] - c[2]) > 28 && (c[0] - c[1]) < 95;
  }
  function angDiff2(a, b) {
    let d = a - b;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return d;
  }

  /* Hand prior in working-picture pixels. torso is the shoulder-to-hip length in the same pixels.
     Optional elbow (ex, ey) stops the search walking back up the arm. Optional rgba lets the
     search use colour, which separates a paddle from a court line or a shirt edge. */
  function isPinkEdge(c) {
    return c && c[0] > 150 && c[2] > 90 && c[0] > c[1] + 40 && c[2] > c[1] + 15;
  }
  function isPaddleFace(c) {
    if (!c) return false;
    const mx = Math.max(c[0], c[1], c[2]), mn = Math.min(c[0], c[1], c[2]);
    return mx < 165 && mn > 55 && mx - mn < 32;
  }

  /* Remeasure the visible outline along a found shaft. A face toward the camera is wide
     and shows the face colour inside a coloured edge. An edge-on face is a thin strip. */
  function outlineAlong(gray, rgb, w, h, hx, hy, ang, U) {
    const dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
    const widths = [], spans = [];
    let far = 0, miss = 0, seen = false, edgeRows = 0, faceRows = 0;
    for (let r = 0.08 * U; r <= 1.2 * U; r += 2) {
      const cx = hx + dx * r, cy = hy + dy * r;
      let left = 0, right = 0, edge = 0, face = 0, contrast = 0;
      const bg = pix(gray, rgb, w, h, cx + nx * 0.34 * U, cy + ny * 0.34 * U);
      for (let k = -0.32 * U; k <= 0.32 * U; k += 1) {
        const v = pix(gray, rgb, w, h, cx + nx * k, cy + ny * k);
        if (!v) continue;
        const pink = rgb && isPinkEdge(v);
        const facePx = rgb && isPaddleFace(v);
        const hit = pink || facePx || (bg && cdist(v, bg) > 34);
        if (!hit) continue;
        if (k < left) left = k;
        if (k > right) right = k;
        if (pink) edge++;
        else if (facePx) face++;
        else contrast++;
      }
      const span = right - left;
      if (span >= 3 && (edge + face + contrast) >= 4) {
        seen = true; miss = 0; far = r;
        if (r > 0.22 * U) { widths.push(span); spans.push(r); }
        if (edge >= 2) edgeRows++;
        if (face >= 3) faceRows++;
      } else if (seen && ++miss > 3) break;
      else if (!seen && r > 0.36 * U) break;
    }
    if (!seen || widths.length < 4) return null;
    widths.sort((a, b) => a - b);
    const width = widths[Math.floor(widths.length / 2)];
    const length = far;
    const aspect = width / Math.max(1, length);
    // Wide face, or a coloured rim around a visible face: the face is toward the camera.
    let open = clamp((aspect - 0.16) / 0.36, 0, 1);
    if (edgeRows >= 4 && faceRows >= 3 && aspect > 0.34) open = Math.max(open, 0.82);
    if (aspect < 0.22 && faceRows < 2) open = Math.min(open, 0.22);
    return { length, width, open, aspect, clear: edgeRows >= 3 || widths.length >= 6 };
  }

  function findFrame(gray, w, h, prior) {
    const hx = prior.hx, hy = prior.hy, U = Math.max(12, prior.torso || 40);
    const rgb = prior.rgba || null;
    const reach = 1.2 * U;
    if (hx < 2 || hy < 2 || hx > w - 3 || hy > h - 3) return { found: false, conf: 0 };

    const hasElbow = prior.ex != null && prior.ey != null;
    const outAng = hasElbow ? Math.atan2(hy - prior.ey, hx - prior.ex) : 0;
    const NA = 72, STEP = (Math.PI * 2) / NA;
    let best = null;
    for (let a = 0; a < NA; a++) {
      const ang = a * STEP, dx = Math.cos(ang), dy = Math.sin(ang), nx = -dy, ny = dx;
      const away = hasElbow ? Math.cos(angDiff2(ang, outAng)) : 0.35;
      // The paddle continues past the hand. Walking back toward the elbow follows the forearm.
      if (hasElbow && away < -0.15) continue;
      const maxLen = 1.08 * U, minLen = 0.22 * U;
      let lenPx = 0, wide = 0, hits = 0, miss = 0, skin = 0, obj = 0, ended = false, seen = false;
      for (let r = 0.04 * U; r <= maxLen; r += 2) {
        const cx = hx + dx * r, cy = hy + dy * r;
        const bgL = pix(gray, rgb, w, h, cx + nx * 0.24 * U, cy + ny * 0.24 * U);
        const bgR = pix(gray, rgb, w, h, cx - nx * 0.24 * U, cy - ny * 0.24 * U);
        if (!bgL || !bgR) { if (++miss > 2) { ended = true; break; } continue; }
        let row = 0, rowN = 0, half = 0;
        for (let k = -0.17 * U; k <= 0.17 * U; k += 2) {
          const v = pix(gray, rgb, w, h, cx + nx * k, cy + ny * k);
          if (!v) continue;
          rowN++;
          if (Math.min(cdist(v, bgL), cdist(v, bgR)) > 30) {
            row++; obj++;
            if (isSkin(v)) skin++;
            if (Math.abs(k) > half) half = Math.abs(k);
          }
        }
        if (rowN && row / rowN >= 0.32) { seen = true; hits++; miss = 0; lenPx = r; wide += half; }
        else if (!seen) { if (r > 0.30 * U) break; }
        else if (++miss > 2) { ended = true; break; }
      }
      if (lenPx < minLen || hits < 6) continue;
      const width = (wide / hits) * 2;
      const aspect = width / Math.max(1, lenPx);
      // A ball is short and round. A court line is thin and does not end.
      if (aspect < 0.12 || aspect > 0.78) continue;
      const skinFrac = obj ? skin / obj : 1;
      if (skinFrac > 0.55) continue;
      let score = hits * (ended ? 1.35 : 0.4) * (0.35 + Math.min(aspect, 0.55));
      score *= hasElbow ? (0.55 + 0.45 * Math.max(0, away)) : 1;
      score *= (1 - 0.55 * skinFrac);
      if (!ended) score *= 0.55;
      if (!best || score > best.score) best = { score, ang, len: lenPx, width, aspect, hits, ended };
    }
    if (!best || best.score < 16) return { found: false, conf: 0 };

    // Fit the centre line of the object around the winning ray, so the cue follows the face
    // rather than one bright edge.
    const dx = Math.cos(best.ang), dy = Math.sin(best.ang), nx = -dy, ny = dx;
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = 0, far = 0;
    const halfW = Math.max(4, best.width * 0.65);
    for (let r = 0.08 * U; r <= best.len; r += 2) {
      for (let k = -halfW; k <= halfW; k += 2) {
        const x = hx + dx * r + nx * k, y = hy + dy * r + ny * k;
        const v = pix(gray, rgb, w, h, x, y);
        const bg = pix(gray, rgb, w, h, hx + dx * r + nx * (halfW + 0.08 * U), hy + dy * r + ny * (halfW + 0.08 * U));
        if (!v || !bg) continue;
        if (cdist(v, bg) < 28) continue;
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; n++;
        const along = (x - hx) * dx + (y - hy) * dy;
        if (along > far) far = along;
      }
    }
    let ang = best.ang, length = best.len, width = best.width;
    if (n >= 12) {
      const mx = sx / n, my = sy / n;
      const cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
      let fit = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
      // Keep the fitted axis pointing away from the hand, along the ray.
      if (Math.cos(fit) * dx + Math.sin(fit) * dy < 0) fit += Math.PI;
      if (Math.abs(angDiff2(fit, best.ang)) < 0.45) ang = fit;
      if (far > length * 0.7) length = far;
    }
    let aspect = width / Math.max(1, length);
    let open = Math.max(0, Math.min(1, aspect / (PADDLE_WID / PADDLE_LEN)));
    const outline = outlineAlong(gray, rgb, w, h, hx, hy, ang, U);
    if (outline && outline.clear) {
      // The first walk can stop on the dark face. The outline keeps the full length and width.
      if (outline.length > length) length = outline.length;
      width = outline.width;
      aspect = width / Math.max(1, length);
      open = outline.open;
    }
    const conf = Math.max(0, Math.min(1, (best.score - 16) / 36));
    const found = best.ended && best.score >= 20;
    return {
      found,
      conf: found ? conf : 0,
      score: best.score,
      x: hx + Math.cos(ang) * length * 0.55,
      y: hy + Math.sin(ang) * length * 0.55,
      angle: ang,
      length,
      width,
      open,
      source: found ? 'measured' : 'estimated'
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
    const length = new Float64Array(T), width = new Float64Array(T), hand = new Int16Array(T);
    hand.fill(-1);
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
        conf[i] = f.conf; found[i] = 1; hand[i] = f.hand == null ? -1 : f.hand;
        last = { angle: angle[i], open: open[i], x: x[i], y: y[i], length: length[i], width: width[i], hand: hand[i] };
      } else if (last && i > 0 && found[i - 1] && (times[i] - times[i - 1]) < 0.08) {
        // Carry a confident pose across a single missed frame, then drop back to the hand.
        angle[i] = last.angle; open[i] = last.open; x[i] = last.x; y[i] = last.y;
        length[i] = last.length; width[i] = last.width; hand[i] = last.hand;
        conf[i] = Math.max(0, conf[i - 1] - 0.25); found[i] = conf[i] >= 0.28 ? 1 : 0;
        if (!found[i]) last = null;
      } else {
        last = null;
      }
    }
    let n = 0; for (let i = 0; i < T; i++) n += found[i];
    let left = 0, right = 0;
    for (let i = 0; i < T; i++) { if (hand[i] === 15) left++; else if (hand[i] === 16) right++; }
    const held = right > left ? 16 : left > right ? 15 : -1;
    return { angle, open, conf, found, x, y, length, width, hand, held, coverage: T ? n / T : 0 };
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

  function faceTowardCamera(shaft, palm) {
    let face = perp([0, 0, 1], shaft);
    if (len(face) < 1e-4) face = perp(palm, shaft);
    if (len(face) < 1e-5) face = [0, 0, 1];
    face = unit(face);
    if (face[2] < 0) face = scale(face, -1);
    return face;
  }
  function faceEdgeOn(shaft, palm) {
    let face = cross(shaft, [0, 0, 1]);
    if (len(face) < 1e-4) face = perp(palm, shaft);
    if (len(face) < 1e-5) face = [1, 0, 0];
    face = unit(face);
    if (dot(face, palm) < 0) face = scale(face, -1);
    return face;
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

  /* Seat the paddle in the palm. The shaft follows the hand more than the forearm,
     because a held paddle continues past the knuckles rather than staying on the arm. */
  function poseFromHand(hand) {
    const ax = handAxes(hand);
    const shaft = unit(add(scale(ax.forearm, 0.28), scale(ax.handDir, 0.72)));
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
    let shaft = pictureShaft(meas.angle || 0, inPlane, depthSign * depthMag);
    const faceOn = meas.open == null ? 0.7 : meas.open;
    const aspect = meas.width && meas.length ? meas.width / Math.max(1, meas.length) : 0;
    // A wide outline means the face is toward the camera, so the shaft is not pointing at it.
    // Do not invent depth from a short walk, and do not let the palm turn that face edge-on.
    if (faceOn >= 0.6 && aspect >= 0.32) shaft = pictureShaft(meas.angle || 0, 1, 0);
    const thin = aspect > 0 && aspect < 0.24 && faceOn <= 0.35;
    const face = faceOn >= 0.55 ? faceTowardCamera(shaft, ax.palm)
      : thin ? faceEdgeOn(shaft, ax.palm)
      : faceFromShaft(shaft, faceOn, ax.palm);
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
