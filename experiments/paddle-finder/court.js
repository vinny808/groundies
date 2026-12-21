/* Court placement. Pure functions, no DOM.
   A phone video rarely shows enough of a pickleball court for the lines to be trusted: the
   player covers the near lines, the far lines are thin, and many clips are filmed off-court.
   detectLines looks for long bright edges and reports reliable only when a court-like set of
   lines is actually present. Otherwise placement uses the player's feet in the picture. */
(function (root) {
  const COURT = { width: 6.10, length: 13.41, kitchen: 2.13, net: 0 };

  function toGray(rgba, w, h) {
    const g = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return g;
  }

  function detectLines(gray, w, h) {
    // Coarse Hough on bright, thin edges. Working size is the caller's gray image.
    const edges = [];
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, v = gray[i];
      if (v < 140) continue;
      const dx = Math.abs(gray[i + 1] - v) + Math.abs(gray[i - 1] - v), dy = Math.abs(gray[i + w] - v) + Math.abs(gray[i - w] - v);
      if (dx + dy < 40) continue;
      edges.push(x, y);
    }
    const votes = new Map();
    const nEdge = edges.length / 2;
    const step = Math.max(1, Math.floor(nEdge / 800));
    const rhoMax = Math.ceil(Math.hypot(w, h)) + 2;
    for (let e = 0; e < nEdge; e += step) {
      const x = edges[e * 2], y = edges[e * 2 + 1];
      for (let a = 0; a < 36; a++) {
        const th = a * Math.PI / 36, rho = Math.round(x * Math.cos(th) + y * Math.sin(th));
        const key = a * (rhoMax * 2 + 1) + (rho + rhoMax);
        votes.set(key, (votes.get(key) || 0) + 1);
      }
    }
    const lines = [];
    const need = Math.max(8, Math.round(Math.min(w, h) * 0.08));
    for (const [key, v] of votes) if (v >= need) {
      const stride = rhoMax * 2 + 1, a = Math.floor(key / stride), rho = (key % stride) - rhoMax;
      lines.push({ angle: a * Math.PI / 36, rho, votes: v });
    }
    lines.sort((a, b) => b.votes - a.votes);
    const top = lines.slice(0, 12);
    const horiz = top.filter(l => Math.abs(Math.sin(l.angle)) > 0.75).length;
    const vert = top.filter(l => Math.abs(Math.cos(l.angle)) > 0.75).length;
    // Need several long lines in both directions before treating the court as measured.
    const reliable = top.length >= 6 && horiz >= 2 && vert >= 2 && nEdge > 80;
    return { reliable, lines: top, edges: nEdge, horiz, vert };
  }

  /* Place the player from the feet in the picture. x/z are metres on the court, origin at the centre.
     Apparent body height sets depth when no court lines are trusted. */
  function placeFromFeet(feetX, feetY, frameW, frameH, bodyPx, court) {
    const nx = frameW ? feetX / frameW : 0.5;
    const ny = frameH ? feetY / frameH : 0.7;
    const height = Math.max(20, bodyPx || frameH * 0.45);
    // Sideways: picture centre is the middle of the near court.
    const x = (nx - 0.5) * COURT.width * 0.85;
    // Depth: feet lower in the picture, or a taller figure, means closer to the near baseline.
    const near = Math.max(0, Math.min(1, (ny - 0.35) / 0.55));
    const size = Math.max(0, Math.min(1, (height / frameH - 0.25) / 0.5));
    const depth = 0.55 * near + 0.45 * size;
    const z = -COURT.length * 0.5 + 1.2 + depth * (COURT.kitchen + 1.4);
    const src = court && court.reliable ? 'court' : 'feet';
    if (src === 'court' && court.lines && court.lines.length) {
      // Lines were seen, but without a full homography the feet remain the position cue.
      // Shift slightly toward the detected court centre so the player is not glued to the picture centre.
      const mid = court.lines.reduce((s, l) => s + l.rho, 0) / court.lines.length;
      return { x: x + Math.max(-0.4, Math.min(0.4, (mid / Math.max(frameW, 1)) * 0.15)), z, source: 'court-feet' };
    }
    return { x, z, source: 'feet' };
  }

  function placeTrack(track, court) {
    const T = track.T, x = new Float64Array(T), z = new Float64Array(T);
    const feet = track.feet, W = track.W, H = track.H;
    let source = 'feet';
    for (let i = 0; i < T; i++) {
      const body = track.feetSeen ? Math.abs((track.joints[0] ? track.joints[0].y[i] : feet.y[i] - track.torso * 2.2) - feet.y[i]) : track.torso * 2.4;
      const p = placeFromFeet(feet.x[i], feet.y[i], W, H, body, court);
      x[i] = p.x; z[i] = p.z; source = p.source;
    }
    // Light smoothing so the figure does not jitter.
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 1; i < T - 1; i++) { x[i] = (x[i - 1] + x[i] + x[i + 1]) / 3; z[i] = (z[i - 1] + z[i] + z[i + 1]) / 3; }
    }
    return { x, z, source, courtReliable: !!(court && court.reliable) };
  }

  const api = { COURT, toGray, detectLines, placeFromFeet, placeTrack };
  root.CourtPlace = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
