/* Labels JSON helpers. Same file as pipeline/labels/pro_doubles_33s.json, with optional extra fields.
   Works in the browser (window.LabelSchema) and in Node (module.exports). */
(function (root) {
  const SHOTS = ['drive', 'dink', 'drop', 'lob', 'volley', 'overhead', 'smash', 'serve', 'other'];
  const WINGS = ['forehand', 'backhand', 'unknown'];
  const PLAYERS = ['near', 'far', 'left', 'right'];

  function slug(name) {
    return String(name || 'clip').replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_|_$/g, '').toLowerCase() || 'clip';
  }

  function noteForHit(h) {
    const bits = [h.shot, h.wing && h.wing !== 'unknown' ? h.wing : '', h.player].filter(Boolean);
    return bits.join(', ') || h.note || '';
  }

  function noteForAngle(a) {
    const open = a.open_closed || (a.face_deg > 0 ? 'open' : a.face_deg < 0 ? 'closed' : 'flat');
    const deg = Math.abs(a.degrees != null ? a.degrees : a.face_deg || 0);
    const still = a.held_still === false ? '' : ', held still';
    return (open === 'flat' ? 'flat 0 degrees' : open + ' ' + deg + ' degrees') + still;
  }

  function signedFace(openClosed, degrees) {
    const d = Math.abs(Number(degrees) || 0);
    if (openClosed === 'closed') return -d;
    if (openClosed === 'flat') return 0;
    return d;
  }

  function emptyDoc(meta) {
    meta = meta || {};
    return {
      schema: 2,
      clip: meta.clip || '',
      video: meta.video || '',
      fps: meta.fps || 30,
      labelled_by: meta.labelled_by || '',
      hits: [],
      not_hits: [],
      paddle_angles: [],
      caveat: meta.caveat || '',
      tolerance_frames: meta.tolerance_frames != null ? meta.tolerance_frames : 6
    };
  }

  function normalizeHit(h) {
    const frame = Number(h.frame);
    const out = { frame: frame };
    if (h.player) out.player = String(h.player);
    if (h.wing) out.wing = String(h.wing);
    if (h.shot) out.shot = String(h.shot);
    out.note = h.note || noteForHit(out);
    return out;
  }

  function normalizeAngle(a) {
    const frame = Number(a.frame);
    let face = a.face_deg;
    if (face == null && (a.open_closed || a.degrees != null)) face = signedFace(a.open_closed, a.degrees);
    face = Number(face) || 0;
    const openClosed = a.open_closed || (face > 0 ? 'open' : face < 0 ? 'closed' : 'flat');
    const degrees = a.degrees != null ? Math.abs(Number(a.degrees)) : Math.abs(face);
    const out = {
      frame: frame,
      face_deg: face,
      open_closed: openClosed,
      degrees: degrees,
      held_still: a.held_still !== false
    };
    if (a.player) out.player = String(a.player);
    out.note = a.note || noteForAngle(out);
    return out;
  }

  function fromJSON(raw) {
    const src = typeof raw === 'string' ? JSON.parse(raw) : raw;
    if (!src || typeof src !== 'object') throw new Error('Labels file is not a JSON object');
    const doc = emptyDoc(src);
    doc.clip = src.clip || '';
    doc.video = src.video || '';
    doc.fps = src.fps || 30;
    doc.labelled_by = src.labelled_by || '';
    doc.caveat = src.caveat || '';
    doc.tolerance_frames = src.tolerance_frames != null ? src.tolerance_frames : 6;
    doc.hits = (src.hits || []).map(normalizeHit);
    doc.not_hits = (src.not_hits || []).map(h => ({ frame: Number(h.frame), note: h.note || '' }));
    doc.paddle_angles = (src.paddle_angles || []).map(normalizeAngle);
    if (src.schema) doc.schema = src.schema;
    return doc;
  }

  function toJSON(doc) {
    const out = {
      clip: doc.clip || '',
      labelled_by: doc.labelled_by || '',
      hits: (doc.hits || []).map(normalizeHit),
      not_hits: (doc.not_hits || []).map(h => ({ frame: Number(h.frame), note: h.note || '' })),
      caveat: doc.caveat || 'Only moments that were marked are listed. A hit that was never marked is not in this file.',
      tolerance_frames: doc.tolerance_frames != null ? doc.tolerance_frames : 6
    };
    if (doc.video) out.video = doc.video;
    if (doc.fps) out.fps = doc.fps;
    if (doc.paddle_angles && doc.paddle_angles.length) {
      out.schema = 2;
      out.paddle_angles = doc.paddle_angles.map(normalizeAngle);
    } else if (doc.schema) {
      out.schema = doc.schema;
    }
    return out;
  }

  function stringify(doc) {
    return JSON.stringify(toJSON(doc), null, 1) + '\n';
  }

  const api = { SHOTS, WINGS, PLAYERS, slug, emptyDoc, fromJSON, toJSON, stringify, normalizeHit, normalizeAngle, signedFace, noteForHit, noteForAngle };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LabelSchema = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
