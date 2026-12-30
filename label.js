/* Labelling page: load a local video, step frames, mark hits and paddle angles, download JSON. */
(function () {
  const $ = id => document.getElementById(id);
  const S = window.LabelSchema;
  const vid = $('vid');
  const overlay = $('overlay');
  const st = {
    file: null, url: null, fps: 30, frame: 0, frames: 0, playing: false,
    zoom: 1, panX: 0, panY: 0, drag: null, seeking: false, pending: null,
    doc: S.emptyDoc()
  };

  function showMsg(text) { $('msg').hidden = !text; $('msg').textContent = text || ''; }
  function showOk(text) { $('ok').hidden = !text; $('ok').textContent = text || ''; if (text) setTimeout(() => { if ($('ok').textContent === text) showOk(''); }, 2500); }

  function player() { return (document.querySelector('input[name=player]:checked') || {}).value || 'near'; }
  function wing() { return (document.querySelector('input[name=wing]:checked') || {}).value || 'unknown'; }
  function face() { return (document.querySelector('input[name=face]:checked') || {}).value || 'open'; }

  function storageKey() {
    if (!st.file) return null;
    return 'groundies-labels:' + st.file.name + ':' + st.file.size;
  }

  function saveLocal() {
    const k = storageKey(); if (!k) return;
    try { localStorage.setItem(k, S.stringify(currentDoc())); } catch (e) {}
  }

  function currentDoc() {
    const fps = Number($('fps').value) || 30;
    const name = st.file ? st.file.name : (st.doc.video || '');
    const w = vid.videoWidth || 0, h = vid.videoHeight || 0;
    const who = $('who').value.trim();
    const when = new Date().toISOString().slice(0, 10);
    st.doc.video = name;
    st.doc.fps = fps;
    st.doc.clip = $('clipNote').value.trim() || (name + (w ? ', ' + w + 'x' + h : '') + ' at ' + fps + ' frames a second (video not in this repo)');
    st.doc.labelled_by = who ? (who + ', ' + when) : (st.doc.labelled_by || when);
    st.doc.hits.sort((a, b) => a.frame - b.frame);
    st.doc.not_hits.sort((a, b) => a.frame - b.frame);
    st.doc.paddle_angles.sort((a, b) => a.frame - b.frame);
    return st.doc;
  }

  function frameCount() {
    const fps = Number($('fps').value) || 30;
    if (!vid.duration || !isFinite(vid.duration)) return 0;
    return Math.max(1, Math.round(vid.duration * fps));
  }

  function timeFor(frame) {
    const fps = Number($('fps').value) || 30;
    const t = (frame + 0.5) / fps;
    const end = Math.max(0, (vid.duration || 0) - 1e-3);
    return Math.max(0, Math.min(end, t));
  }

  function drawOverlay() {
    const c = overlay, ctx = c.getContext('2d');
    const W = c.clientWidth, H = c.clientHeight;
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    ctx.clearRect(0, 0, W, H);
    const marks = [];
    st.doc.hits.forEach(h => { if (h.frame === st.frame) marks.push('HIT'); });
    st.doc.paddle_angles.forEach(a => { if (a.frame === st.frame) marks.push(a.note || 'ANGLE'); });
    st.doc.not_hits.forEach(n => { if (n.frame === st.frame) marks.push('NOT A HIT'); });
    if (marks.length) {
      ctx.fillStyle = 'rgba(11,16,14,.82)';
      ctx.fillRect(8, H - 36, Math.min(W - 16, 12 + marks.join(' · ').length * 8), 26);
      ctx.fillStyle = '#e6ece7';
      ctx.font = '600 13px "Public Sans", sans-serif';
      ctx.fillText(marks.join(' · '), 14, H - 18);
    }
  }

  function applyZoom() {
    const z = st.zoom;
    vid.style.transform = 'translate(' + st.panX + 'px,' + st.panY + 'px) scale(' + z + ')';
    vid.style.transformOrigin = 'center center';
  }

  function syncUi() {
    $('frameBadge').textContent = 'Frame ' + st.frame;
    $('scrub').max = Math.max(0, st.frames - 1);
    $('scrub').value = st.frame;
    const t = st.frames ? (st.frame / (Number($('fps').value) || 30)) : 0;
    $('timeLine').textContent = t.toFixed(2) + ' s · frame ' + st.frame + ' of ' + Math.max(0, st.frames - 1);
    $('play').textContent = st.playing ? 'Pause' : 'Play';
    drawOverlay();
    renderLists();
    $('preview').textContent = S.stringify(currentDoc());
  }

  function seekFrame(frame) {
    st.frames = frameCount();
    st.frame = Math.max(0, Math.min(Math.max(0, st.frames - 1), frame | 0));
    const t = timeFor(st.frame);
    if (Math.abs((vid.currentTime || 0) - t) < 1e-3 && !vid.seeking) { syncUi(); return; }
    st.seeking = true;
    vid.pause(); st.playing = false;
    vid.currentTime = t;
  }

  vid.addEventListener('seeked', () => { st.seeking = false; syncUi(); if (st.pending != null) { const n = st.pending; st.pending = null; seekFrame(n); } });
  vid.addEventListener('loadedmetadata', () => {
    st.frames = frameCount();
    if (vid.videoWidth && vid.videoHeight) $('stage').style.aspectRatio = vid.videoWidth + ' / ' + vid.videoHeight;
    seekFrame(st.frame);
  });

  function loadVideo(file) {
    if (st.url) URL.revokeObjectURL(st.url);
    st.file = file;
    st.url = URL.createObjectURL(file);
    vid.src = st.url;
    $('fileLabel').textContent = file.name;
    $('setupCard').hidden = true;
    $('workCard').hidden = false;
    $('listCard').hidden = false;
    $('dock').hidden = false;
    const saved = storageKey() && localStorage.getItem(storageKey());
    if (saved) {
      try { st.doc = S.fromJSON(saved); showOk('Restored marks saved on this phone.'); } catch (e) { st.doc = S.emptyDoc(); }
    } else {
      st.doc = S.emptyDoc({ video: file.name, fps: Number($('fps').value) || 30 });
    }
    if (st.doc.fps) $('fps').value = String(st.doc.fps);
    if (st.doc.labelled_by) $('who').value = st.doc.labelled_by.replace(/, \d{4}-\d{2}-\d{2}$/, '');
    if (st.doc.clip) $('clipNote').value = st.doc.clip;
    st.frame = 0; st.zoom = 1; st.panX = 0; st.panY = 0; applyZoom();
    showMsg('');
  }

  $('file').addEventListener('change', e => { const f = e.target.files[0]; if (f) loadVideo(f); });
  $('changeVideo').onclick = () => { $('setupCard').hidden = false; $('file').click(); };
  $('labelsFile').addEventListener('change', async e => {
    const f = e.target.files[0]; if (!f) return;
    try {
      st.doc = S.fromJSON(await f.text());
      $('labelsLabel').textContent = f.name;
      if ($('labelsLabelWork')) $('labelsLabelWork').textContent = f.name;
      if (st.doc.fps) $('fps').value = String(st.doc.fps);
      if (st.doc.clip) $('clipNote').value = st.doc.clip;
      $('listCard').hidden = false;
      $('dock').hidden = false;
      if (!$('workCard').hidden) { renderLists(); syncUi(); saveLocal(); }
      else { $('preview').textContent = S.stringify(st.doc); }
      showOk('Loaded ' + (st.doc.hits.length) + ' hits from ' + f.name);
    } catch (err) { showMsg('That labels file could not be read.'); }
  });

  $('fps').addEventListener('change', () => { st.frames = frameCount(); seekFrame(st.frame); saveLocal(); });
  $('who').addEventListener('input', saveLocal);
  $('clipNote').addEventListener('input', () => { saveLocal(); $('preview').textContent = S.stringify(currentDoc()); });

  $('scrub').addEventListener('input', e => seekFrame(Number(e.target.value)));
  $('back1').onclick = () => seekFrame(st.frame - 1);
  $('fwd1').onclick = () => seekFrame(st.frame + 1);
  $('back10').onclick = () => seekFrame(st.frame - 10);
  $('fwd10').onclick = () => seekFrame(st.frame + 10);
  $('play').onclick = () => {
    if (st.playing) { vid.pause(); st.playing = false; seekFrame(Math.round(vid.currentTime * (Number($('fps').value) || 30))); return; }
    st.playing = true; vid.play().catch(() => { st.playing = false; syncUi(); });
    syncUi();
  };
  vid.addEventListener('timeupdate', () => {
    if (!st.playing) return;
    const fps = Number($('fps').value) || 30;
    st.frame = Math.max(0, Math.min(st.frames - 1, Math.floor(vid.currentTime * fps)));
    syncUi();
  });
  vid.addEventListener('ended', () => { st.playing = false; syncUi(); });

  document.addEventListener('keydown', e => {
    if ($('workCard').hidden) return;
    if (e.target && /input|select|textarea/i.test(e.target.tagName)) return;
    if (e.key === 'ArrowLeft') { e.preventDefault(); seekFrame(st.frame - (e.shiftKey ? 10 : 1)); }
    if (e.key === 'ArrowRight') { e.preventDefault(); seekFrame(st.frame + (e.shiftKey ? 10 : 1)); }
    if (e.key === ' ') { e.preventDefault(); $('play').click(); }
  });

  function dropAt(frame) {
    st.doc.hits = st.doc.hits.filter(h => h.frame !== frame);
    st.doc.not_hits = st.doc.not_hits.filter(h => h.frame !== frame);
    st.doc.paddle_angles = st.doc.paddle_angles.filter(h => h.frame !== frame);
  }

  $('markHit').onclick = () => {
    dropAt(st.frame);
    const hit = S.normalizeHit({ frame: st.frame, player: player(), wing: wing(), shot: $('shot').value || undefined });
    st.doc.hits.push(hit); saveLocal(); syncUi(); showOk('Hit marked at frame ' + st.frame);
  };
  $('markAngle').onclick = () => {
    const openClosed = face();
    const degrees = openClosed === 'flat' ? 0 : Number($('degrees').value);
    if (openClosed !== 'flat' && !(degrees >= 0 && degrees <= 90)) { showMsg('Enter a paddle angle from 0 to 90 degrees.'); return; }
    dropAt(st.frame);
    st.doc.paddle_angles.push(S.normalizeAngle({
      frame: st.frame, player: player(), open_closed: openClosed, degrees: degrees, held_still: true,
      face_deg: S.signedFace(openClosed, degrees)
    }));
    saveLocal(); syncUi(); showOk('Paddle angle marked at frame ' + st.frame);
  };
  $('markNot').onclick = () => {
    dropAt(st.frame);
    st.doc.not_hits.push({ frame: st.frame, note: 'marked as not a hit' });
    saveLocal(); syncUi();
  };
  $('markClear').onclick = () => { dropAt(st.frame); saveLocal(); syncUi(); };

  function renderLists() {
    const hits = st.doc.hits, angles = st.doc.paddle_angles, nots = st.doc.not_hits;
    $('counts').textContent = hits.length + ' hit' + (hits.length === 1 ? '' : 's') + ', ' +
      angles.length + ' paddle angle' + (angles.length === 1 ? '' : 's') + ', ' +
      nots.length + ' not-a-hit.';
    fillList($('hitList'), hits, h => 'Hit · frame ' + h.frame + ' · ' + (h.note || ''));
    fillList($('angleList'), angles, a => 'Paddle · frame ' + a.frame + ' · ' + (a.note || ''));
    fillList($('notList'), nots, n => 'Not a hit · frame ' + n.frame);
  }

  function fillList(ul, rows, label) {
    ul.textContent = '';
    rows.forEach(row => {
      const li = document.createElement('li');
      const b = document.createElement('button'); b.type = 'button'; b.className = 'jump'; b.textContent = label(row);
      b.onclick = () => seekFrame(row.frame);
      const d = document.createElement('button'); d.type = 'button'; d.className = 'danger'; d.textContent = 'Remove';
      d.onclick = () => { dropAt(row.frame); saveLocal(); syncUi(); };
      li.appendChild(b); li.appendChild(d); ul.appendChild(li);
    });
  }

  function download() {
    const text = S.stringify(currentDoc());
    const name = S.slug(st.file ? st.file.name : (st.doc.video || 'clip')) + '.json';
    const blob = new Blob([text], { type: 'application/json' });
    const file = new File([blob], name, { type: 'application/json' });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      navigator.share({ files: [file], title: name }).catch(() => fallbackDownload(blob, name));
      return;
    }
    fallbackDownload(blob, name);
  }
  function fallbackDownload(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove();
    showOk('Saved ' + name + '. On iPhone, look in Files under Downloads.');
  }
  $('dlBtn').onclick = download;
  $('copyBtn').onclick = async () => {
    const text = S.stringify(currentDoc());
    try { await navigator.clipboard.writeText(text); showOk('JSON copied.'); }
    catch (e) { showMsg('Copy failed. Use Download labels instead.'); }
  };

  $('zoomIn').onclick = () => { st.zoom = Math.min(4, st.zoom + 0.5); applyZoom(); };
  $('zoomOut').onclick = () => { st.zoom = Math.max(1, st.zoom - 0.5); if (st.zoom === 1) { st.panX = 0; st.panY = 0; } applyZoom(); };
  $('zoomReset').onclick = () => { st.zoom = 1; st.panX = 0; st.panY = 0; applyZoom(); };

  const stage = $('stage');
  stage.addEventListener('pointerdown', e => {
    if (st.zoom <= 1) return;
    st.drag = { x: e.clientX, y: e.clientY, panX: st.panX, panY: st.panY };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', e => {
    if (!st.drag) return;
    st.panX = st.drag.panX + (e.clientX - st.drag.x);
    st.panY = st.drag.panY + (e.clientY - st.drag.y);
    applyZoom();
  });
  stage.addEventListener('pointerup', () => { st.drag = null; });
  stage.addEventListener('pointercancel', () => { st.drag = null; });

  window.addEventListener('resize', drawOverlay);
})();
