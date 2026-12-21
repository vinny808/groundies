/* Teaching overlays drawn on top of the 3D view: headline, step caption, label boxes
   with arrows, body or paddle highlights, and a net-height guide line. */
(function (root) {
  const FONT = '"Barlow Condensed", "Arial Narrow", sans-serif';

  function wrap(ctx, text, maxW) {
    const words = String(text || '').split(/\s+/).filter(Boolean);
    const lines = []; let line = '';
    for (const w of words) {
      const next = line ? line + ' ' + w : w;
      if (ctx.measureText(next).width > maxW && line) { lines.push(line); line = w; }
      else line = next;
    }
    if (line) lines.push(line);
    return lines.length ? lines : [''];
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y); ctx.arcTo(x + w, y, x + w, y + h, rr); ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr); ctx.arcTo(x, y, x + w, y, rr); ctx.closePath();
  }

  function arrow(ctx, x0, y0, x1, y1, color) {
    const ang = Math.atan2(y1 - y0, x1 - x0), len = 14;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 3; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - len * Math.cos(ang - 0.4), y1 - len * Math.sin(ang - 0.4));
    ctx.lineTo(x1 - len * Math.cos(ang + 0.4), y1 - len * Math.sin(ang + 0.4));
    ctx.closePath(); ctx.fill();
  }

  function targetPoint(anchors, key) {
    if (!anchors) return null;
    if (key === 'paddle') return anchors.paddle || anchors.grip;
    if (key === 'wrist') return anchors.rightWr || anchors.leftWr;
    return anchors[key] || null;
  }

  function draw(ctx, w, h, items, anchors, clear) {
    if (!ctx) return;
    if (clear !== false) ctx.clearRect(0, 0, w, h);
    const list = items || [];
    const pad = Math.max(18, w * 0.045);
    let y = Math.max(28, h * 0.045);

    for (const item of list) {
      if (item.type === 'headline' && item.text) {
        ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        ctx.font = '700 ' + Math.round(Math.max(28, w * 0.072)) + 'px ' + FONT;
        const lines = wrap(ctx, item.text, w - pad * 2);
        lines.forEach((line, i) => {
          ctx.fillStyle = i === lines.length - 1 && lines.length > 1 ? '#f4d23a' : '#f7f8fb';
          ctx.fillText(line, pad, y);
          y += Math.round(Math.max(32, w * 0.078));
        });
        y += 8;
      }
    }
    for (const item of list) {
      if (item.type === 'caption' && item.text) {
        const label = (item.n ? item.n + '  ' : '') + item.text;
        ctx.font = '700 ' + Math.round(Math.max(22, w * 0.048)) + 'px ' + FONT;
        ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        const lines = wrap(ctx, label, w - pad * 2);
        lines.forEach((line, i) => {
          ctx.fillStyle = i === 0 ? '#f4d23a' : '#f7f8fb';
          ctx.fillText(line, pad, y);
          y += Math.round(Math.max(26, w * 0.054));
        });
        y += 6;
      }
    }

    for (const item of list) {
      if (item.type !== 'guide') continue;
      const net = anchors && anchors.net;
      const gy = item.y != null ? item.y * h : (net ? net[1] : h * 0.62);
      ctx.strokeStyle = 'rgba(255,255,255,0.92)'; ctx.lineWidth = Math.max(2, w * 0.004);
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    for (const item of list) {
      if (item.type !== 'highlight') continue;
      const p = targetPoint(anchors, item.target);
      if (!p) continue;
      const r = Math.max(16, w * 0.028);
      ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
      ctx.fillStyle = item.target === 'paddle' ? 'rgba(244,210,58,0.28)' : 'rgba(244,210,58,0.55)';
      ctx.fill();
      ctx.lineWidth = 3; ctx.strokeStyle = '#ff4d6d'; ctx.stroke();
    }

    for (const item of list) {
      if (item.type !== 'label' || !item.text) continue;
      const p = targetPoint(anchors, item.target);
      ctx.font = '700 ' + Math.round(Math.max(16, w * 0.034)) + 'px ' + FONT;
      const tw = ctx.measureText(item.text).width;
      const bw = tw + 22, bh = Math.max(28, w * 0.046);
      let bx = p ? Math.min(w - bw - 12, Math.max(12, p[0] + 28)) : pad;
      let by = p ? Math.max(12, p[1] - bh - 36) : y;
      if (p && by < y) by = Math.min(h - bh - 12, p[1] + 28);
      ctx.fillStyle = '#f4d23a';
      roundRect(ctx, bx, by, bw, bh, 6); ctx.fill();
      ctx.fillStyle = '#1a1d14'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(item.text, bx + 11, by + bh / 2);
      if (p) arrow(ctx, bx + bw * 0.35, by + bh, p[0], p[1], '#f4d23a');
    }
  }

  function defaults() {
    return [
      { type: 'headline', text: 'Cross-court dink: 3 things' },
      { type: 'caption', n: '1', text: 'Paddle below the net, tip down' },
      { type: 'label', text: 'Tip down', target: 'paddle' },
      { type: 'highlight', target: 'wrist' },
      { type: 'guide' }
    ];
  }

  root.TeachOverlay = { draw, defaults };
})(typeof globalThis !== 'undefined' ? globalThis : this);
