/* 3D mannequin drawn with three.js from the tracked body points (world landmarks, metres).
   Parts are simple shapes placed between joints each frame: tapered limbs, joint balls, a
   three-part torso that shows twist, a head that turns, hands that show forearm rotation,
   feet, and (for pickleball) a paddle posed from the hand. Figure.create returns null when
   3D drawing is not available, and the page falls back to the flat figure. */
(function (root) {
  function create(canvas) {
    const THREE = root.THREE;
    if (!THREE) return null;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); } catch (e) { return null; }
    renderer.setPixelRatio(Math.min(2, root.devicePixelRatio || 1));
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b100e);
    const cam = new THREE.PerspectiveCamera(30, 1, 0.1, 40);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x25322c, 0.8));
    const sun = new THREE.DirectionalLight(0xffffff, 0.85); sun.position.set(1.6, 4.2, 2.6); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -2, right: 2, top: 2.6, bottom: -0.6, near: 0.5, far: 9 });
    scene.add(sun);
    const ground = new THREE.Mesh(new THREE.CircleGeometry(2.4, 56), new THREE.MeshStandardMaterial({ color: 0x18241f, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
    const rings = new THREE.Group(); scene.add(rings);
    for (const r of [0.5, 1, 1.5, 2]) {
      const pts = []; for (let k = 0; k <= 64; k++) pts.push(new THREE.Vector3(Math.cos(k / 64 * 6.2832) * r, 0.002, Math.sin(k / 64 * 6.2832) * r));
      rings.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x2c3b34 })));
    }
    // Pickleball court floor, full size (6.10 m by 13.41 m), drawn for scale. The figure stands just
    // inside the near baseline facing the net; where the player really is on court is not measured.
    const court = new THREE.Group(); court.visible = false; scene.add(court);
    {
      const half = 3.05, z0 = -0.6, net = z0 + 6.705, z1 = z0 + 13.41, nvz = 2.134;
      const slab = (w, d, y, color) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), new THREE.MeshStandardMaterial({ color, roughness: 1 })); m.rotation.x = -Math.PI / 2; m.position.set(0, y, (z0 + z1) / 2); m.receiveShadow = true; court.add(m); };
      slab(6.1 + 5, 13.41 + 5, 0.001, 0x15211c); slab(6.1, 13.41, 0.002, 0x1f4f43);
      const seg = [], L = (x1, za, x2, zb) => seg.push(new THREE.Vector3(x1, 0.004, za), new THREE.Vector3(x2, 0.004, zb));
      L(-half, z0, half, z0); L(-half, z1, half, z1); L(-half, z0, -half, z1); L(half, z0, half, z1);
      L(-half, net - nvz, half, net - nvz); L(-half, net + nvz, half, net + nvz);
      L(0, z0, 0, net - nvz); L(0, net + nvz, 0, z1);
      court.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(seg), new THREE.LineBasicMaterial({ color: 0xe9efe9 })));
      court.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-half, 0.004, net), new THREE.Vector3(half, 0.004, net)]), new THREE.LineBasicMaterial({ color: 0xd7e23a })));
    }

    const clay = new THREE.MeshStandardMaterial({ color: 0xd9dfda, roughness: 0.82 });
    const jointMat = new THREE.MeshStandardMaterial({ color: 0xb4beb7, roughness: 0.8 });
    const hot = new THREE.MeshStandardMaterial({ color: 0xd7e23a, roughness: 0.6, emissive: 0x3b3f06 });
    const Y = new THREE.Vector3(0, 1, 0), tmp = new THREE.Vector3(), m4 = new THREE.Matrix4();
    const body = new THREE.Group(); scene.add(body);
    const mesh = (geo, mat) => { const m = new THREE.Mesh(geo, mat || clay); m.castShadow = true; body.add(m); return m; };
    const limb = (ra, rb) => mesh(new THREE.CylinderGeometry(rb, ra, 1, 20));           // radius ra at the first joint, rb at the second
    const ball = (r, mat) => mesh(new THREE.SphereGeometry(r, 22, 16), mat || jointMat);
    const blob = () => mesh(new THREE.SphereGeometry(1, 28, 20));
    const place = (m, a, b) => { tmp.subVectors(b, a); const l = tmp.length() || 1e-6; m.position.addVectors(a, b).multiplyScalar(0.5); m.quaternion.setFromUnitVectors(Y, tmp.divideScalar(l)); m.scale.set(1, l, 1); };
    const orient = (m, x, y, z) => { m4.makeBasis(x, y, z); m.quaternion.setFromRotationMatrix(m4); };

    const P = {
      upperArm: [limb(0.052, 0.042), limb(0.052, 0.042)], foreArm: [limb(0.041, 0.029), limb(0.041, 0.029)],
      thigh: [limb(0.085, 0.056), limb(0.085, 0.056)], shin: [limb(0.054, 0.036), limb(0.054, 0.036)],
      foot: [limb(0.04, 0.03), limb(0.04, 0.03)], toe: [ball(0.032, clay), ball(0.032, clay)],
      shoulder: [ball(0.062), ball(0.062)], elbow: [ball(0.044), ball(0.044)], wrist: [ball(0.031), ball(0.031)],
      hip: [ball(0.082), ball(0.082)], knee: [ball(0.058), ball(0.058)], ankle: [ball(0.04), ball(0.04)],
      hand: [blob(), blob()], thumb: [limb(0.013, 0.01), limb(0.013, 0.01)],
      chest: blob(), belly: blob(), pelvis: blob(), neck: limb(0.046, 0.04), head: blob(), nose: ball(0.02, clay)
    };
    // landmark numbers: [left, right]
    const J = { sh: [11, 12], el: [13, 14], wr: [15, 16], pinky: [17, 18], index: [19, 20], thumb: [21, 22], hip: [23, 24], kn: [25, 26], an: [27, 28], heel: [29, 30], toe: [31, 32] };

    // Pickleball paddle: about 40 cm long with a 20 cm wide face. Local axes: z along its length, y out of the face.
    const paddle = new THREE.Group(); paddle.visible = false; body.add(paddle);
    {
      const outline = (w, h0, h1, r) => { const s = new THREE.Shape();
        s.moveTo(-w + r, h0); s.lineTo(w - r, h0); s.quadraticCurveTo(w, h0, w, h0 + r); s.lineTo(w, h1 - r); s.quadraticCurveTo(w, h1, w - r, h1);
        s.lineTo(-w + r, h1); s.quadraticCurveTo(-w, h1, -w, h1 - r); s.lineTo(-w, h0 + r); s.quadraticCurveTo(-w, h0, -w + r, h0); return s; };
      const slab = (shape, depth, color) => { // shape is drawn in x/y, then laid down so its length runs along z
        const m = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false }), new THREE.MeshStandardMaterial({ color, roughness: 0.6 }));
        m.rotation.x = Math.PI / 2; m.position.y = depth / 2; m.castShadow = true; return m; };
      const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.018, 0.17, 14), new THREE.MeshStandardMaterial({ color: 0x20262a, roughness: 0.9 }));
      grip.rotation.x = Math.PI / 2; grip.position.z = 0.065; grip.castShadow = true;
      paddle.add(slab(outline(0.1, 0.13, 0.4, 0.045), 0.012, 0xd7e23a), slab(outline(0.092, 0.138, 0.392, 0.039), 0.017, 0x1d6a4f), grip);
    }

    const trailGeo = new THREE.BufferGeometry(), trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    trail.frustumCulled = false; scene.add(trail);
    let trailCount = 0, feetY = 0.9, view = { yaw: 0.5, pitch: 0.14 }, lit = [];

    const v = () => new THREE.Vector3();
    const S = { a: v(), b: v(), c: v(), d: v(), x: v(), y: v(), z: v() };

    function setView(yaw, pitch) {
      view = { yaw, pitch };
      const dist = 4.3, cp = Math.cos(pitch);
      cam.position.set(Math.sin(yaw) * cp * dist, 0.95 + Math.sin(pitch) * dist, Math.cos(yaw) * cp * dist);
      cam.up.set(0, 1, 0); cam.lookAt(0, 0.95, 0);
    }
    function resize(w, h) { renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
    function setTrail(points, colors, floorY) { // points: [[x,y,z] world], colors: [[r,g,b]]
      feetY = floorY || feetY;
      const pos = new Float32Array(points.length * 3), col = new Float32Array(points.length * 3);
      points.forEach((p, k) => { pos[k * 3] = p[0]; pos[k * 3 + 1] = feetY - p[1]; pos[k * 3 + 2] = -p[2]; col.set(colors[k], k * 3); });
      trailGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); trailGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      trailCount = points.length;
    }
    // Which parts light up for a selected movement.
    function highlight(key) {
      for (const m of lit) m.material = m.userData.base;
      lit = [];
      if (!key) return;
      const side = key.startsWith('left') ? 0 : key.startsWith('right') ? 1 : -1, k = key.replace(/^(left|right)/, '');
      const parts = side < 0
        ? (/neck|head/i.test(key) ? [P.head, P.neck] : /pelvis/i.test(key) ? [P.pelvis] : /twist/i.test(key) ? [P.chest, P.pelvis] : [P.chest, P.belly])
        : /^Sh/.test(k) ? [P.shoulder[side], P.upperArm[side]] : /Elbow/.test(k) ? [P.elbow[side]] : /Pron/.test(k) ? [P.foreArm[side], P.hand[side]]
        : /Wrist/.test(k) ? [P.wrist[side], P.hand[side]] : /^Hip/.test(k) ? [P.hip[side], P.thigh[side]] : /Knee/.test(k) ? [P.knee[side]] : [P.ankle[side], P.foot[side]];
      for (const m of parts) { m.userData.base = m.userData.base || m.material; m.material = hot; lit.push(m); }
    }

    /* tr: track from SwingLab (tr.w world series). i, u: sample index and fraction to the next sample. */
    function update(tr, i, u, opts) {
      const w = tr.w, j2 = Math.min(i + 1, tr.T - 1); feetY = tr.feetY || 0.9;
      const at = (j, out) => out.set(w[j].x[i] + (w[j].x[j2] - w[j].x[i]) * u, feetY - (w[j].y[i] + (w[j].y[j2] - w[j].y[i]) * u), -(w[j].z[i] + (w[j].z[j2] - w[j].z[i]) * u));
      const pt = {}; const G = j => pt[j] || (pt[j] = at(j, new THREE.Vector3()));
      const mid = (a, b) => new THREE.Vector3().addVectors(G(a), G(b)).multiplyScalar(0.5);
      const sc = mid(11, 12), pc = mid(23, 24), up = new THREE.Vector3().subVectors(sc, pc).normalize();
      const axes = (l, r) => { // right-pointing (picture) axis squared up to the trunk, and the front
        const x = new THREE.Vector3().subVectors(G(l), G(r)); x.addScaledVector(up, -x.dot(up)).normalize();   // from right joint to left joint
        return { x, z: new THREE.Vector3().crossVectors(x, up) };
      };
      const ch = axes(11, 12), pv = axes(23, 24);
      const shHalf = G(11).distanceTo(G(12)) / 2, hipHalf = G(23).distanceTo(G(24)) / 2, torsoLen = sc.distanceTo(pc);
      // torso: chest, belly, pelvis
      P.chest.position.copy(sc).addScaledVector(up, -0.24 * torsoLen); P.chest.scale.set(shHalf + 0.035, 0.36 * torsoLen, 0.115); orient(P.chest, ch.x, up, ch.z);
      P.pelvis.position.copy(pc).addScaledVector(up, 0.06 * torsoLen); P.pelvis.scale.set(hipHalf + 0.075, 0.26 * torsoLen, 0.115); orient(P.pelvis, pv.x, up, pv.z);
      const bx = new THREE.Vector3().addVectors(ch.x, pv.x).normalize(), bz = new THREE.Vector3().crossVectors(bx, up);
      P.belly.position.copy(pc).lerp(sc, 0.45); P.belly.scale.set((shHalf + hipHalf) / 2 + 0.045, 0.3 * torsoLen, 0.105); orient(P.belly, bx, up, bz);
      // head and neck
      const earMid = mid(7, 8), hx = new THREE.Vector3().subVectors(G(7), G(8)).normalize();
      const hz = new THREE.Vector3().subVectors(G(0), earMid); hz.addScaledVector(hx, -hz.dot(hx)).normalize();
      const hy = new THREE.Vector3().crossVectors(hz, hx);
      P.head.position.copy(earMid).addScaledVector(hy, 0.03); P.head.scale.set(0.086, 0.112, 0.098); orient(P.head, hx, hy, hz);
      P.nose.position.copy(P.head.position).addScaledVector(hz, 0.095).addScaledVector(hy, -0.015);
      place(P.neck, sc, S.a.copy(earMid).addScaledVector(hy, -0.05));
      for (let s = 0; s < 2; s++) {
        const sh = G(J.sh[s]), el = G(J.el[s]), wr = G(J.wr[s]), hp = G(J.hip[s]), kn = G(J.kn[s]), an = G(J.an[s]);
        place(P.upperArm[s], sh, el); place(P.foreArm[s], el, wr); place(P.thigh[s], hp, kn); place(P.shin[s], kn, an);
        P.shoulder[s].position.copy(sh); P.elbow[s].position.copy(el); P.wrist[s].position.copy(wr);
        P.hip[s].position.copy(hp); P.knee[s].position.copy(kn); P.ankle[s].position.copy(an);
        place(P.foot[s], G(J.heel[s]), G(J.toe[s])); P.toe[s].position.copy(G(J.toe[s]));
        // hand: a flat pad from the wrist toward the knuckles, turned with the forearm
        const kMid = mid(J.index[s], J.pinky[s]), hz2 = S.z.subVectors(kMid, wr).normalize().clone();
        const hx2 = new THREE.Vector3().subVectors(G(J.index[s]), G(J.pinky[s])); hx2.addScaledVector(hz2, -hx2.dot(hz2)).normalize();
        const hy2 = new THREE.Vector3().crossVectors(hz2, hx2);
        P.hand[s].position.copy(wr).addScaledVector(hz2, 0.065); P.hand[s].scale.set(0.043, 0.018, 0.062); orient(P.hand[s], hx2, hy2, hz2);
        place(P.thumb[s], S.b.copy(wr).addScaledVector(hz2, 0.03), G(J.thumb[s]));
        if (opts.paddle === s) { // held like a hammer: the handle runs across the palm and out past the index finger
          const pz = new THREE.Vector3().copy(hx2).multiplyScalar(0.82).addScaledVector(hz2, 0.57).normalize();
          const py = new THREE.Vector3().copy(hy2); py.addScaledVector(pz, -py.dot(pz)).normalize();
          const px = new THREE.Vector3().crossVectors(py, pz);
          paddle.position.copy(wr).addScaledVector(hz2, 0.06).addScaledVector(pz, -0.07); orient(paddle, px, py, pz);
        }
      }
      paddle.visible = opts.paddle === 0 || opts.paddle === 1;
      court.visible = paddle.visible; rings.visible = ground.visible = !paddle.visible;
      trailGeo.setDrawRange(0, Math.max(0, Math.min(trailCount, opts.trailUpTo || 0)));
      trail.visible = (opts.trailUpTo || 0) > 1;
      renderer.render(scene, cam);
    }
    setView(view.yaw, view.pitch);
    return { update, setView, resize, setTrail, highlight };
  }
  root.Figure = { create };
})(typeof globalThis !== 'undefined' ? globalThis : this);
