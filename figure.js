/* 3D figure drawn with three.js from the tracked body points (world landmarks, metres).
   A skinned MakeHuman mesh is driven by the tracked joints. The pickleball paddle uses a
   measured pose when the video tracker is confident, otherwise the hand pose. The default
   look is a dark wireframe mannequin for teaching clips. The clothed figure and court stay
   available as an option. Figure.create returns null when 3D drawing is not available,
   and the page falls back to the flat figure. */
(function (root) {
  function parseGlb(buf) {
    const u8 = new Uint8Array(buf), dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
    let off = 12, json = null, bin = null;
    while (off + 8 <= u8.length) {
      const len = dv.getUint32(off, true), type = dv.getUint32(off + 4, true);
      const start = off + 8;
      if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(u8.subarray(start, start + len)));
      else if (type === 0x004e4942) bin = u8.subarray(start, start + len);
      off = start + len;
    }
    if (!json || !bin) throw new Error('glb missing chunks');
    const view = (i) => {
      const v = json.bufferViews[i], a = json.accessors[i];
      return { v, a };
    };
    const accessor = (i) => {
      const a = json.accessors[i], v = json.bufferViews[a.bufferView];
      const off0 = (v.byteOffset || 0) + (a.byteOffset || 0);
      const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[a.type];
      const n = a.count * comps;
      if (a.componentType === 5126) return new Float32Array(bin.buffer, bin.byteOffset + off0, n);
      if (a.componentType === 5123) return new Uint16Array(bin.buffer, bin.byteOffset + off0, n);
      if (a.componentType === 5125) return new Uint32Array(bin.buffer, bin.byteOffset + off0, n);
      if (a.componentType === 5121) return new Uint8Array(bin.buffer, bin.byteOffset + off0, n);
      throw new Error('unsupported accessor');
    };
    const imageBytes = (i) => {
      const img = json.images[i], v = json.bufferViews[img.bufferView];
      const off0 = v.byteOffset || 0;
      return bin.subarray(off0, off0 + v.byteLength);
    };
    return { json, accessor, imageBytes };
  }

  function loadTexture(bytes) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
      new THREE.TextureLoader().load(url, tex => {
        tex.flipY = false;
        if (THREE.sRGBEncoding) tex.encoding = THREE.sRGBEncoding;
        tex.needsUpdate = true;
        resolve(tex);
      }, undefined, reject);
    });
  }

  function create(canvas) {
    const THREE = root.THREE;
    if (!THREE) return null;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true }); } catch (e) { return null; }
    renderer.setPixelRatio(Math.min(2, root.devicePixelRatio || 1));
    if (THREE.sRGBEncoding) renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.shadowMap.enabled = false; renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(32, 1, 0.1, 60);
    const hemi = new THREE.HemisphereLight(0xffffff, 0x25322c, 0.85);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xffffff, 0.9); sun.position.set(2.2, 6.2, 3.4); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 20 });
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0xd5def0, 0.35); fill.position.set(-2.4, 2.2, 3.2); scene.add(fill);

    function canvasTex(draw, w, h) {
      const c = document.createElement('canvas'); c.width = w; c.height = h;
      draw(c.getContext('2d'), w, h);
      const tex = new THREE.CanvasTexture(c);
      if (THREE.sRGBEncoding) tex.encoding = THREE.sRGBEncoding;
      tex.needsUpdate = true; return tex;
    }
    const teachBg = canvasTex((g, w, h) => {
      const grd = g.createLinearGradient(0, 0, 0, h);
      grd.addColorStop(0, '#070b16'); grd.addColorStop(0.42, '#10182c'); grd.addColorStop(1, '#1b315c');
      g.fillStyle = grd; g.fillRect(0, 0, w, h);
    }, 8, 256);
    const clothedBg = new THREE.Color(0x0b100e);
    scene.background = teachBg;

    const court = new THREE.Group(); scene.add(court);
    const courtMat = new THREE.MeshStandardMaterial({ color: 0x1d4a3a, roughness: 1 });
    const apron = new THREE.Mesh(new THREE.PlaneGeometry(8.2, 16.2), new THREE.MeshStandardMaterial({ color: 0x16382c, roughness: 1 }));
    apron.rotation.x = -Math.PI / 2; apron.receiveShadow = true; court.add(apron);
    const playing = new THREE.Mesh(new THREE.PlaneGeometry(6.10, 13.41), courtMat);
    playing.rotation.x = -Math.PI / 2; playing.position.y = 0.002; playing.receiveShadow = true; court.add(playing);
    const lineMat = new THREE.LineBasicMaterial({ color: 0xe7efe8 });
    const addLine = (pts) => court.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(p[0], 0.01, p[1]))), lineMat));
    const hw = 3.05, hl = 6.705, kit = 2.13;
    addLine([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl], [-hw, -hl]]);
    addLine([[-hw, -kit], [hw, -kit]]); addLine([[-hw, kit], [hw, kit]]);
    addLine([[0, -hl], [0, -kit]]); addLine([[0, kit], [0, hl]]);
    const net = new THREE.Mesh(new THREE.PlaneGeometry(6.4, 0.9), new THREE.MeshStandardMaterial({ color: 0xd5ddd6, transparent: true, opacity: 0.35, side: THREE.DoubleSide }));
    net.position.set(0, 0.45, 0); court.add(net);
    court.visible = false;

    const teachNet = new THREE.Group(); scene.add(teachNet);
    {
      const meshTex = canvasTex((g, w, h) => {
        g.clearRect(0, 0, w, h);
        g.strokeStyle = 'rgba(8,10,14,0.92)'; g.lineWidth = 2;
        for (let x = 0; x <= w; x += 16) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); }
        for (let y = 0; y <= h; y += 16) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
      }, 256, 128);
      meshTex.wrapS = meshTex.wrapT = THREE.RepeatWrapping; meshTex.repeat.set(10, 3);
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 0.86), new THREE.MeshBasicMaterial({ map: meshTex, transparent: true, opacity: 0.72, side: THREE.DoubleSide, depthWrite: false }));
      mesh.position.set(0, 0.43, 0); teachNet.add(mesh);
      const tape = new THREE.Mesh(new THREE.BoxGeometry(3.48, 0.04, 0.03), new THREE.MeshBasicMaterial({ color: 0xf4f6f8 }));
      tape.position.set(0, 0.88, 0.01); teachNet.add(tape);
      const postMat = new THREE.MeshBasicMaterial({ color: 0x111318 });
      for (const x of [-1.68, 1.68]) {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.92, 10), postMat);
        post.position.set(x, 0.46, 0); teachNet.add(post);
      }
      teachNet.position.set(0, 0, 0.58);
    }

    const body = new THREE.Group(); scene.add(body);
    const hot = new THREE.MeshStandardMaterial({ color: 0xd7e23a, roughness: 0.45, emissive: 0x3b3f06 });
    const markMat = new THREE.MeshStandardMaterial({ color: 0xd7e23a, roughness: 0.4, emissive: 0x4a5010 });
    const marks = {};
    const mark = (name) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.035, 12, 10), markMat);
      m.visible = false; body.add(m); marks[name] = m; return m;
    };
    ['head', 'chest', 'pelvis', 'leftSh', 'rightSh', 'leftEl', 'rightEl', 'leftWr', 'rightWr', 'leftHip', 'rightHip', 'leftKn', 'rightKn', 'leftAn', 'rightAn'].forEach(mark);

    // Pickleball paddle: about 40 cm long with a 20 cm wide face. Local axes: z along its length, y out of the face.
    const paddle = new THREE.Group(); paddle.visible = false; body.add(paddle);
    {
      const outline = (w, h0, h1, r) => { const s = new THREE.Shape();
        s.moveTo(-w + r, h0); s.lineTo(w - r, h0); s.quadraticCurveTo(w, h0, w, h0 + r); s.lineTo(w, h1 - r); s.quadraticCurveTo(w, h1, w - r, h1);
        s.lineTo(-w + r, h1); s.quadraticCurveTo(-w, h1, -w, h1 - r); s.lineTo(-w, h0 + r); s.quadraticCurveTo(-w, h0, -w + r, h0); return s; };
      const slab = (shape, depth, color) => {
        const m = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false }), new THREE.MeshStandardMaterial({ color, roughness: 0.55 }));
        m.rotation.x = Math.PI / 2; m.position.y = depth / 2; m.castShadow = true; return m; };
      const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.018, 0.17, 14), new THREE.MeshStandardMaterial({ color: 0x20262a, roughness: 0.9 }));
      grip.rotation.x = Math.PI / 2; grip.position.z = 0.065; grip.castShadow = true;
      const rim = slab(outline(0.1, 0.13, 0.4, 0.045), 0.012, 0xd7e23a);
      const face = slab(outline(0.092, 0.138, 0.392, 0.039), 0.017, 0x1d6a4f);
      rim.name = 'paddleRim'; face.name = 'paddleFace'; grip.name = 'paddleGrip';
      paddle.add(rim, face, grip);
    }
    const faceTick = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 0.18, 0xd7e23a, 0.05, 0.03);
    faceTick.visible = false; body.add(faceTick);

    const ballTex = canvasTex((g, w, h) => {
      g.fillStyle = '#f0d423'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#c9a40c';
      for (let y = 10; y < h; y += 18) for (let x = 10 + ((y / 18) % 2) * 9; x < w; x += 18) {
        g.beginPath(); g.arc(x, y, 4.2, 0, Math.PI * 2); g.fill();
      }
    }, 128, 128);
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.037, 20, 16), new THREE.MeshStandardMaterial({ map: ballTex, color: 0xffe14a, roughness: 0.55 }));
    ball.visible = false; scene.add(ball);

    const gridVert = [
      '#include <common>',
      '#include <skinning_pars_vertex>',
      'varying vec3 vBind;',
      'varying vec3 vN;',
      'void main() {',
      '  vBind = position;',
      '  #include <skinbase_vertex>',
      '  #include <beginnormal_vertex>',
      '  #include <skinnormal_vertex>',
      '  #include <defaultnormal_vertex>',
      '  vN = normalize(normalMatrix * objectNormal);',
      '  #include <begin_vertex>',
      '  #include <skinning_vertex>',
      '  #include <project_vertex>',
      '}'
    ].join('\n');
    const gridFrag = [
      'varying vec3 vBind;',
      'varying vec3 vN;',
      'float gridLine(float v) {',
      '  float d = abs(fract(v / 0.034) - 0.5) * 0.034;',
      '  return 1.0 - smoothstep(0.0032, 0.0060, d);',
      '}',
      'void main() {',
      '  float g = max(gridLine(vBind.x), max(gridLine(vBind.y), gridLine(vBind.z)));',
      '  float ndl = 0.62 + 0.38 * max(dot(normalize(vN), normalize(vec3(0.15, 0.55, 0.82))), 0.0);',
      '  vec3 base = vec3(0.52, 0.54, 0.58) * ndl;',
      '  vec3 col = mix(base, vec3(0.93, 0.95, 0.97), clamp(g, 0.0, 1.0) * 0.92);',
      '  gl_FragColor = vec4(col, 1.0);',
      '}'
    ].join('\n');
    function gridMaterial() {
      return new THREE.MeshStandardMaterial({ color: 0x6d727a, roughness: 0.92, metalness: 0, skinning: true });
    }
    function wireLineMaterial() {
      return new THREE.MeshBasicMaterial({ color: 0xf2f5f8, wireframe: true, skinning: true, transparent: true, opacity: 0.9 });
    }
    const headMat = new THREE.ShaderMaterial({
      uniforms: { uSpacing: { value: 0.028 }, uWidth: { value: 0.0032 } },
      vertexShader: [
        'varying vec3 vBind;',
        'varying vec3 vN;',
        'void main() {',
        '  vBind = position;',
        '  vN = normalize(normalMatrix * normal);',
        '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);',
        '}'
      ].join('\n'),
      fragmentShader: gridFrag
    });
    const mannequinMat = new THREE.MeshStandardMaterial({ color: 0x6d727a, roughness: 0.92, metalness: 0 });
    const mannequinWire = new THREE.MeshBasicMaterial({ color: 0xf2f5f8, wireframe: true });
    const headCover = new THREE.Mesh(new THREE.SphereGeometry(0.118, 28, 20), mannequinMat);
    const headLines = new THREE.Mesh(new THREE.SphereGeometry(0.119, 18, 14), mannequinWire);
    headCover.add(headLines);
    // The bundled skin mesh stops at the upper arms and mid-thighs. The shirt and shorts
    // cover that gap in the clothed view, so the wireframe mannequin fills it here.
    const core = new THREE.Group(); core.visible = false; scene.add(core);
    function corePart(geo) {
      const g = new THREE.Group();
      g.add(new THREE.Mesh(geo, mannequinMat));
      g.add(new THREE.Mesh(geo, mannequinWire));
      core.add(g); return g;
    }
    const torsoMesh = corePart(new THREE.SphereGeometry(0.5, 20, 16));
    const hipMesh = corePart(new THREE.SphereGeometry(0.5, 16, 12));
    const neckMesh = corePart(new THREE.SphereGeometry(0.5, 12, 10));
    const shoulderMesh = { L: corePart(new THREE.SphereGeometry(0.062, 12, 10)), R: corePart(new THREE.SphereGeometry(0.062, 12, 10)) };
    const upperMesh = { L: corePart(new THREE.SphereGeometry(0.5, 12, 10)), R: corePart(new THREE.SphereGeometry(0.5, 12, 10)) };
    const thighMesh = { L: corePart(new THREE.SphereGeometry(0.5, 12, 10)), R: corePart(new THREE.SphereGeometry(0.5, 12, 10)) };
    headCover.scale.set(1.02, 1.16, 1.08);
    headCover.visible = false; scene.add(headCover);

    const trailGeo = new THREE.BufferGeometry(), trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    trail.frustumCulled = false; scene.add(trail);
    let trailCount = 0, feetY = 0.9, view = { yaw: 0.62, pitch: -0.05, dist: 2.95 }, lit = null, place = { x: 0, z: 0 }, lastPaddle = null;
    let trailPts = [], trailCols = [];
    let human = null, bones = {}, bind = {}, ready = false, lastDraw = null;
    let look = 'wireframe', showBall = true, lastAnchors = {};
    const TEACH_VIEW = { yaw: 0.38 + Math.PI, pitch: -0.06, dist: 3.45 };
    const CLOTHED_VIEW = { yaw: 0.5, pitch: 0.14, dist: 0 };

    const v = () => new THREE.Vector3();
    const Y = new THREE.Vector3(0, 1, 0);

    function setView(yaw, pitch, dist) {
      view = { yaw, pitch, dist: dist || view.dist };
      const wide = cam.aspect > 1.25;
      const portrait = cam.aspect < 0.8;
      const teach = look === 'wireframe';
      const d = view.dist || (teach ? (portrait ? 3.7 : wide ? 3.85 : 3.6) : (wide ? 3.6 : 3.9));
      const cp = Math.cos(pitch);
      cam.fov = teach ? (portrait ? 36 : wide ? 34 : 34) : (wide ? 36 : 34); cam.updateProjectionMatrix();
      const tx = place.x, tz = place.z;
      const camY = teach ? 1.12 + Math.sin(pitch) * d : 1.05 + Math.sin(pitch) * d;
      const lookY = teach ? 1.02 : 0.95;
      cam.position.set(tx + Math.sin(yaw) * cp * d, camY, tz + Math.cos(yaw) * cp * d);
      cam.up.set(0, 1, 0); cam.lookAt(tx, lookY, tz);
      if (teachNet.visible) teachNet.position.set(tx, 0, tz + 0.58);
      renderer.render(scene, cam);
    }
    function paintPaddle(wire) {
      paddle.traverse(obj => {
        if (!obj.material || !obj.material.color) return;
        if (obj.name === 'paddleRim') obj.material.color.set(wire ? 0xff7a22 : 0xd7e23a);
        else if (obj.name === 'paddleFace') obj.material.color.set(wire ? 0xff6a12 : 0x1d6a4f);
        else if (obj.name === 'paddleGrip') obj.material.color.set(wire ? 0x2a2e33 : 0x20262a);
        if (obj.material.roughness != null) obj.material.roughness = wire ? 0.62 : 0.55;
      });
    }
    function applyLook() {
      const wire = look === 'wireframe';
      scene.background = wire ? teachBg : clothedBg;
      court.visible = !wire;
      teachNet.visible = wire;
      renderer.shadowMap.enabled = !wire;
      hemi.intensity = wire ? 1.05 : 0.85;
      sun.intensity = wire ? 0.35 : 0.9;
      fill.intensity = wire ? 0.55 : 0.15;
      paintPaddle(wire);
      faceTick.visible = false;
      ball.visible = wire && showBall && paddle.visible;
      headCover.visible = wire && ready;
      core.visible = wire && ready;
      if (bind.meshes) {
        for (const mesh of bind.meshes) {
          const name = mesh.name;
          if (wire) {
            mesh.visible = name === 'Skin' || name === 'SkinLines';
            if (name === 'Skin' && bind.gridMat) mesh.material = bind.gridMat;
          } else {
            mesh.visible = name !== 'SkinLines';
            if (mesh.userData.clothedMat) mesh.material = mesh.userData.clothedMat;
          }
        }
      }
    }
    function setLook(name) {
      look = name === 'clothed' ? 'clothed' : 'wireframe';
      if (look === 'wireframe') view = Object.assign({}, TEACH_VIEW);
      else view = Object.assign({}, CLOTHED_VIEW);
      applyLook();
      if (lastDraw) update(lastDraw.tr, lastDraw.i, lastDraw.u, lastDraw.opts);
      else setView(view.yaw, view.pitch, view.dist);
    }
    function teachingView() {
      view = Object.assign({}, look === 'wireframe' ? TEACH_VIEW : CLOTHED_VIEW);
      setView(view.yaw, view.pitch, view.dist);
    }
    function setBall(on) { showBall = !!on; applyLook(); if (lastDraw) update(lastDraw.tr, lastDraw.i, lastDraw.u, lastDraw.opts); }
    function resize(w, h) { renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
    function setTrail(points, colors, floorY) {
      feetY = floorY || feetY; trailPts = points; trailCols = colors; trailCount = points.length;
      paintTrail();
    }
    function paintTrail() {
      const pos = new Float32Array(trailPts.length * 3), col = new Float32Array(trailPts.length * 3);
      trailPts.forEach((p, k) => {
        pos[k * 3] = p[0] + place.x; pos[k * 3 + 1] = feetY - p[1]; pos[k * 3 + 2] = -p[2] + place.z;
        col.set(trailCols[k] || [1, 1, 1], k * 3);
      });
      trailGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); trailGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    }
    function highlight(key) {
      lit = key || null;
      for (const m of Object.values(marks)) m.visible = false;
      if (!key) return;
      const side = key.startsWith('left') ? 'left' : key.startsWith('right') ? 'right' : '';
      const k = key.replace(/^(left|right)/, '');
      const names = !side
        ? (/neck|head/i.test(key) ? ['head'] : /pelvis/i.test(key) ? ['pelvis'] : /twist/i.test(key) ? ['chest', 'pelvis'] : ['chest'])
        : /^Sh/.test(k) ? [side + 'Sh'] : /Elbow/.test(k) ? [side + 'El'] : /Pron|Wrist/.test(k) ? [side + 'Wr']
        : /^Hip/.test(k) ? [side + 'Hip'] : /Knee/.test(k) ? [side + 'Kn'] : [side + 'An'];
      for (const n of names) if (marks[n]) marks[n].visible = true;
    }

    function loadHuman() {
      if (!root.fetch) return;
      fetch('models/human.glb').then(r => r.ok ? r.arrayBuffer() : Promise.reject()).then(buf => {
        const { json, accessor, imageBytes } = parseGlb(buf);
        const boneList = [];
        const nodes = json.nodes;
        const boneNodes = json.skins[0].joints;
        boneNodes.forEach((ni, i) => {
          const bone = new THREE.Bone(); bone.name = nodes[ni].name;
          const t = nodes[ni].translation || [0, 0, 0];
          bone.position.set(t[0], t[1], t[2]);
          boneList[i] = bone; bones[bone.name] = bone;
        });
        boneNodes.forEach((ni, i) => {
          const kids = nodes[ni].children || [];
          for (const c of kids) {
            const bi = boneNodes.indexOf(c);
            if (bi >= 0) boneList[i].add(boneList[bi]);
          }
        });
        const rootBone = boneList[boneNodes.indexOf(json.skins[0].skeleton)] || boneList[0];
        const arm = new THREE.Group(); arm.add(rootBone); body.add(arm);
        arm.updateMatrixWorld(true);
        const skeleton = new THREE.Skeleton(boneList);

        const prims = json.meshes[0].primitives;
        const texJobs = prims.map(prim => {
          const mat = json.materials[prim.material] || {};
          const pbr = mat.pbrMetallicRoughness || {};
          const texInfo = pbr.baseColorTexture;
          if (!texInfo || !json.textures) return Promise.resolve(null);
          const src = json.textures[texInfo.index].source;
          return loadTexture(imageBytes(src));
        });
        Promise.all(texJobs).then(textures => {
          bind.meshes = [];
          prims.forEach((prim, pi) => {
            const pos = accessor(prim.attributes.POSITION);
            const nrm = accessor(prim.attributes.NORMAL);
            const jnt = accessor(prim.attributes.JOINTS_0);
            const wgt = accessor(prim.attributes.WEIGHTS_0);
            const skinIdx = new Float32Array(jnt.length); for (let i = 0; i < jnt.length; i++) skinIdx[i] = jnt[i];
            const geo = new THREE.BufferGeometry();
            geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
            geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
            geo.setAttribute('skinIndex', new THREE.BufferAttribute(skinIdx, 4));
            geo.setAttribute('skinWeight', new THREE.BufferAttribute(wgt, 4));
            if (prim.attributes.TEXCOORD_0 != null) {
              geo.setAttribute('uv', new THREE.BufferAttribute(accessor(prim.attributes.TEXCOORD_0), 2));
            }
            geo.setIndex(new THREE.BufferAttribute(accessor(prim.indices), 1));
            const src = json.materials[prim.material] || {};
            const pbr = src.pbrMetallicRoughness || {};
            const col = pbr.baseColorFactor || [0.76, 0.57, 0.46, 1];
            const mat = new THREE.MeshStandardMaterial({
              color: new THREE.Color(col[0], col[1], col[2]),
              map: textures[pi] || null,
              roughness: pbr.roughnessFactor == null ? 0.7 : pbr.roughnessFactor,
              metalness: 0,
              skinning: true,
              side: src.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
              transparent: false,
              alphaTest: src.alphaMode === 'MASK' ? (src.alphaCutoff || 0.35) : 0
            });
            const mesh = new THREE.SkinnedMesh(geo, mat);
            mesh.name = src.name || '';
            mat.name = src.name || '';
            mesh.userData.clothedMat = mat;
            mesh.castShadow = src.name !== 'Hair' && src.name !== 'Brows';
            mesh.frustumCulled = false;
            arm.add(mesh); mesh.bind(skeleton);
            bind.meshes.push(mesh);
            if (src.name === 'Skin') {
              human = mesh;
              bind.gridMat = gridMaterial();
              mesh.material = bind.gridMat;
              const lines = new THREE.SkinnedMesh(geo, wireLineMaterial());
              lines.name = 'SkinLines';
              lines.frustumCulled = false;
              arm.add(lines); lines.bind(skeleton);
              bind.meshes.push(lines);
              bind.lines = lines;
            }
          });
          if (!human) human = bind.meshes[0];
          bind.arm = arm; bind.root = rootBone; bind.skeleton = skeleton;
          bind.pos = {};
          const held = body.position.clone();
          body.position.set(0, 0, 0);
          body.updateMatrixWorld(true);
          skeleton.calculateInverses();
          for (const b of boneList) { const p = new THREE.Vector3(); b.getWorldPosition(p); bind.pos[b.name] = p.clone(); }
          body.position.copy(held);
          body.updateMatrixWorld(true);
          ready = true;
          applyLook();
          if (lastDraw) update(lastDraw.tr, lastDraw.i, lastDraw.u, lastDraw.opts);
        }).catch(() => { ready = false; });
      }).catch(() => { ready = false; });
    }
    loadHuman();

    function setWorldQuaternion(bone, worldQ) {
      const parentQ = new THREE.Quaternion();
      if (bone.parent) bone.parent.getWorldQuaternion(parentQ);
      bone.quaternion.copy(parentQ.invert()).multiply(worldQ);
    }
    function aim(bone, child, target, twist) {
      if (!bone || !child || !target) return;
      body.updateMatrixWorld(true);
      const parentQ = new THREE.Quaternion();
      if (bone.parent) bone.parent.getWorldQuaternion(parentQ);
      const head = new THREE.Vector3(); bone.getWorldPosition(head);
      const desired = target.clone().sub(head);
      if (desired.lengthSq() < 1e-8) return;
      desired.normalize();
      // Bring the world direction into the bone's parent space, then swing the bind child offset onto it.
      const desiredLocal = desired.clone().applyQuaternion(parentQ.clone().invert());
      const bindDir = child.position.clone();
      if (bindDir.lengthSq() < 1e-10) return;
      bindDir.normalize();
      bone.quaternion.setFromUnitVectors(bindDir, desiredLocal);
      // Shortest-arc aiming leaves the roll free. Lock local +Z to the body facing so the
      // chest, knees, and head do not spin to the side or turn around.
      if (twist && twist.lengthSq() > 1e-8) {
        body.updateMatrixWorld(true);
        const axis = desired;
        const worldQ = bone.getWorldQuaternion(new THREE.Quaternion());
        const z = new THREE.Vector3(0, 0, 1).applyQuaternion(worldQ);
        const zProj = z.addScaledVector(axis, -z.dot(axis));
        const tProj = twist.clone().addScaledVector(axis, -twist.dot(axis));
        if (zProj.lengthSq() > 1e-6 && tProj.lengthSq() > 1e-6) {
          zProj.normalize(); tProj.normalize();
          const ang = Math.atan2(new THREE.Vector3().crossVectors(zProj, tProj).dot(axis), Math.max(-1, Math.min(1, zProj.dot(tProj))));
          worldQ.premultiply(new THREE.Quaternion().setFromAxisAngle(axis, ang));
          setWorldQuaternion(bone, worldQ);
        }
      }
      body.updateMatrixWorld(true);
    }

    function worldOf(bone) {
      const p = new THREE.Vector3(); bone.getWorldPosition(p); return p;
    }
    function reachArm(side, elbowTarget, wristTarget) {
      const upper = bones['upperarm01.' + side], mid = bones['lowerarm01.' + side], end = bones['wrist.' + side];
      if (!upper || !mid || !end) return;
      body.updateMatrixWorld(true);
      const a = worldOf(upper), b = worldOf(mid), c = worldOf(end);
      const lab = Math.max(1e-4, a.distanceTo(b)), lcb = Math.max(1e-4, c.distanceTo(b));
      const toTarget = wristTarget.clone().sub(a);
      let dist = toTarget.length() || 1e-4;
      const maxd = lab + lcb - 1e-3, mind = Math.abs(lab - lcb) + 1e-3;
      dist = Math.min(maxd, Math.max(mind, dist));
      const dir = toTarget.normalize();
      let pole = elbowTarget.clone().sub(a);
      pole.addScaledVector(dir, -pole.dot(dir));
      if (pole.lengthSq() < 1e-8) pole = new THREE.Vector3().crossVectors(dir, Y);
      if (pole.lengthSq() < 1e-8) pole = new THREE.Vector3(1, 0, 0);
      pole.normalize();
      const cosA = Math.max(-1, Math.min(1, (lab * lab + dist * dist - lcb * lcb) / (2 * lab * dist)));
      const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
      const elbowPos = a.clone().addScaledVector(dir, cosA * lab).addScaledVector(pole, sinA * lab);
      const twist = wristTarget.clone().sub(a);
      aim(bones['upperarm01.' + side], bones['upperarm02.' + side], elbowPos, twist);
      aim(bones['upperarm02.' + side], bones['lowerarm01.' + side], elbowPos, twist);
      aim(bones['lowerarm01.' + side], bones['lowerarm02.' + side], wristTarget, twist);
      aim(bones['lowerarm02.' + side], bones['wrist.' + side], wristTarget, twist);
    }
    function poseHuman(G) {
      if (!ready || !bind.arm) return;
      const arm = bind.arm;
      arm.position.set(0, 0, 0); arm.quaternion.identity(); arm.scale.set(1, 1, 1);
      bind.skeleton.bones.forEach(b => { b.quaternion.identity(); });
      arm.updateMatrixWorld(true);

      const hip = new THREE.Vector3().addVectors(G(23), G(24)).multiplyScalar(0.5);
      const sh = new THREE.Vector3().addVectors(G(11), G(12)).multiplyScalar(0.5);
      const head = new THREE.Vector3().addVectors(G(7), G(8)).multiplyScalar(0.5);
      // Scale to the tracked legs. Matching the torso made the legs too long, so a standing
      // player was drawn with the knees pushed past the tracked knees and the feet folded under.
      const bindLeg = (bind.pos['upperleg01.L'] && bind.pos['foot.L'] && bind.pos['upperleg01.R'] && bind.pos['foot.R'])
        ? (bind.pos['upperleg01.L'].distanceTo(bind.pos['foot.L']) + bind.pos['upperleg01.R'].distanceTo(bind.pos['foot.R'])) / 2
        : 0.79;
      const trackedLeg = (G(23).distanceTo(G(27)) + G(24).distanceTo(G(28))) / 2;
      const s = Math.max(0.55, Math.min(1.45, (trackedLeg || 0.75) / Math.max(0.3, bindLeg)));
      arm.scale.setScalar(s);

      // Match the mesh facing to the tracked shoulders. Bind right-shoulder is on -X, and the
      // mesh faces +Z. Tracked landmark 12 is the player's right shoulder.
      const up = sh.clone().sub(hip); if (up.lengthSq() < 1e-8) up.set(0, 1, 0); else up.normalize();
      const right = G(12).clone().sub(G(11)); right.addScaledVector(up, -right.dot(up));
      if (right.lengthSq() < 1e-8) right.set(1, 0, 0); else right.normalize();
      const forward = G(0).clone().sub(sh);
      forward.addScaledVector(up, -forward.dot(up)).addScaledVector(right, -forward.dot(right));
      if (forward.lengthSq() < 1e-8) forward.crossVectors(right, up);
      forward.normalize();
      const trackedBasis = new THREE.Matrix4().makeBasis(right, up, forward);
      // Bind mesh: person's right runs toward -X, up is +Y, face is +Z.
      const bindBasis = new THREE.Matrix4().makeBasis(new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1));
      const align = trackedBasis.multiply(bindBasis.invert());
      arm.quaternion.setFromRotationMatrix(align);

      arm.position.set(0, 0, 0);
      body.updateMatrixWorld(true);
      const rootNow = worldOf(bind.root);
      arm.position.set(hip.x - rootNow.x, hip.y - rootNow.y, hip.z - rootNow.z);
      body.updateMatrixWorld(true);
      // Keep the bind pose as the skinning reference. Rebinding after the armature turns
      // makes the mesh ignore the posed bones.

      const faceHint = forward;
      const spine = ['spine05', 'spine04', 'spine03', 'spine02', 'spine01'];
      for (let i = 0; i < spine.length; i++) {
        const child = i < spine.length - 1 ? bones[spine[i + 1]] : bones.neck01;
        const target = i < spine.length - 1 ? hip.clone().lerp(sh, (i + 1) / spine.length) : sh.clone().lerp(head, 0.2);
        aim(bones[spine[i]], child, target, faceHint);
      }
      aim(bones.neck01, bones.neck02, head, faceHint);
      aim(bones.neck02, bones.neck03, head, faceHint);
      aim(bones.neck03, bones.head, head, faceHint);
      // Point the face at the tracked nose. Aiming the neck only moves the head bone; it does
      // not keep the face toward the camera, and the head can tip down.
      const faceDir = G(0).clone().sub(head);
      if (faceDir.lengthSq() < 1e-6) faceDir.copy(forward);
      faceDir.normalize();
      // The nose sits a little below the ears, which tipped the face down. Keep the
      // tracked look, but do not let the head hang.
      faceDir.lerp(forward, 0.45).normalize();
      let headUp = head.clone().sub(sh);
      if (headUp.lengthSq() < 1e-6) headUp.set(0, 1, 0);
      headUp.normalize();
      const headRight = new THREE.Vector3().crossVectors(headUp, faceDir);
      if (headRight.lengthSq() < 1e-6) headRight.set(1, 0, 0);
      headRight.normalize();
      headUp.crossVectors(faceDir, headRight).normalize();
      const headBasis = new THREE.Matrix4().makeBasis(headRight, headUp, faceDir);
      setWorldQuaternion(bones.head, new THREE.Quaternion().setFromRotationMatrix(headBasis));
      body.updateMatrixWorld(true);

      reachArm('L', G(13), G(15));
      reachArm('R', G(14), G(16));
      const leg = (side, hp, kn, an, toe) => {
        const upper = bones['upperleg01.' + side], kneeBone = bones['lowerleg01.' + side], foot = bones['foot.' + side];
        if (!upper || !kneeBone || !foot) return;
        body.updateMatrixWorld(true);
        const hipPos = worldOf(upper), kneeNow = worldOf(kneeBone), ankleNow = worldOf(foot);
        const lab = Math.max(1e-4, hipPos.distanceTo(kneeNow)), lcb = Math.max(1e-4, kneeNow.distanceTo(ankleNow));
        const ankle = G(an);
        const toAnkle = ankle.clone().sub(hipPos);
        let dist = toAnkle.length() || 1e-4;
        const maxd = lab + lcb - 1e-3, mind = Math.abs(lab - lcb) + 1e-3;
        dist = Math.min(maxd, Math.max(mind, dist));
        const dir = toAnkle.normalize();
        let pole = G(kn).clone().sub(hipPos);
        pole.addScaledVector(dir, -pole.dot(dir));
        if (pole.lengthSq() < 1e-8) pole = faceHint.clone().addScaledVector(dir, -faceHint.dot(dir));
        if (pole.lengthSq() < 1e-8) pole = new THREE.Vector3(0, 0, 1);
        pole.normalize();
        const cosA = Math.max(-1, Math.min(1, (lab * lab + dist * dist - lcb * lcb) / (2 * lab * dist)));
        const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
        const knee = hipPos.clone().addScaledVector(dir, cosA * lab).addScaledVector(pole, sinA * lab);
        aim(bones['upperleg01.' + side], bones['upperleg02.' + side], knee, pole);
        aim(bones['upperleg02.' + side], bones['lowerleg01.' + side], knee, pole);
        aim(bones['lowerleg01.' + side], bones['lowerleg02.' + side], ankle, pole);
        aim(bones['lowerleg02.' + side], foot, ankle, pole);
        const toeTarget = G(toe);
        const toeDir = toeTarget.clone().sub(ankle);
        if (toeDir.lengthSq() > 1e-6) {
          toeDir.normalize();
          const footUp = new THREE.Vector3(0, 1, 0);
          const footRight = new THREE.Vector3().crossVectors(footUp, toeDir);
          if (footRight.lengthSq() > 1e-6) {
            footRight.normalize();
            footUp.crossVectors(toeDir, footRight).normalize();
            // Bind toes point forward (+Z). Keep the sole down and the toe toward the tracked toe.
            const footBasis = new THREE.Matrix4().makeBasis(footRight, footUp, toeDir);
            setWorldQuaternion(foot, new THREE.Quaternion().setFromRotationMatrix(footBasis));
          }
        }
      };
      leg('L', 23, 25, 27, 31); leg('R', 24, 26, 28, 32);
      bind.skeleton.update();
    }

    function orient(m, x, y, z) { const m4 = new THREE.Matrix4().makeBasis(x, y, z); m.quaternion.setFromRotationMatrix(m4); }

    /* tr: track from SwingLab (tr.w world series). i, u: sample index and fraction to the next sample. */
    function update(tr, i, u, opts) {
      lastDraw = { tr, i, u, opts };
      const w = tr.w, j2 = Math.min(i + 1, tr.T - 1); feetY = tr.feetY || 0.9;
      if (tr.place) {
        place = { x: tr.place.x[i] + (tr.place.x[j2] - tr.place.x[i]) * u, z: tr.place.z[i] + (tr.place.z[j2] - tr.place.z[i]) * u };
      } else place = { x: 0, z: 0 };
      body.position.set(place.x, 0, place.z);
      body.updateMatrixWorld(true);
      paintTrail();
      const at = (j, out) => out.set(
        w[j].x[i] + (w[j].x[j2] - w[j].x[i]) * u,
        feetY - (w[j].y[i] + (w[j].y[j2] - w[j].y[i]) * u),
        -(w[j].z[i] + (w[j].z[j2] - w[j].z[i]) * u)
      );
      const pt = {}; const G = j => pt[j] || (pt[j] = at(j, new THREE.Vector3()));
      const Gw = j => G(j).clone().add(body.position);
      try { poseHuman(Gw); } catch (e) { /* keep the last good pose if a joint is missing */ }

      const markAt = (name, p) => { if (marks[name]) marks[name].position.copy(p); };
      markAt('head', new THREE.Vector3().addVectors(G(7), G(8)).multiplyScalar(0.5));
      markAt('chest', new THREE.Vector3().addVectors(G(11), G(12)).multiplyScalar(0.5));
      markAt('pelvis', new THREE.Vector3().addVectors(G(23), G(24)).multiplyScalar(0.5));
      markAt('leftSh', G(11)); markAt('rightSh', G(12));
      markAt('leftEl', G(13)); markAt('rightEl', G(14));
      markAt('leftWr', G(15)); markAt('rightWr', G(16));
      markAt('leftHip', G(23)); markAt('rightHip', G(24));
      markAt('leftKn', G(25)); markAt('rightKn', G(26));
      markAt('leftAn', G(27)); markAt('rightAn', G(28));
      lastAnchors = {
        head: Gw(0).toArray(), chest: new THREE.Vector3().addVectors(Gw(11), Gw(12)).multiplyScalar(0.5).toArray(),
        leftWr: Gw(15).toArray(), rightWr: Gw(16).toArray(),
        leftEl: Gw(13).toArray(), rightEl: Gw(14).toArray(),
        pelvis: new THREE.Vector3().addVectors(Gw(23), Gw(24)).multiplyScalar(0.5).toArray()
      };
      if (bones.head) {
        body.updateMatrixWorld(true);
        const hp = new THREE.Vector3(); bones.head.getWorldPosition(hp);
        const hq = new THREE.Quaternion(); bones.head.getWorldQuaternion(hq);
        headCover.position.copy(hp).add(new THREE.Vector3(0, 0.035, 0.048).applyQuaternion(hq));
        headCover.quaternion.copy(hq);
        headCover.visible = look === 'wireframe';
      }
      if (look === 'wireframe' && bones.spine01 && bones.head) {
        const shL = worldOf(bones['upperarm01.L'] || bones['clavicle.L']);
        const shR = worldOf(bones['upperarm01.R'] || bones['clavicle.R']);
        const hipL = worldOf(bones['upperleg01.L']);
        const hipR = worldOf(bones['upperleg01.R']);
        const chest = shL.clone().add(shR).multiplyScalar(0.5);
        const pelvis = hipL.clone().add(hipR).multiplyScalar(0.5);
        const neck = worldOf(bones.head);
        const up = chest.clone().sub(pelvis);
        const len = Math.max(0.28, up.length());
        up.normalize();
        const across = shR.clone().sub(shL);
        const shoulderW = Math.max(0.28, across.length());
        if (across.lengthSq() > 1e-6) across.normalize(); else across.set(1, 0, 0);
        torsoMesh.position.copy(pelvis).lerp(chest, 0.55);
        torsoMesh.quaternion.setFromUnitVectors(Y, up);
        torsoMesh.scale.set(shoulderW * 0.92, len * 1.15, shoulderW * 0.62);
        hipMesh.position.copy(pelvis).addScaledVector(up, -0.02);
        hipMesh.quaternion.copy(torsoMesh.quaternion);
        hipMesh.scale.set(shoulderW * 0.78, 0.20, shoulderW * 0.55);
        neckMesh.position.copy(chest).lerp(neck, 0.42);
        neckMesh.quaternion.copy(torsoMesh.quaternion);
        neckMesh.scale.set(0.09, 0.12, 0.09);
        shoulderMesh.L.position.copy(shL);
        shoulderMesh.R.position.copy(shR);
        const placeUpper = (side, shoulder) => {
          const elbowBone = bones['lowerarm01.' + side];
          if (!elbowBone) return;
          const elbow = worldOf(elbowBone);
          const dir = elbow.clone().sub(shoulder);
          const armLen = Math.max(0.12, dir.length());
          upperMesh[side].position.copy(shoulder).lerp(elbow, 0.42);
          upperMesh[side].quaternion.setFromUnitVectors(Y, dir.normalize());
          upperMesh[side].scale.set(0.075, armLen * 0.72, 0.075);
        };
        placeUpper('L', shL); placeUpper('R', shR);
        const placeThigh = (side, hip) => {
          const kneeBone = bones['lowerleg01.' + side];
          if (!kneeBone) return;
          const knee = worldOf(kneeBone);
          const dir = knee.clone().sub(hip);
          const legLen = Math.max(0.16, dir.length());
          thighMesh[side].position.copy(hip).lerp(knee, 0.38);
          thighMesh[side].quaternion.setFromUnitVectors(Y, dir.normalize());
          thighMesh[side].scale.set(0.09, legLen * 0.62, 0.09);
        };
        placeThigh('L', hipL); placeThigh('R', hipR);
        core.visible = true;
      } else core.visible = false;

      const side = opts.paddle;
      paddle.visible = side === 0 || side === 1;
      faceTick.visible = false;
      lastPaddle = null;
      if (paddle.visible) {
        const wrJ = side === 0 ? 15 : 16, elJ = side === 0 ? 13 : 14, ixJ = side === 0 ? 19 : 20, pkJ = side === 0 ? 17 : 18;
        const wr = G(wrJ), el = G(elJ), ix = G(ixJ), pk = G(pkJ);
        const hand = {
          wrist: [wr.x, wr.y, wr.z], elbow: [el.x, el.y, el.z],
          index: [ix.x, ix.y, ix.z], pinky: [pk.x, pk.y, pk.z]
        };
        const torsoM = G(11).distanceTo(G(23)) || 0.5;
        const metresPerPx = torsoM / Math.max(1, tr.torso || 1);
        const measOn = tr.paddle && tr.paddle.found && (tr.paddle.found[i] || (u > 0.5 && tr.paddle.found[j2]));
        let pose;
        if (measOn && root.PaddleTrack) {
          const src = tr.paddle.found[i] ? i : j2;
          const ang = tr.paddle.angle[src];
          const length = tr.paddle.length ? tr.paddle.length[src] : torsoM / metresPerPx * 0.8;
          pose = PaddleTrack.poseFromMeasure({
            angle: ang, length, width: tr.paddle.width ? tr.paddle.width[src] : length * 0.5, open: tr.paddle.open[src]
          }, hand, metresPerPx);
        } else if (root.PaddleTrack) {
          pose = PaddleTrack.poseFromHand(hand);
        } else {
          const hz2 = new THREE.Vector3().addVectors(ix, pk).multiplyScalar(0.5).sub(wr).normalize();
          pose = { origin: [wr.x, wr.y, wr.z], shaft: [hz2.x, hz2.y, hz2.z], face: [0, 1, 0], across: [1, 0, 0], measured: false };
        }
        const px = new THREE.Vector3(pose.across[0], pose.across[1], pose.across[2]);
        const py = new THREE.Vector3(pose.face[0], pose.face[1], pose.face[2]);
        const pz = new THREE.Vector3(pose.shaft[0], pose.shaft[1], pose.shaft[2]);
        paddle.scale.setScalar(1);
        paddle.position.set(pose.origin[0], pose.origin[1], pose.origin[2]);
        orient(paddle, px, py, pz);
        faceTick.position.copy(paddle.position).addScaledVector(pz, 0.22);
        faceTick.setDirection(py); faceTick.visible = look !== 'wireframe';
        const faceCentre = paddle.position.clone().addScaledVector(pz, 0.26);
        lastAnchors.paddle = [faceCentre.x + place.x, faceCentre.y, faceCentre.z + place.z];
        lastAnchors.grip = [paddle.position.x + place.x, paddle.position.y, paddle.position.z + place.z];
        if (look === 'wireframe' && showBall) {
          ball.visible = true;
          ball.position.copy(faceCentre).addScaledVector(py, 0.08).add(body.position);
        } else ball.visible = false;
        lastPaddle = {
          origin: pose.origin.slice(), grip: (pose.grip || pose.origin).slice(),
          shaft: pose.shaft.slice(), face: pose.face.slice(), across: pose.across.slice(),
          measured: !!pose.measured,
          worldOrigin: [pose.origin[0] + place.x, pose.origin[1], pose.origin[2] + place.z]
        };
      }
      trailGeo.setDrawRange(0, Math.max(0, Math.min(trailCount, opts.trailUpTo || 0)));
      trail.visible = look !== 'wireframe' && (opts.trailUpTo || 0) > 1;
      if (!paddle.visible) ball.visible = false;
      setView(view.yaw, view.pitch);
      scene.updateMatrixWorld(true);
      renderer.render(scene, cam);
    }
    applyLook();
    setView(view.yaw, view.pitch, view.dist);
    function paddlePose() {
      if (!paddle.visible || !lastPaddle) return lastPaddle;
      const shaft = new THREE.Vector3(0, 0, 1).applyQuaternion(paddle.quaternion);
      const face = new THREE.Vector3(0, 1, 0).applyQuaternion(paddle.quaternion);
      const across = new THREE.Vector3(1, 0, 0).applyQuaternion(paddle.quaternion);
      return {
        origin: [paddle.position.x, paddle.position.y, paddle.position.z],
        grip: [paddle.position.x + shaft.x * 0.065, paddle.position.y + shaft.y * 0.065, paddle.position.z + shaft.z * 0.065],
        shaft: [shaft.x, shaft.y, shaft.z],
        face: [face.x, face.y, face.z],
        across: [across.x, across.y, across.z],
        measured: lastPaddle.measured,
        worldOrigin: [paddle.position.x + place.x, paddle.position.y, paddle.position.z + place.z]
      };
    }
    function frameView(yaw, pitch) {
      const pose = paddlePose();
      const tx = place.x + (pose ? pose.grip[0] * 0.35 : 0);
      const ty = pose ? Math.max(1.05, pose.grip[1]) : 1.05;
      const tz = place.z + (pose ? pose.grip[2] * 0.35 : 0);
      const dist = 3.8, cp = Math.cos(pitch || 0.06);
      cam.position.set(tx + Math.sin(yaw) * cp * dist, ty + Math.sin(pitch || 0.06) * dist, tz + Math.cos(yaw) * cp * dist);
      cam.up.set(0, 1, 0); cam.lookAt(tx, ty, tz);
      renderer.render(scene, cam);
    }
    function meshPoint(name) {
      const bone = bones[name];
      if (!bone) return null;
      body.updateMatrixWorld(true);
      const p = new THREE.Vector3(); bone.getWorldPosition(p);
      return [p.x - body.position.x, p.y - body.position.y, p.z - body.position.z];
    }
    function meshWrist(side) { return meshPoint(side === 0 ? 'wrist.L' : 'wrist.R'); }
    function project(p) {
      if (!p) return null;
      const v = new THREE.Vector3(p[0], p[1], p[2]).project(cam);
      const el = renderer.domElement;
      const w = el.clientWidth || el.width, h = el.clientHeight || el.height;
      return [(v.x * 0.5 + 0.5) * w, (-v.y * 0.5 + 0.5) * h, v.z];
    }
    function anchors() {
      const out = {};
      for (const k of Object.keys(lastAnchors)) out[k] = project(lastAnchors[k]);
      const netY = project([place.x, 0.88, place.z + 0.58]);
      if (netY) out.net = netY;
      return out;
    }
    function viewCanvas() { return renderer.domElement; }
    return { update, setView, resize, setTrail, highlight, ready: () => ready, paddlePose, frameView, meshWrist, meshPoint,
      setLook, teachingView, setBall, anchors, project, canvas: viewCanvas, look: () => look };
  }
  root.Figure = { create };
})(typeof globalThis !== 'undefined' ? globalThis : this);
