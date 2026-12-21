/* 3D figure drawn with three.js from the tracked body points (world landmarks, metres).
   A skinned MakeHuman mesh is driven by the tracked joints. The pickleball paddle uses a
   measured pose when the video tracker is confident, otherwise the hand pose. The player
   stands on a simple court. Figure.create returns null when 3D drawing is not available,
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
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); } catch (e) { return null; }
    renderer.setPixelRatio(Math.min(2, root.devicePixelRatio || 1));
    if (THREE.sRGBEncoding) renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b100e);
    const cam = new THREE.PerspectiveCamera(32, 1, 0.1, 60);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x25322c, 0.85));
    const sun = new THREE.DirectionalLight(0xffffff, 0.9); sun.position.set(2.2, 6.2, 3.4); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 20 });
    scene.add(sun);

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
      paddle.add(slab(outline(0.1, 0.13, 0.4, 0.045), 0.012, 0xd7e23a), slab(outline(0.092, 0.138, 0.392, 0.039), 0.017, 0x1d6a4f), grip);
    }
    const faceTick = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 0.18, 0xd7e23a, 0.05, 0.03);
    faceTick.visible = false; body.add(faceTick);

    const trailGeo = new THREE.BufferGeometry(), trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    trail.frustumCulled = false; scene.add(trail);
    let trailCount = 0, feetY = 0.9, view = { yaw: 0.5, pitch: 0.14 }, lit = null, place = { x: 0, z: 0 }, lastPaddle = null;
    let trailPts = [], trailCols = [];
    let human = null, bones = {}, bind = {}, ready = false, lastDraw = null;

    const v = () => new THREE.Vector3();
    const Y = new THREE.Vector3(0, 1, 0);

    function setView(yaw, pitch, dist) {
      view = { yaw, pitch, dist: dist || view.dist };
      const wide = cam.aspect > 1.25;
      const d = view.dist || (wide ? 3.6 : 3.9), cp = Math.cos(pitch);
      cam.fov = wide ? 36 : 34; cam.updateProjectionMatrix();
      const tx = place.x, tz = place.z;
      cam.position.set(tx + Math.sin(yaw) * cp * d, 1.05 + Math.sin(pitch) * d, tz + Math.cos(yaw) * cp * d);
      cam.up.set(0, 1, 0); cam.lookAt(tx, 0.95, tz);
      renderer.render(scene, cam);
    }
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
            mesh.castShadow = src.name !== 'Hair' && src.name !== 'Brows';
            mesh.frustumCulled = false;
            arm.add(mesh); mesh.bind(skeleton);
            bind.meshes.push(mesh);
            if (src.name === 'Skin') human = mesh;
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
        faceTick.setDirection(py); faceTick.visible = true;
        lastPaddle = {
          origin: pose.origin.slice(), grip: (pose.grip || pose.origin).slice(),
          shaft: pose.shaft.slice(), face: pose.face.slice(), across: pose.across.slice(),
          measured: !!pose.measured,
          worldOrigin: [pose.origin[0] + place.x, pose.origin[1], pose.origin[2] + place.z]
        };
      }
      trailGeo.setDrawRange(0, Math.max(0, Math.min(trailCount, opts.trailUpTo || 0)));
      trail.visible = (opts.trailUpTo || 0) > 1;
      setView(view.yaw, view.pitch);
      scene.updateMatrixWorld(true);
      renderer.render(scene, cam);
    }
    setView(view.yaw, view.pitch);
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
    return { update, setView, resize, setTrail, highlight, ready: () => ready, paddlePose, frameView, meshWrist, meshPoint };
  }
  root.Figure = { create };
})(typeof globalThis !== 'undefined' ? globalThis : this);
