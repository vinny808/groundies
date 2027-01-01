"""GPU step as a plain function, shared by modal_app.py's batch function and serve_app.py's web endpoint.
Finds the players, fits a 3D body to each in every frame, outlines each paddle, and writes <clip_dir>/out/shot.npz."""


_M = {}   # models stay loaded between calls in the same container


def run_core(clip_dir, max_players=4, progress=lambda msg: None, focus=None, pick=None, anyone=False, scout=False):
    """focus=(frame, x, y): keep the players nearest that picture point at that frame (the hitter first).
    pick=dict(img, x, y): the user tapped a player at (x, y), as shares of the width and height, on the still at img.
    With focus, the hit is kept only if that player (recognised by their clothes: who.py) is the one at the ball."""
    import sys, os, time
    import numpy as np, cv2, torch
    out = {}
    t_all = time.time()
    cap = cv2.VideoCapture(f"{clip_dir}/clip.mp4")
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    T = len(frames)
    H, W = frames[0].shape[:2]
    out["frames"] = T
    sc_px = W / 1280.0

    progress('Finding people and paddles')
    # 1. People and rackets in every frame (COCO Mask R-CNN: class 0 person, class 38 tennis racket).
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    cfg = get_cfg()
    name = "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"
    cfg.merge_from_file(model_zoo.get_config_file(name))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(name)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    cfg.INPUT.MIN_SIZE_TEST = min(H, 1320)
    cfg.INPUT.MAX_SIZE_TEST = 2400
    cfg.TEST.DETECTIONS_PER_IMAGE = 300
    dkey = ("det", cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST)
    if dkey not in _M:
        _M[dkey] = DefaultPredictor(cfg)
    det = _M[dkey]
    t0 = time.time()
    if focus is not None:                       # quick look first: is anybody near the ball at the moment in question?
        ff, fx, fy = focus
        near = False
        for i in sorted({int(np.clip(ff + d, 0, T - 1)) for d in (-3, 0, 3)}):
            inst = det(frames[i])["instances"].to("cpu")
            cl = inst.pred_classes.numpy(); sc = inst.scores.numpy(); bx = inst.pred_boxes.tensor.numpy()
            for q in range(len(cl)):
                if cl[q] == 0 and sc[q] > 0.6 and np.hypot(max(bx[q][0] - fx, 0, fx - bx[q][2]), max(bx[q][1] - fy, 0, fy - bx[q][3])) < 150 * sc_px:
                    near = True
        if not near:
            raise RuntimeError("no player near the ball")
    def tapped_look():
        """What the tapped player looks like, worked out once per job; False if the tap was not on a player."""
        import who
        key = ("who", pick["img"], pick["x"], pick["y"])
        if key not in _M:                           # what the tapped player looks like, worked out once per job
            im = cv2.imread(pick["img"]); _M[key] = False
            if im is not None:
                inst = det(im)["instances"].to("cpu"); ok_ = (inst.pred_classes.numpy() == 0) & (inst.scores.numpy() > 0.5)
                pb = inst.pred_boxes.tensor.numpy()[ok_]
                kq = who.tapped(pb, pick["x"] * im.shape[1], pick["y"] * im.shape[0])
                if kq is not None:
                    _M[key] = who.look(im, pb[kq])
        return _M[key]
    if pick is not None and focus is None:      # scouting: without a player under the tap there is nobody to follow,
        ref0 = tapped_look()                    # so say so before the costly look at every frame
        if ref0 is None or ref0 is False:
            raise RuntimeError("no player: the tap was not on a player")
    people, rackets = [], []
    for fr in frames:
        inst = det(fr)["instances"].to("cpu")
        cl = inst.pred_classes.numpy(); sc = inst.scores.numpy(); bx = inst.pred_boxes.tensor.numpy()
        keep = [q for q in range(len(cl)) if cl[q] == 38 and sc[q] > 0.5]
        mk = inst.pred_masks[keep].numpy() if keep else []
        people.append([(bx[q], float(sc[q])) for q in range(len(cl)) if cl[q] == 0 and sc[q] > 0.6])
        rackets.append([(bx[q], float(sc[q]), mk[j]) for j, q in enumerate(keep)])
    out["detect_secs"] = round(time.time() - t0, 1)
    torch.cuda.empty_cache()

    # 2. Link people across frames by box overlap.
    def iou(a, b):
        x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
    tracks = []
    for i, dets in enumerate(people):
        used = set()
        for tr in tracks:
            if i - tr["last"] > 8:
                continue
            best = max(((iou(tr["box"], b), q) for q, (b, s) in enumerate(dets) if q not in used), default=(0, -1))
            if best[0] > 0.3:
                tr["boxes"][i] = dets[best[1]][0]; tr["box"] = dets[best[1]][0]; tr["last"] = i; used.add(best[1])
        for q, (b, s) in enumerate(dets):
            if q not in used:
                tracks.append({"boxes": {i: b}, "box": b, "last": i})

    # 3. Players = upright people, in view for most of the clip, who are holding a paddle.
    #    When scouting, a player who runs out of the picture and back is still a player: the parts of one person
    #    are joined (same clothes, never in view at the same time), and a shorter time in view is enough.
    import track_join
    scouting = focus is None and (scout or anyone)
    if scouting:
        import who as _who
        tracks = track_join.join(tracks, lambda tr: track_join.look_of(tr, frames, _who.look), _who.same, _who.SAME_MIN)
    share = track_join.SCOUT_SHARE if scouting else 0.6
    cand = []
    why = {"short": 0, "cut_off_bottom": 0, "cut_off_top": 0, "small": 0, "not_upright": 0}
    for tr in tracks:
        if len(tr["boxes"]) < share * T: why["short"] += 1; continue
        B = np.array(list(tr["boxes"].values()))
        h = np.median(B[:, 3] - B[:, 1]); wd = np.median(B[:, 2] - B[:, 0])
        if np.median(B[:, 3]) > H - 6: why["cut_off_bottom"] += 1; continue
        if np.median(B[:, 1]) < 6: why["cut_off_top"] += 1; continue
        if h < 0.07 * H: why["small"] += 1; continue
        if h / max(wd, 1) < 1.1: why["not_upright"] += 1; continue
        nr = 0
        for i, b in tr["boxes"].items():
            mx = 0.3 * (b[2] - b[0]) + 10; my = 0.1 * (b[3] - b[1])
            if any(b[0] - mx < (r[0][0] + r[0][2]) / 2 < b[2] + mx and b[1] - my < (r[0][1] + r[0][3]) / 2 < b[3] + my
                   for r in rackets[i]):
                nr += 1
        tr["racket_frac"] = nr / len(tr["boxes"])
        cand.append((h * wd, tr))
    with_r = sorted([c for c in cand if c[1]["racket_frac"] >= 0.15], key=lambda c: -c[0])
    if focus is not None:
        ff, fx, fy = focus
        pool = with_r or sorted(cand, key=lambda c: -c[0])

        def gap(tr):
            ks = sorted(tr["boxes"])
            b = [np.interp(ff, ks, [tr["boxes"][k][c] for k in ks]) for c in range(4)]
            return float(np.hypot(max(b[0] - fx, 0, fx - b[2]), max(b[1] - fy, 0, fy - b[3])))
        with_r = sorted(pool, key=lambda c: gap(c[1]))
        out["focus_gap_px"] = [round(gap(c[1])) for c in with_r[:max_players]]
        if pick is not None:
            import who
            ref = tapped_look()
            if ref is None or ref is False:
                out["pick"] = "tap was not on a player: following whoever is at the ball"
            else:
                def looks(tr):
                    ks = sorted(tr["boxes"], key=lambda k: abs(k - ff))[:3]
                    ls = [x for x in (who.look(frames[k], tr["boxes"][k]) for k in ks) if x is not None]
                    return np.mean(ls, 0) if ls else None
                ls = [looks(c[1]) for c in cand]; kq = who.choose(ref, ls)
                if kq is None or gap(cand[kq][1]) > 150 * sc_px:
                    seen = ", ".join(f"likeness {who.same(ref, l):.2f} at {gap(c[1]):.0f} px from the ball" for c, l in zip(cand, ls))
                    raise RuntimeError("no player: this hit was not by the player you chose (people seen: " + (seen or "none") + ")")
                with_r = [cand[kq]] + [c for c in with_r if c is not cand[kq]]; out["pick"] = "chosen player"
        if not with_r or gap(with_r[0][1]) > 150 * sc_px:      # nobody is near the ball: not a hit, skip the costly steps
            raise RuntimeError("no player near the ball")
    elif pick is not None:                       # scouting: follow the tapped player through this stretch, wherever the ball is
        import who
        ref = tapped_look()
        if ref is None or ref is False:
            raise RuntimeError("no player: the tap was not on a player")
        mid = T // 2

        def looks_mid(tr):
            ks = sorted(tr["boxes"], key=lambda q: abs(q - mid))[:5]
            ls = [x for x in (who.look(frames[q], tr["boxes"][q]) for q in ks) if x is not None]
            return np.mean(ls, 0) if ls else None
        kq = who.choose(ref, [looks_mid(c[1]) for c in cand])
        if kq is None:
            raise RuntimeError("no player: the player you chose is not in this stretch")
        with_r = [cand[kq]]; out["pick"] = "chosen player, followed without the ball"
    if anyone and focus is None and pick is None:
        # Scouting for everyone: people are followed whether or not a racket was spotted with them (the racket
        # detector misses paddles often enough to lose whole pieces). Those seen with one come first, then by size.
        with_r = with_r + [c for c in sorted(cand, key=lambda c: -c[0]) if not any(c is x for x in with_r)]
    players = [c[1] for c in with_r[:max_players]]
    P = len(players)
    players.sort(key=lambda tr: np.median([b[0] for b in tr["boxes"].values()]))   # left to right
    out["people_tracks"] = len(tracks); out["upright_people"] = len(cand); out["players"] = P; out["rejected"] = why
    if P == 0:
        raise RuntimeError("no players found")
    boxes = np.zeros((P, T, 4), np.float32)
    for p, tr in enumerate(players):
        ks = sorted(tr["boxes"])
        for c in range(4):
            boxes[p, :, c] = np.interp(np.arange(T), ks, [tr["boxes"][k][c] for k in ks])
        boxes[p] = boxes[p] + np.array([-12, -10, 12, 10]) * sc_px
    seen = np.stack([track_join.seen(tr["boxes"], T) for tr in players])        # False where the player was out of the picture
    out["player_frames_seen"] = [len(tr["boxes"]) for tr in players]
    out["player_height_px"] = [int(np.median(boxes[p, :, 3] - boxes[p, :, 1])) for p in range(P)]

    progress(f'Fitting 3D bodies to {P} players')
    # 4. 3D body for every player in every frame (SAM 3D Body).
    os.chdir("/opt/sam-3d-body"); sys.path.insert(0, "/opt/sam-3d-body")
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    if "est" not in _M:
        model, mcfg = load_sam_3d_body("/models/sam-3d-body-dinov3/model.ckpt", device=torch.device("cuda"),
                                       mhr_path="/models/sam-3d-body-dinov3/assets/mhr_model.pt")
        _M["mdl"] = model
        _M["est"] = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=mcfg, human_detector=None,
                                       human_segmentor=None, fov_estimator=None)
    est = _M["est"]
    keys = ["pred_vertices", "pred_cam_t", "pred_keypoints_3d", "pred_keypoints_2d", "focal_length"]
    acc = {k: [[] for _ in range(P)] for k in keys}
    fit_acc = [[] for _ in range(P)]                     # the same pose on one standard athletic body (fitbody.py)
    import fitbody
    t0 = time.time()
    for i, fr in enumerate(frames):
        res = est.process_one_image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), bboxes=boxes[:, i])
        for p in range(P):
            r = res[p] if p < len(res) else None
            for k in keys:
                acc[k][p].append(np.asarray(r[k], np.float32) if r is not None else acc[k][p][-1])
            if not scout:                                # kept for the fit body, which is made once the paddle outlines say which hand holds it
                fit_acc[p].append({k_: np.asarray(r[k_], np.float32) for k_ in fitbody.POSE_KEYS} if r is not None else (fit_acc[p][-1] if fit_acc[p] else None))
    out["body_secs"] = round(time.time() - t0, 1)
    out["body_secs_per_player_frame"] = round((time.time() - t0) / (T * P), 3)
    faces = np.asarray(est.faces)
    K2 = np.stack([np.stack(acc["pred_keypoints_2d"][p]) for p in range(P)])
    torch.cuda.empty_cache()

    if scout:
        # Scouting only needs where the body's joints are: the paddle outlines (SAM 2 through every frame) are skipped.
        masks = np.zeros((P, T, H // 2, W // 2), np.bool_); out["paddle_track_secs"] = 0.0; out["scout"] = True
    else:
        progress('Outlining paddles')
        # 5. Paddle outlines: confident racket detections next to exactly one player's wrist become seeds,
        #    and SAM 2 carries each outline through the whole clip. Wrist keypoints: 41 right, 62 left.
        seeds = [dict() for _ in range(P)]
        for i, rs in enumerate(rackets):
            for b, s, m in rs:
                ys, xs = np.where(m)
                if len(xs) < 100 * sc_px or s < 0.75:
                    continue
                d = [min(np.hypot(xs - K2[p, i, w, 0], ys - K2[p, i, w, 1]).min() for w in (41, 62)) for p in range(P)]
                p = int(np.argmin(d)); d2 = sorted(d)
                if d[p] < 30 * sc_px and (len(d2) < 2 or d2[1] > 1.5 * d2[0] + 5) and (i not in seeds[p] or s > seeds[p][i][0]):
                    seeds[p][i] = (s, m)
        out["paddle_seed_frames"] = [len(s) for s in seeds]
        # More starts for the tracker: the paddle boxed in the player's own hand (paddle_seed.py). An extra: if the
        # detector cannot be loaded, the outlines are made as before, from the racket detections alone.
        import paddle_seed
        box_seeds = [dict() for _ in range(P)]; t_owl = time.time()
        try:
            if "owl" not in _M:
                _M["owl"] = paddle_seed.load()
            for p in range(P):
                box_seeds[p] = paddle_seed.seeds(_M["owl"], frames, K2[p])
        except Exception as e:
            out["paddle_box_error"] = f"{type(e).__name__}: {e}"[:300]
        out["paddle_box_secs"] = round(time.time() - t_owl, 1); out["paddle_box_frames"] = [len(b) for b in box_seeds]
        torch.cuda.empty_cache()
        os.makedirs("/tmp/v", exist_ok=True)
        for fn_ in os.listdir("/tmp/v"):
            os.remove(f"/tmp/v/{fn_}")
        for i, fr in enumerate(frames):
            cv2.imwrite(f"/tmp/v/{i:05d}.jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        from sam2.build_sam import build_sam2_video_predictor
        if "sam2" not in _M:
            _M["sam2"] = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", "/opt/sam2w/sam2.1_hiera_large.pt", device="cuda")
        pred = _M["sam2"]
        masks = np.zeros((P, T, H // 2, W // 2), np.bool_)
        t0 = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_path="/tmp/v", offload_video_to_cpu=True)
            first = None
            for p in range(P):
                for k in sorted(seeds[p])[:: max(1, len(seeds[p]) // 10)]:
                    pred.add_new_mask(st, frame_idx=int(k), obj_id=p + 1, mask=torch.from_numpy(seeds[p][k][1]))
                    first = k if first is None else min(first, k)
                for k in paddle_seed.spread([k for k in box_seeds[p] if k not in seeds[p]], 24):
                    pred.add_new_points_or_box(st, frame_idx=int(k), obj_id=p + 1, box=np.array(box_seeds[p][k][1], np.float32))
                    first = k if first is None else min(first, k)
            if first is not None:
                done = np.zeros((P, T), bool)
                for rev in (False, True):
                    for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=int(first), reverse=rev):
                        for j, oid in enumerate(ids):
                            p = int(oid) - 1
                            if done[p, fi]:
                                continue
                            m = (logits[j, 0] > 0).float().cpu().numpy().astype(np.uint8)
                            masks[p, fi] = cv2.resize(m, (W // 2, H // 2), interpolation=cv2.INTER_AREA) > 0
                            done[p, fi] = True
        # The leash: an outline that does not reach this player's hand is somebody else's paddle, or not a paddle.
        dropped = [0] * P
        for p in range(P):
            for i in range(T):
                if masks[p, i].any() and not paddle_seed.leash(masks[p, i], K2[p, i]):
                    masks[p, i] = False; dropped[p] += 1
        out["paddle_frames_dropped"] = dropped
        out["paddle_track_secs"] = round(time.time() - t0, 1)
        out["paddle_frames"] = [int((masks[p].reshape(T, -1).sum(1) > 20).sum()) for p in range(P)]

    # The same pose on the standard athletic body, with the hand that holds the paddle closed round the handle.
    fit_v = None
    if not scout and all(len(fit_acc[p]) == T for p in range(P)) and T:
        try:
            import paddle_seed as PS_
            fit_v = []; grips = []
            for p in range(P):
                hold = PS_.holders(masks[p], K2[p]); grips.append(int(sum(1 for a_ in hold if any(a_))))
                fit_v.append(np.stack([fitbody.fit_vertices(_M["mdl"].head_pose, fit_acc[p][i], left=hold[i][0], right=hold[i][1]) for i in range(T)]))
            fit_v = np.stack(fit_v).astype(np.float16); out["grip_frames"] = grips
        except Exception as e:                           # the studio look is an extra: never lose a clip over it
            fit_v = None; out["fit_error"] = f"{type(e).__name__}: {e}"[:300]

    progress('Saving')
    # 6. Save. Paddle outlines are at half resolution, bit-packed.
    os.makedirs(f"{clip_dir}/out", exist_ok=True)
    np.savez_compressed(
        f"{clip_dir}/out/shot.npz", faces=faces, boxes=boxes, seen=seen, masks=np.packbits(masks, axis=-1),
        mshape=np.array(masks.shape), WH=np.array([W, H]),
        **({"fit_vertices": fit_v} if fit_v is not None else {}),
        **{k: np.stack([np.stack(acc[k][p]) for p in range(P)]).astype(np.float16 if k == "pred_vertices" else np.float32)
           for k in keys})
    out["npz_mb"] = round(os.path.getsize(f"{clip_dir}/out/shot.npz") / 1e6, 1)
    out["total_secs"] = round(time.time() - t_all, 1)
    try:                                                 # what the work really used, to size the machines by measurement
        import resource
        out["peak_ram_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
        out["gpu"] = torch.cuda.get_device_name(0); out["peak_gpu_ram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    except Exception:
        pass
    return out
