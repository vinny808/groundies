import os, sys, json, numpy as np, cv2
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); import ball_track as track
def court_homography(frame):
    """Ground-plane mapping from the far-side service box of the right half court (view-specific for now).
    Court feet: x = distance from net (kitchen line 7, baseline 22), y = distance from far sideline (centre line 10, near sideline 20)."""
    H,W=frame.shape[:2]; hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    blue=cv2.inRange(hsv,(100,80,60),(125,255,255)); green=cv2.inRange(hsv,(55,60,50),(85,255,255))
    surf=cv2.morphologyEx(cv2.bitwise_or(blue,green),cv2.MORPH_CLOSE,np.ones((25,25),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(surf); surf=(lab==1+np.argmax(st[1:,4])).astype(np.uint8)*255
    white=cv2.bitwise_and(cv2.inRange(hsv,(0,0,170),(180,70,255)),cv2.erode(surf,np.ones((9,9),np.uint8))); thin=cv2.subtract(white,cv2.morphologyEx(white,cv2.MORPH_OPEN,np.ones((13,13),np.uint8)))
    L=cv2.HoughLinesP(thin,1,np.pi/720,threshold=120,minLineLength=int(0.09*W),maxLineGap=40).reshape(-1,4).astype(float)
    ang=np.degrees(np.arctan2(L[:,3]-L[:,1],L[:,2]-L[:,0]))%180; mid=(L[:,:2]+L[:,2:])/2; right=mid[:,0]>W*0.5
    def fit(idx):
        pts=np.vstack([L[idx,:2],L[idx,2:]]); vx,vy,x0,y0=cv2.fitLine(pts.astype(np.float32),cv2.DIST_L2,0,0.01,0.01).ravel(); return np.cross([x0,y0,1],[x0+vx,y0+vy,1])
    def groups(idx,key,tol):
        idx=sorted(idx,key=lambda i:key[i]); g=[[idx[0]]]
        for i in idx[1:]:
            if key[i]-key[g[-1][-1]]<tol: g[-1].append(i)
            else: g.append([i])
        return g
    hz=[i for i in range(len(L)) if right[i] and (ang[i]<12 or ang[i]>168)]; st_=[i for i in range(len(L)) if right[i] and 40<ang[i]<150]
    gh=groups(hz,mid[:,1],0.02*H); gs=groups(st_,mid[:,0],0.05*W)
    gh=sorted(gh,key=lambda g:-sum(np.hypot(*(L[i,2:]-L[i,:2])) for i in g))[:2]; gh=sorted(gh,key=lambda g:np.mean(mid[g,1]))
    gs=[gs[0],gs[-1]]
    far,centre=fit(gh[0]),fit(gh[1]); kit,base=fit(gs[0]),fit(gs[1]); X=lambda a,b:(lambda p:p[:2]/p[2])(np.cross(a,b))
    img=np.array([X(far,kit),X(far,base),X(centre,base),X(centre,kit)],np.float32); crt=np.array([[7,0],[22,0],[22,10],[7,10]],np.float32)
    if not np.isfinite(img).all(): raise ValueError('court lines not found')
    w_=np.linalg.norm(img[1]-img[0]); h_=np.linalg.norm(img[3]-img[0])
    if w_<0.12*W or h_<0.02*H or cv2.contourArea(img)<0.002*W*H or not cv2.isContourConvex(img.reshape(-1,1,2)): raise ValueError('court lines not found')
    return cv2.getPerspectiveTransform(img,crt),img
def find_court(clip,T,ref='auto'):
    """Try a few frames until the court lines are found. Returns (Hm, corners, frame, ref) or (None, None, frame, ref)."""
    refs=[int(ref)] if str(ref)!='auto' else [int(T*q) for q in (0.5,0.3,0.7,0.1,0.9)]; fr=None
    for r in refs:
        cap=cv2.VideoCapture(clip); cap.set(cv2.CAP_PROP_POS_FRAMES,r); ok,fr=cap.read()
        if not ok: continue
        try:
            Hm,corners=court_homography(fr); return Hm,corners,fr,r
        except Exception: continue
    return None,None,fr,refs[0]
def to_court(Hm,p): q=Hm@np.array([p[0],p[1],1.0]); return q[:2]/q[2]
HINT_BEFORE=20   # frames before a swing's fastest moment in which the ball is looked for at the paddle
def analyse(D,clip,ref,fps=None):
    _,ball,keep,C,pan=track.run(clip,f'{D}/shot.npz'); Z=np.load(f'{D}/shot.npz'); shp=tuple(Z['mshape']); masks=np.ascontiguousarray(np.unpackbits(Z['masks'],axis=-1)[...,:shp[3]]).view(bool)
    ball,_=track.off_paddle(ball,masks)      # a bright paddle edge followed as if it were the ball
    W,H=[int(v) for v in Z['WH']]; K2=Z['pred_keypoints_2d']; K3=Z['pred_keypoints_3d']; T=len(C); ev,S=track.events(ball,C,masks,W/1280,boxes=Z['boxes'])
    # Hits-first clips come with the frame where a hit is suspected. If the change-of-path test did not confirm it
    # (the ball is often lost at the paddle), confirm it directly: did the ball come right up to a paddle there?
    hints=json.load(open(f'{D}/hints.json')) if os.path.exists(f'{D}/hints.json') else []
    for h in hints:
        if any(e['kind']=='hit' and -HINT_BEFORE<=e['frame']-h<=10 for e in ev): continue
        best=None
        for f in range(max(0,h-HINT_BEFORE),min(T,h+13)):      # the hand is often fastest after the ball has gone (a reach, then the recovery)
            if not np.isfinite(ball[f,0]): continue
            for p in range(masks.shape[0]):
                ys,xs=np.where(masks[p,f])
                if len(xs)<5: continue
                d=float(np.hypot(xs*2.0-ball[f,0],ys*2.0-ball[f,1]).min())
                if best is None or d<best[0]: best=(d,f,p)
        if best and best[0]<24*W/1280 and not track.on_player(ball,Z['boxes'][best[2]],best[1]):
            d,f,p=best; fit=lambda idx:(np.array([np.polyfit(idx,S[idx,0],1)[0],np.polyfit(idx,S[idx,1],1)[0]]) if len(idx)>=3 else np.zeros(2))
            # The nearest sighting is often a frame or two after the ball has left the paddle (it is hidden at the hit).
            # Carry it back along its outgoing path, through the frames it was not seen in, to where it meets the paddle.
            aft=[q for q in range(f,f+6) if q<T and np.isfinite(ball[q,0])]
            va_=np.array([np.polyfit(aft,ball[aft,0],1)[0],np.polyfit(aft,ball[aft,1],1)[0]]) if len(aft)>=3 else None      # in the picture, like the outlines
            for j in (range(1,5) if va_ is not None else ()):
                q=f-j
                if q<0 or np.isfinite(ball[q,0]): break
                ys,xs=np.where(masks[p,q])
                if len(xs)<5: continue
                dq=float(np.hypot(xs*2.0-(ball[f,0]-va_[0]*j),ys*2.0-(ball[f,1]-va_[1]*j)).min())
                if dq<d: d,best=dq,(dq,q,p)
            f=best[1]
            b_=[q for q in range(f-6,f) if q>=0 and np.isfinite(S[q,0])]; a_=[q for q in range(f+1,f+7) if q<T and np.isfinite(S[q,0])]
            ev=[e for e in ev if abs(e['frame']-f)>6]+[dict(frame=int(f),kind='hit',player=int(p),paddle_gap_px=round(d,1),v_before=[round(float(v),1) for v in fit(b_)],v_after=[round(float(v),1) for v in fit(a_)],change=0.0,confirmed_by='ball at paddle')]
    ev.sort(key=lambda e:e['frame'])
    # one swing is one hit: of several hits by the same player within a second, keep the best supported one
    kept=[]
    for e in ev:
        if e['kind']=='hit' and kept and kept[-1]['kind']=='hit' and kept[-1]['player']==e['player'] and e['frame']-kept[-1]['frame']<=30:
            rank=lambda q:(0 if 'confirmed_by' not in q else 1, q['paddle_gap_px'])
            if rank(e)<rank(kept[-1]): kept[-1]=e
            continue
        kept.append(e)
    ev=kept
    Hm,corners,fr,ref=find_court(clip,T,ref); has=Hm is not None
    toref=lambda p,f:(C[ref]@np.linalg.inv(C[f])@np.array([p[0],p[1],1.0]))[:2]; out=[]; names=['Blue','Orange','Green','Pink']
    for e in ev:
        f=e['frame']
        if e['kind']=='bounce':
            d=dict(frame=int(f),t=round(f/30,2),event='bounce')
            bq=track.at(ball,f)
            if has and bq is not None: c=to_court(Hm,toref(bq,f)); d.update(from_net_ft=round(float(c[0]),1),from_far_sideline_ft=round(float(c[1]),1),in_court=bool(0<=c[0]<=22 and 0<=c[1]<=20),zone='kitchen' if c[0]<7 else 'service court')
            out.append(d)
        if e['kind']=='hit':
            p=e['player']; k2=K2[p,f]; k3=K3[p,f]; b=track.at(ball,f); b=k2[41] if b is None else b; nose=k2[0]; ank=(k2[13]+k2[14])/2; hgt=abs(ank[1]-nose[1])
            ys,xs=np.where(masks[p,f]); pc=np.array([xs.mean()*2,ys.mean()*2]) if len(xs) else b
            votes=[]
            for q in range(0,T,3):
                yq,xq=np.where(masks[p,q])
                if len(xq)>5: cq=np.array([xq.mean()*2,yq.mean()*2]); votes.append(np.hypot(*(K2[p,q,41]-cq))<np.hypot(*(K2[p,q,62]-cq)))
            hand='right' if np.mean(votes)>0.5 else 'left'; wr=k3[41] if hand=='right' else k3[62]; both=bool(np.hypot(*(k2[41]-k2[62]))<0.12*hgt)
            sh=k3[6]-k3[5]; mid=(k3[5]+k3[6])/2; side=float((wr-mid)@sh/np.linalg.norm(sh)); lr_ok=np.hypot(*(k2[6]-k2[41]))<np.hypot(*(k2[5]-k2[41]))  # is kp 6 the right shoulder?
            if not lr_ok: side=-side
            wing='forehand' if (side>0)==(hand=='right') else 'backhand'
            after=[i for i in range(f+3,min(T,f+90)) if np.isfinite(ball[i,0])]; rise=0.0
            if after: ys_=[toref(ball[i],i)[1] for i in after]; rise=(toref(b,f)[1]-min(ys_))/hgt
            overhead=b[1]<nose[1]-0.05*hgt and pc[1]<nose[1]+0.15*hgt;      # the paddle is up there too: a ball seen late, already risen, is not an overhead
            va=np.array(e['v_after'])
            kind='overhead smash' if overhead and va[1]>0 else ('overhead' if overhead else ('lob' if rise>1.2 else 'drive or drop'))
            foot=to_court(Hm,toref(ank,f)) if has else None; side_ct=('right side' if toref(ank,f)[0]>corners[0][0]-1 else 'left side') if has else 'unknown'
            d=dict(frame=int(f),t=round(f/30,2),event='hit',player=names[p],hand=hand,hand_share=round(float(np.mean(votes)),2),wing=('two-handed, side unclear' if both and abs(side)<0.15 else ('side unclear' if abs(side)<0.15 else ('two-handed ' if both else '')+wing)),side_m=round(side,2),shot=kind,ball_rise_in_body_heights=round(float(rise),2),contact_height='above head' if overhead else ('above waist' if b[1]<(k2[9][1]+k2[10][1])/2 else 'below waist'))
            if side_ct=='right side': d['feet_from_net_ft']=round(float(foot[0]),1); d['feet_from_far_sideline_ft']=round(float(foot[1]),1)
            out.append(d)
    try:
        import mechanics
        mechanics.attach_to_events(D,out,fps=fps or 30.0,speeds_are_real=bool(fps),ball_events=ev)
    except Exception as e:
        for d in out:
            if d.get('event')=='hit': d['mechanics_error']=str(e)[:160]
    return out,Hm,corners,fr,ball,C,ref
def add_flight(D,out,Hm,ball,C,ref,fps_real=None):
    """3D flight of the ball after each hit: real speed, peak height, landing spot, and shot type from the 3D path."""
    import speed as SP, fitball as FB
    Z=np.load(f'{D}/shot.npz'); W,H=[int(v) for v in Z['WH']]; K2=Z['pred_keypoints_2d']; K3=Z['pred_keypoints_3d']; P_,T=K2.shape[:2]
    toref=lambda p,f:(C[ref]@np.linalg.inv(C[f])@np.array([p[0],p[1],1.0]))[:2]; G,_,_=SP.camera_from_court(Hm,W,H)
    # camera zoom from players standing upright on the fitted half of the court
    obs=[]
    for p in range(P_):
        L=np.linalg.norm(K3[p,:,0]-(K3[p,:,13]+K3[p,:,14])/2,axis=1)
        for f in range(0,T,4):
            if L[f]<0.93*L.max(): continue
            ank=toref((K2[p,f,13]+K2[p,f,14])/2,f); g=to_court(Hm,ank)
            if -2<=g[0]<=32 and -4<=g[1]<=24: obs.append((g*SP.FT,np.linalg.norm(toref(K2[p,f,0],f)-ank),L[f]))
    best=None
    for fpx in np.arange(1500,12001,100):
        K,R,t=SP.build(G,fpx,W,H); e=[np.linalg.norm(SP.proj(K,R,t,np.array([[g[0],g[1],l]]))[0]-SP.proj(K,R,t,np.array([[g[0],g[1],0.0]]))[0])-h for g,h,l in obs]; s_=float(np.sqrt(np.mean(np.square(e))))
        if best is None or s_<best[0]: best=(s_,float(fpx))
    K,R,t=SP.build(G,best[1],W,H); cam=-R.T@t; info=dict(focal_px=best[1],height_fit_px=round(best[0],1),camera_m=[round(float(v),1) for v in cam],upright_samples=len(obs))
    hits=[o for o in out if o['event']=='hit']; segs=[]
    for o in hits:
        nxt=[q for q in out if q['frame']>o['frame']]; end=nxt[0] if nxt else None; f1=end['frame'] if end else T-1
        fr=[f for f in range(o['frame']+2,f1+(1 if end and end['event']=='bounce' else -1)) if np.isfinite(ball[f,0])]
        if len(fr)<12: segs.append(None); continue
        bq=track.at(ball,f1) if end and end['event']=='bounce' else None; gb=to_court(Hm,toref(bq,f1))*SP.FT if bq is not None else None; segs.append((o,fr,np.array([toref(ball[f],f) for f in fr]),gb))
    # real seconds per frame: from the file if known, else from gravity on flights that end in a bounce
    dts=[]
    if fps_real: dt=1.0/fps_real
    else:
        for sg in segs:
            if sg and sg[3] is not None: dts.append(FB.fit_segment(K,R,t,sg[2],sg[1],ground_end=sg[3])['dt'])
        dt=float(np.median(dts)) if dts else None
    info['real_frames_per_second']=round(1/dt) if dt else None; info['time_scale_from']='file' if fps_real else ('gravity' if dts else 'unknown')
    for sg in segs:
        if sg is None or dt is None: continue
        o,fr,ob,gb=sg; p=['Blue','Orange','Green','Pink'].index(o['player']); f0=o['frame']; foot=to_court(Hm,toref((K2[p,f0,13]+K2[p,f0,14])/2,f0))*SP.FT
        zc=2.4 if o['contact_height']=='above head' else (1.1 if o['contact_height']=='above waist' else 0.5)
        Fz=FB.fit_segment(K,R,t,ob,fr,dt=dt,ground_end=gb,p0_prior=(np.array([foot[0],foot[1],zc]),np.array([1.5,1.5,0.5]) if gb is not None else np.array([0.8,0.8,0.3]))); Pf=SP.fly(Fz['p0'],Fz['v0'],4000,dt); g=int(np.argmax(Pf[:,2]<0.04)) if (Pf[:,2]<0.04).any() else len(Pf)-1
        mph=Fz['speed0']*2.23694; land=Pf[g,:2]/SP.FT; apex=float(Pf[:g+1,2].max()); ang=float(np.degrees(np.arcsin(np.clip(Fz['v0'][2]/Fz['speed0'],-1,1))))
        o.update(speed_mph=round(mph),launch_deg=round(ang),peak_height_m=round(apex,1),lands_from_net_ft=round(float(abs(land[0])),1),flight_fit_px=round(Fz['rms_px'],1),speed_confidence='good' if gb is not None else 'lower (flight not seen to its end)')
        if gb is not None: o['lands_from_net_ft']=round(float(abs(gb[0]/SP.FT)),1)
        o['shot_from_picture']=o['shot']
        if o['contact_height']=='above head': o['shot']='overhead smash' if ang<0 else 'overhead'
        elif apex>3.5: o['shot']='lob'
        elif abs(land[0])<7 and mph<28: o['shot']='drop or dink'
        else: o['shot']='drive'
    return info
if __name__=='__main__':
    D,clip,ref=sys.argv[1],sys.argv[2],sys.argv[3]; fps=float(sys.argv[4]) if len(sys.argv)>4 else None
    out,Hm,corners,fr,ball,C,ref=analyse(D,clip,ref,fps)
    from version import VERSION, UPDATED
    info=dict(court_found=Hm is not None)
    if Hm is not None:
        try: info.update(add_flight(D,out,Hm,ball,C,ref,float(sys.argv[4]) if len(sys.argv)>4 else None))
        except Exception as e: info['flight_error']=str(e)[:200]
    real=info.get('real_frames_per_second')
    if real and not fps:
        try:
            import mechanics
            mechanics.attach_to_events(D,out,fps=float(real),speeds_are_real=True)
        except Exception as e:
            for d in out:
                if d.get('event')=='hit': d['mechanics_error']=str(e)[:160]
    print(json.dumps(info))
    for o in out: print(json.dumps(o))
    json.dump(dict(version=VERSION,updated=UPDATED,ball_frames=int(np.isfinite(ball[:,0]).sum()),frames=int(len(C)),camera=info,events=out),open(f'{D}/shots.json','w'),indent=1)
    if Hm is not None:
        vis=fr.copy(); Hi=np.linalg.inv(Hm); g=lambda x,y:(lambda q:(int(q[0]/q[2]),int(q[1]/q[2])))(Hi@np.array([x,y,1.0]))
        for a_,b_ in [((0,0),(22,0)),((0,10),(22,10)),((0,20),(22,20)),((7,0),(7,20)),((22,0),(22,20)),((0,0),(0,20))]: cv2.line(vis,g(*a_),g(*b_),(0,255,255),3,cv2.LINE_AA)
        for a_,b_ in [((0,0),(-22,0)),((0,20),(-22,20)),((-7,0),(-7,20)),((-22,0),(-22,20)),((-7,10),(-22,10))]: cv2.line(vis,g(*a_),g(*b_),(255,200,0),2,cv2.LINE_AA)
        cv2.imwrite(f'{D}/court.jpg',cv2.resize(vis,(1280,int(1280*vis.shape[0]/vis.shape[1]))),[cv2.IMWRITE_JPEG_QUALITY,85])
