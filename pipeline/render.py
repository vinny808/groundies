import sys, os, json, time, subprocess, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import shotlib as SL, ball_track as BT; from version import VERSION, UPDATED
from multiprocessing import Pool
TMP=os.environ.get('GROUNDIES_TMP','/tmp'); os.makedirs(TMP,exist_ok=True)     # scratch folder: its own per run, so several renders can go at once
D=sys.argv[1] if len(sys.argv)>1 else '.'; CLIP=sys.argv[2] if len(sys.argv)>2 else f'{D}/clip.mp4'; OUT=sys.argv[3] if len(sys.argv)>3 else f'{D}/breakdown.mp4'; FPS=float(sys.argv[4]) if len(sys.argv)>4 else None; S={}; HANDC=(255,120,255)   # FPS: real frames a second, if known (normal-speed video); without it, speeds are 'in this video'
NAMES=['Blue','Orange','Green','Pink']
def prep():
    Z=np.load(f'{D}/shot.npz'); W,H=[int(v) for v in Z['WH']]; faces=Z['faces'].astype(np.int32); shp=tuple(Z['mshape']); masks=np.ascontiguousarray(np.unpackbits(Z['masks'],axis=-1)[...,:shp[3]]).view(bool)
    P,T=shp[0],shp[1]; f=float(np.median(Z['focal_length'])); cam=Z['pred_cam_t'].astype(np.float32)
    k=np.ones(5)/5; cam_s=np.stack([np.stack([np.convolve(np.pad(cam[p,:,c],2,mode='edge'),k,mode='valid') for c in range(3)],1) for p in range(P)])
    V=Z['pred_vertices'].astype(np.float32)+cam_s[:,:,None,:]; K=Z['pred_keypoints_3d'].astype(np.float32)+cam[:,:,None,:]
    frs,ball,keep,Cm,pan=BT.run(CLIP,f'{D}/shot.npz'); ball,_=BT.off_paddle(ball,masks); evs,Sb=BT.events(ball,Cm,masks,W/1280.0,boxes=Z['boxes']); hits=[e for e in evs if e['kind']=='hit']
    # Swings found from the player's own motion (hints.json) count as moments to show even when the ball was not seen at the
    # paddle: with loose balls about, the ball tracker often misses it. They carry no ball speeds and are marked swing_only.
    try: _sw=[int(x) for x in json.load(open(f'{D}/hints.json'))] if (os.path.exists(f'{D}/scouted') or os.path.exists(f'{D}/unconfirmed') or not hits) else []
    except Exception: _sw=[]
    import hits_first as _HF; _taken=_HF.pair_swings([e['frame'] for e in hits],_sw)      # one hit accounts for one swing
    for _f in _sw:
        if 0<=_f<len(ball) and _f not in _taken: hits.append(dict(frame=_f,kind='hit',player=0,paddle_gap_px=0.0,v_before=[0.0,0.0],v_after=[0.0,0.0],change=0.0,swing_only=True))
    hits.sort(key=lambda e:e['frame'])
    print('ball found in',int(np.isfinite(ball[:,0]).sum()),'of',T,'frames | camera pan px',round(max(pan)-min(pan))); [print(' event',json.dumps(e)) for e in evs]
    pins=[dict() for _ in range(P)]
    for e in hits:
        dv=np.array(e['v_after'])-np.array(e['v_before'])
        for q in range(e['frame']-2,e['frame']+3): pins[e['player']][q]=dv
    fits=[]; rep=[]; free=[SL.fit_paddle(K[p],masks[p],f,W,H) if pins[p] else None for p in range(P)]
    for p in range(P):
        R=SL.fit_paddle(K[p],masks[p],f,W,H,pins=pins[p]); fits.append(R)
        if R is None: rep.append(None); continue
        R['G']=R['G']+(cam_s[p]-cam[p]); o=[x for x in R['obs'] if x]
        rep.append(dict(paddle_hand=R['dom'],frames_with_outline=int(R['measured'].sum()),tip_beyond_reach=sum(x['clamped'] for x in o),outline_len_px=round(float(np.median([x['La'] for x in o]))),outline_wid_px_med_max=[round(float(np.median([x['Wa'] for x in o]))),round(float(max(x['Wa'] for x in o)))]))
    # floor from every player's lowest points (camera assumed still for the shot)
    feet=np.concatenate([np.stack([v[np.argsort(-v[:,1])[:40]].mean(0) for v in V[p]]) for p in range(P)]); best=None
    for th in np.radians(np.arange(-60,60.5,0.5)):
        d=feet[:,1]*np.cos(th)+feet[:,2]*np.sin(th); c=np.median(d); e=np.median(np.abs(d-c))
        if best is None or e<best[0]: best=(e,th,c)
    e,th,c0=best; down=np.array([0,np.cos(th),np.sin(th)],np.float32); right=np.array([1,0,0],np.float32); fwd=np.cross(right,down); Mw=np.stack([right,-down,fwd])
    # A second estimate of up, from the players themselves: head over ankles, middle value over the clip (no sideways lean of the camera
    # assumed, as for the floor). The floor fit above can be far out when one player is in view for a moment, so face_reading wants both.
    hb=np.concatenate([K[p][:,0]-(K[p][:,13]+K[p][:,14])/2 for p in range(P)]); hb=np.median(hb/(np.linalg.norm(hb,axis=1,keepdims=True)+1e-9),axis=0); hb[0]=0; up_body=hb/(np.linalg.norm(hb)+1e-9)
    # A third word on which way is up, and the best when it is there: the upright edges of posts, fences and banners in
    # the picture (upright.py). The two above both lean on the player and a player in a ready stance leans forward
    # (measured on one clip: floor -10 degrees, body +19, the scene's edges 0.4 with every frame within half a degree).
    # When the scene's answer is strong it is used alone; otherwise the two above must agree, as before.
    scene_up=None
    try:
        import upright
        scene_up=upright.up_of_video(CLIP,f,Z['boxes'] if 'boxes' in Z.files else None)
    except Exception as e_: print('scene up failed:',e_,flush=True)
    SCENE=np.array(scene_up['up'],np.float32) if scene_up and upright.strong(scene_up) else None
    def face_at(p,fh,dv):
        r=SL.face_reading(fits[p],SCENE if SCENE is not None else Mw[1],SL.contact_frame(ball,int(fh)),FPS,dv,up_alt=None if SCENE is not None else up_body)
        r['face_up_from']='upright edges in the scene' if SCENE is not None else 'the floor under the player and the player\'s own stance'
        # When the 3D reading is withheld and the paddle is seen edge-on at contact (a camera to the side), the angle can
        # be read straight off the picture instead (SL.edge_reading). It is given as 'about', with its spread over the
        # frames round contact, and says how it was read.
        if r.get('face_confidence')=='unsure' and dv is not None:
            try:
                fh_=SL.contact_frame(ball,int(fh)); roll=np.array([SCENE[0],SCENE[1]]) if SCENE is not None else (0.0,-1.0)
                er=SL.edge_reading(masks[p],fh_,np.asarray(dv,float),up2=roll)
                if er:
                    w_=er['face_word']; rng=f" (between {min(abs(er['lo']),abs(er['hi']))} and {max(abs(er['lo']),abs(er['hi']))} deg round contact)" if er['hi']-er['lo']>=4 and er['lo']*er['hi']>0 else ''
                    r.update(face_deg=er['face_deg'],face_other_reading_deg=None,face_word=w_,face_confidence='likely',face_why=None,face_method='paddle seen edge-on from the side',
                             face_edge_lo=er['lo'],face_edge_hi=er['hi'],face_edge_frames=er['frames'],face_edge_thin=er['thin'],
                             face_text=('face about square' if w_=='square' else f"face about {abs(er['face_deg'])} deg {w_}")+rng+', read from the side')
            except Exception as e_: print('edge reading failed:',e_,flush=True)
        if scene_up: r['scene_up_pitch_deg']=scene_up['pitch_deg']; r['scene_up_spread_deg']=scene_up['spread_deg']; r['scene_up_edges']=scene_up['inliers']
        return r
    tw=lambda X: (X@Mw.T)+np.array([0,c0,0],np.float32); Vw=tw(V); pc=Vw.mean(2); lo=pc.reshape(-1,3).min(0); hi=pc.reshape(-1,3).max(0); centre=np.array([(lo[0]+hi[0])/2,0.95,(lo[2]+hi[2])/2],np.float32); span=float(np.hypot(hi[0]-lo[0],hi[2]-lo[2])); dist=float(max(7.5,5.0+1.5*span)) if P<3 else float(max(9,(span/2+1.5)/0.34))
    pad=[]
    for p in range(P):
        R=fits[p]
        if R is None: pad.append(None); continue
        Gw=tw(R['G'].astype(np.float32)); Aw=R['A'].astype(np.float32)@Mw.T; Nw=R['N'].astype(np.float32)@Mw.T
        pitch=np.degrees(np.arcsin(np.clip(Nw[:,1],-1,1))); tip=Gw+Aw*SL.LT; sp=np.r_[0,np.linalg.norm(np.diff(tip,axis=0),axis=1)]*30; sp=np.convolve(np.pad(sp,2,mode='edge'),np.ones(5)/5,mode='valid')
        if free[p] is not None: R['pitch_free']=np.degrees(np.arcsin(np.clip((free[p]['N'].astype(np.float32)@Mw.T)[:,1],-1,1)))
        # Paddle-hand path: where the hand holding the paddle goes, and how fast, in the player's own directions.
        sm=lambda X: np.stack([np.convolve(np.pad(X[:,c_],2,mode='edge'),np.ones(5)/5,mode='valid') for c_ in range(3)],1).astype(np.float32)
        hidx=list(range(21,41)) if R['dom']=='right' else list(range(42,62)); Hraw=K[p][:,hidx].mean(1)     # centre of the paddle hand from the body model: there on every frame, even when the paddle outline is lost
        Hw=sm(tw(Hraw)); Hc=sm(Hraw); vel=np.gradient(Hw,axis=0)*(FPS or 30.0); Kw_=tw(K[p])
        sd=Kw_[:,10]-Kw_[:,9]; sd[:,1]=0; sd/=(np.linalg.norm(sd,axis=1,keepdims=True)+1e-9); fc=np.stack([-sd[:,2],np.zeros(len(sd)),sd[:,0]],1)      # level, square to the hip line
        hipc=(Kw_[:,9]+Kw_[:,10])/2; sg=np.sign(np.einsum('ij,ij->i',Kw_[:,0]-hipc,fc)); sg[sg==0]=1; fwd_=np.median(fc*sg[:,None],axis=0); fwd_[1]=0; fwd_/=(np.linalg.norm(fwd_)+1e-9)   # the way the chest faces
        rgt_=np.array([fwd_[2],0,-fwd_[0]],np.float32)                                              # the player's right: up x forward in this frame
        hcomp=np.stack([vel@fwd_,vel@rgt_,vel[:,1]],1).astype(np.float32); hspeed=np.linalg.norm(vel,axis=1).astype(np.float32)
        pad.append(dict(dom=np.array(R['dom']),kp=Kw_[:,[0,9,10]].astype(np.float32),G=R['G'].astype(np.float32),A=R['A'].astype(np.float32),N=R['N'].astype(np.float32),Gw=Gw,Aw=Aw,Nw=Nw,pitch=pitch,speed=sp,measured=R['measured'],fits=R['ok'],pitch_free=R.get('pitch_free',pitch),
                        hand=Hw,handc=Hc,hspeed=hspeed,hcomp=hcomp,hfwd=fwd_.astype(np.float32),hrgt=rgt_))
    B=Z['boxes'].reshape(-1,4); x0,y0,x1,y1=B[:,0].min(),B[:,1].min(),B[:,2].max(),B[:,3].max(); mx=0.06*(x1-x0)+20; x0-=mx; x1+=mx; y0-=mx; y1+=mx
    cw=max(x1-x0,(y1-y0)*16/9); ch=cw*9/16
    if cw>=W*0.9: crop=np.array([0,0,W,H],np.float32)
    else:
        cx=np.clip((x0+x1)/2,cw/2,W-cw/2); cy=np.clip((y0+y1)/2,ch/2,H-ch/2); ch=min(ch,H); cw=ch*16/9; crop=np.array([cx-cw/2,max(0,cy-ch/2),cw,ch],np.float32)
    bx=Z['boxes']; xc=np.median((bx[:,:,0]+bx[:,:,2])/2,axis=1); o=np.argsort(xc); gc=np.zeros((0,4),np.float32)
    if P>=3 and crop[2]>=W*0.99:
        cut=int(np.argmax(np.diff(xc[o])))+1; gl=[]
        for g in (o[:cut],o[cut:]):
            b=bx[g].reshape(-1,4); x0,y0,x1,y1=b[:,0].min(),b[:,1].min(),b[:,2].max(),b[:,3].max(); gh=max((y1-y0)*1.12,(x1-x0)*1.08*9/8); gw=gh*8/9
            gx=np.clip((x0+x1)/2-gw/2,0,W-gw); gy=np.clip((y0+y1)/2-gh/2,0,H-gh); gl.append([gx,gy,gw,gh])
        gc=np.array(gl,np.float32)
    hf=np.array([[h_['frame'],h_['player']] for h_ in hits],int).reshape(-1,2); shots=[]
    for h_ in hits:
        p=h_['player']; k=h_['frame']; R=fits[p]; lab='shot'; side=''
        if R is not None:
            Kw=tw(K[p,k]); Gk=pad[p]['Gw'][k]; lat=Kw[6]-Kw[5]; lat[1]=0; lat/=np.linalg.norm(lat)+1e-9; chest=(Kw[5]+Kw[6])/2; off=float((Gk-chest)@lat); hgt=float(np.linalg.norm(Kw[0]-(Kw[13]+Kw[14])/2))
            over=bool(Gk[1]>Kw[0][1]+0.05); dom=R['dom']; same=(off>0)==(dom=='right'); side='forehand' if (same or abs(off)<0.08) else 'backhand'
            va=np.array(h_['v_after']); ang=float(np.degrees(np.arctan2(-va[1],abs(va[0])+1e-6))); hpx=float(np.median(Z['boxes'][p,:,3]-Z['boxes'][p,:,1])); spd=float(np.linalg.norm(va))/hpx
            kind='smash' if (over and ang<5) else ('lob' if ang>20 else ('drive' if spd>0.035 else 'drop or dink'))
            lab=('overhead '+kind) if over else (side+' '+kind)
            shots.append(dict(time_s=round(k/30,2),player=NAMES[p],hand=dom,label=lab,side=side,overhead=over,launch_angle_in_picture_deg=round(ang),ball_speed_body_heights_per_frame=round(spd,3),face_deg=round(float(pad[p]['pitch'][k])),paddle_side_offset_m=round(off,2)))
        else: shots.append(dict(time_s=round(k/30,2),player=NAMES[p],label=lab))
    bn=[dict(time_s=round(b_['frame']/30,2),picture_xy=None if q_ is None else [round(float(v)) for v in q_]) for b_,q_ in ((b_,BT.at(ball,b_['frame'])) for b_ in evs if b_['kind']=='bounce')]
    json.dump(dict(shots=shots,bounces=bn,ball_frames=int(np.isfinite(ball[:,0]).sum()),frames=int(T)),open(f'{D}/shots_from_picture.json','w'),indent=1); print(json.dumps(shots)); print('bounces',json.dumps(bn))
    cs={}
    if os.path.exists(f'{D}/shots.json'):
        try: cs={int(e_['frame']):e_ for e_ in json.load(open(f'{D}/shots.json')).get('events',[]) if e_['event']=='hit'}
        except Exception: cs={}
    FACE={}
    MPH=2.237; hand_out=dict(real_frames_per_second=FPS,note=None if FPS else 'frame rate not known: speeds are as played in this video, not real speeds',players=[],hits=[])
    for p in range(P):
        if pad[p]: hand_out['players'].append(dict(player=NAMES[p],peak_hand_speed_mph=round(float(pad[p]['hspeed'].max())*MPH,1)))
    for fh,e_ in sorted(cs.items()):
        p=NAMES.index(e_['player']) if e_.get('player') in NAMES and NAMES.index(e_['player'])<P else 0
        if not pad[p] or not (0<=fh<T): continue
        hs=pad[p]['hspeed']; Hw=pad[p]['hand']; a_=max(0,fh-30); pk=int(a_+np.argmax(hs[a_:fh+6])); st=fh
        while st>a_ and hs[st]>0.2*hs[pk]: st-=1                                                   # back to where the hand was nearly still: the start of the swing
        seg=Hw[st:fh+1]; path=float(np.linalg.norm(np.diff(seg,axis=0),axis=1).sum()) if len(seg)>1 else 0.0; dlt=Hw[fh]-Hw[st]
        hrec=dict(frame=int(fh),hand_speed_mph=round(float(hs[fh])*MPH,1),peak_hand_speed_mph=round(float(hs[pk])*MPH,1),peak_frames_before_contact=int(fh-pk),swing_path_m=round(path,2),
                  swing_forward_cm=round(float(dlt@pad[p]['hfwd'])*100),swing_right_cm=round(float(dlt@pad[p]['hrgt'])*100),swing_up_cm=round(float(dlt[1])*100),swing_frames=int(fh-st),
                  swing_time_s=round((fh-st)/FPS,2) if FPS else None,hand_speed_is_real=bool(FPS))
        hand_out['hits'].append(hrec); e_.update({k_:v_ for k_,v_ in hrec.items() if k_!='frame'})
        near=[h_ for h_ in hits if h_['player']==p and abs(h_['frame']-fh)<=3]; dv_=(np.array(near[0]['v_after'])-np.array(near[0]['v_before'])) if near else None
        fr=face_at(p,fh,dv_); FACE[int(fh)]=(p,fr); e_.update(fr)
    json.dump(hand_out,open(f'{D}/hand.json','w'),indent=1); print('hand',json.dumps(hand_out['players']),json.dumps(hand_out['hits']))
    if cs and os.path.exists(f'{D}/shots.json'):
        try:
            sj=json.load(open(f'{D}/shots.json'))
            for e2 in sj.get('events',[]):
                if e2['event']=='hit' and int(e2['frame']) in cs: e2.update({k_:v_ for k_,v_ in cs[int(e2['frame'])].items() if k_.startswith(('hand_','peak_','swing_','face_'))})
            json.dump(sj,open(f'{D}/shots.json','w'),indent=1)
        except Exception: pass
    try:
        import mechanics
        mechanics.refresh_shots_json(D, FPS)
    except Exception: pass
    hl=[]
    for h_,s_ in zip(hits,shots):
        m_=min(cs,key=lambda q:abs(q-h_['frame'])) if cs else None; e_=cs[m_] if m_ is not None and abs(m_-h_['frame'])<=3 else None
        hl.append('SWING: ball not seen at the paddle' if (e_ and e_.get('ball_seen') is False) else (f"{e_['shot']}, {e_['speed_mph']} mph" if e_ and 'speed_mph' in e_ else s_['label']))
    ft=[]                                                                                           # the video says what the shot table says
    for h_ in hits:
        m_=[q for q,(p_,_) in FACE.items() if p_==h_['player'] and abs(q-h_['frame'])<=3]
        ft.append(FACE[min(m_,key=lambda q:abs(q-h_['frame']))][1]['face_text'] if m_ else face_at(h_['player'],h_['frame'],np.array(h_['v_after'])-np.array(h_['v_before']))['face_text'] if fits[h_['player']] is not None else 'paddle not found')
    np.savez(TMP+'/game_scene.npz',fps=np.array(FPS or 0.0),hlab=np.array(hl+['']),ftxt=np.array(ft+['']),bnc=np.array([b_['frame'] for b_ in evs if b_['kind']=='bounce'],int),crop=crop,gc=gc,ballS=Sb,Cm=np.array(Cm),hits=hf,faces=faces,WH=np.array([W,H]),focal=f,centre=centre,P=P,dist=dist,upb=(up_body@Mw.T).astype(np.float32),
             **{f'{k}{p}':pad[p][k] for p in range(P) if pad[p] for k in pad[p]},has=np.array([pad[p] is not None for p in range(P)]),
             **{f'Kw{p}':tw(K[p]).astype(np.float32) for p in range(P)},
             **{f'Kc{p}':K[p].astype(np.float32) for p in range(P)},
             **{f'K2{p}':Z['pred_keypoints_2d'][p].astype(np.float32) for p in range(P)})
    np.save(TMP+'/gs_V.npy',V.astype(np.float32)); np.save(TMP+'/gs_Vw.npy',Vw.astype(np.float32)); np.save(TMP+'/gs_masks.npy',masks)
    if 'fit_vertices' in Z.files: np.save(TMP+'/gs_Fw.npy',tw(Z['fit_vertices'].astype(np.float32)+cam_s[:,:,None,:]).astype(np.float32))   # the standard athletic body in the same pose and place (studio reel)
    cap=cv2.VideoCapture(CLIP); os.makedirs(TMP+'/gfr',exist_ok=True)
    for i in range(T):
        ok,fr=cap.read(); cv2.imwrite(f'{TMP}/gfr/{i:04d}.png',fr)
    return T,P,rep,dict(camera_tilt_deg=round(float(np.degrees(th)),1),floor_fit_cm=round(float(e)*100,1),focal=round(f)),pad
def init():
    z=np.load(TMP+'/game_scene.npz'); S.update({k:z[k] for k in z.files}); S['V']=np.load(TMP+'/gs_V.npy',mmap_mode='r'); S['Vw']=np.load(TMP+'/gs_Vw.npy',mmap_mode='r'); S['masks']=np.load(TMP+'/gs_masks.npy',mmap_mode='r')
TINT=[(235,200,120),(120,190,240),(160,235,150),(220,150,230)]
BARH=lambda P: (26+34*P+1)//2*2
def draw(i):
    faces=S['faces']; W,H=[int(v) for v in S['WH']]; f=float(S['focal']); P=int(S['P']); fr=cv2.imread(f'{TMP}/gfr/{i:04d}.png'); cx0,cy0,cw,ch=[float(v) for v in S['crop']]; k=720/cw; fr=fr[int(cy0):int(cy0+ch),int(cx0):int(cx0+cw)]
    gc=S['gc']; big=len(gc)>0; CW,CH=(int(cw),int(ch)) if big else (720,405); kk=CW/cw
    base=fr.copy() if big else cv2.resize(fr,(720,405),interpolation=cv2.INTER_AREA); over=base.copy(); P2=lambda p: np.stack([(f*p[...,0]/p[...,2]+W/2-cx0)*kk,(f*p[...,1]/p[...,2]+H/2-cy0)*kk],-1)
    order=np.argsort([-S['V'][p,i,:,2].mean() for p in range(P)])
    for p in order:
        V=S['V'][p,i]; tri=V[faces]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=(np.linalg.norm(n,axis=1,keepdims=True)+1e-9)
        SL.paint(over,P2(V),V[:,2],faces,np.tile(np.array([TINT[p%4]],np.float32),(len(faces),1)),np.abs(n[:,2])*0.8+0.2,-n[:,2],np.zeros(len(faces),bool),0.85)
    for p in range(P):
        m=cv2.resize(np.ascontiguousarray(S['masks'][p,i][int(cy0/2):int((cy0+ch)/2),int(cx0/2):int((cx0+cw)/2)]).astype(np.uint8),(CW,CH),interpolation=cv2.INTER_LINEAR)>0; m=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0; over[m]=base[m]
        if S['has'][p] and S[f'measured{p}'][i]:                    # no fitted paddle where the real one was not seen
            _,_,_,face=SL.paddle_tris(S[f'G{p}'][i],S[f'A{p}'][i],S[f'N{p}'][i]); cv2.polylines(over,[np.round(P2(face)*16).astype(np.int32)],True,(0,255,255),2 if big else 1,cv2.LINE_AA,shift=4)
    for p in range(P):                                                                             # paddle-hand trail: the last 0.7 seconds, fading
        if not S['has'][p]: continue
        hp_=P2(S[f'handc{p}'][max(0,i-20):i+1]); th_=max(2,int(round(2.5*kk*W/1280)))
        for j_ in range(1,len(hp_)):
            a_=j_/len(hp_); cv2.line(over,(int(hp_[j_-1][0]),int(hp_[j_-1][1])),(int(hp_[j_][0]),int(hp_[j_][1])),tuple(int(v*a_+60*(1-a_)) for v in HANDC),th_,cv2.LINE_AA)
        if len(hp_): cv2.circle(over,(int(hp_[-1][0]),int(hp_[-1][1])),th_+2,HANDC,-1,cv2.LINE_AA)
    Cm=S['Cm']; Sb=S['ballS']; tr=[]
    for j in range(max(0,i-14),i+1):
        if np.isfinite(Sb[j,0]): q=(Cm[i]@np.array([Sb[j,0],Sb[j,1],1.0]))[:2]; tr.append(((q[0]-cx0)*kk,(q[1]-cy0)*kk,j))
    for a_,b_ in zip(tr[:-1],tr[1:]):
        if b_[2]-a_[2]<=3: cv2.line(over,(int(a_[0]),int(a_[1])),(int(b_[0]),int(b_[1])),(255,255,255),max(1,int(round(1.5*kk*W/1280))),cv2.LINE_AA)
    if tr and tr[-1][2]==i: cv2.circle(over,(int(tr[-1][0]),int(tr[-1][1])),max(4,int(7*kk*W/1280)),(255,255,255),max(1,int(round(1.5*kk*W/1280))),cv2.LINE_AA)
    for hfm,hp in S['hits']:
        if 0<=i-hfm<=24 and np.isfinite(Sb[hfm,0]):
            q=(Cm[i]@np.array([Sb[hfm,0],Sb[hfm,1],1.0]))[:2]; cv2.circle(over,(int((q[0]-cx0)*kk),int((q[1]-cy0)*kk)),int((10+1.2*(i-hfm))*kk*W/1280),(0,0,255),max(2,int(round(2*kk*W/1280))),cv2.LINE_AA)
    for bf in S['bnc']:
        if 0<=i-bf<=18 and np.isfinite(Sb[bf,0]):
            q=(Cm[i]@np.array([Sb[bf,0],Sb[bf,1],1.0]))[:2]; cv2.ellipse(over,(int((q[0]-cx0)*kk),int((q[1]-cy0)*kk)),(int(16*kk*W/1280),int(6*kk*W/1280)),0,0,360,(255,255,255),max(2,int(round(2*kk*W/1280))),cv2.LINE_AA)
    if big:
        zs=[cv2.resize(over[int(g[1]):int(g[1]+g[3]),int(g[0]):int(g[0]+g[2])],(360,405),interpolation=cv2.INTER_AREA if g[3]>405 else cv2.INTER_CUBIC) for g in gc]
        cv2.line(zs[1],(0,0),(0,404),(24,20,16),2); r1=np.hstack(zs); SL.label(r1,'Zoomed in: 3D body + real paddle',30,0.62); over=cv2.resize(over,(720,405),interpolation=cv2.INTER_AREA); SL.label(over,'Whole court',30,0.62)
    else:
        r1=base.copy(); SL.label(r1,'Video'); SL.label(over,'3D body + real paddle (yellow: fitted 3D paddle)',30,0.62)
    Vs=[];Fs=[];Cs=[];Tw=[]; off=0
    for p in range(P):
        Vw=S['Vw'][p,i]; Vs.append(Vw); Fs.append(faces+off); Cs.append(np.tile((np.array([TINT[p%4]],np.float32)*0.55+np.array([[214,222,218]],np.float32)*0.45),(len(faces),1))); Tw.append(np.zeros(len(faces),bool)); off+=len(Vw)
        if S['has'][p] and S[f'measured{p}'][i]:
            pv,pt,pc,_=SL.paddle_tris(S[f'Gw{p}'][i],S[f'Aw{p}'][i],S[f'Nw{p}'][i]); Vs.append(pv); Fs.append(pt+off); Cs.append(pc); Tw.append(np.ones(len(pt),bool)); off+=len(pv)
    allV=np.vstack(Vs); allF=np.vstack(Fs); cols=np.vstack(Cs); two=np.concatenate(Tw); panels=[]
    for text,yaw,elev in ([('3D view from the far side of the court',180,24)] if big else [('Side view',85,6),('From behind, raised',200,26)]):
        Pz=360; PW=720 if big else 360; img=np.full((Pz,PW,3),(24,20,16),np.uint8); c=S['centre']; ya,el=np.radians(yaw),np.radians(elev)
        eye=c+float(S['dist'])*np.array([np.sin(ya)*np.cos(el),np.sin(el),-np.cos(ya)*np.cos(el)],np.float32); fw=c-eye; fw/=np.linalg.norm(fw); rt=np.cross(np.array([0,1,0],np.float32),fw); rt/=np.linalg.norm(rt); up=np.cross(fw,rt); F=1000
        def proj(q):
            d=q-eye; z=d@fw; return np.stack([PW/2+F*(d@rt)/z,Pz/2-F*(d@up)/z],-1),z
        gx,gz=np.floor(c[0])-9,np.floor(c[2])-9
        for q in range(19):
            for a0,a1 in [((gx+q,0,gz),(gx+q,0,gz+18)),((gx,0,gz+q),(gx+18,0,gz+q))]:
                (p0,p1),zz=proj(np.array([a0,a1],np.float32))
                if zz.min()>0.2: cv2.line(img,tuple(int(v) for v in p0),tuple(int(v) for v in p1),(74,66,56),1,cv2.LINE_AA)
        uvw,zw=proj(allV); tw=allV[allF]; nw=np.cross(tw[:,1]-tw[:,0],tw[:,2]-tw[:,0]); nw/=(np.linalg.norm(nw,axis=1,keepdims=True)+1e-9); facing=-(nw@fw); ld=np.array([0.35,0.8,-0.45],np.float32); ld/=np.linalg.norm(ld)
        SL.paint(img,uvw,zw,allF,cols,np.abs(nw@ld)*0.65+np.abs(facing)*0.25+0.15,facing,two)
        for p in range(P):
            if not S['has'][p]: continue
            hp_,hz_=proj(S[f'hand{p}'][:i+1])
            for j_ in range(1,len(hp_)):
                if hz_[j_]<0.2 or hz_[j_-1]<0.2: continue
                recent=j_>=len(hp_)-20; cv2.line(img,(int(hp_[j_-1][0]),int(hp_[j_-1][1])),(int(hp_[j_][0]),int(hp_[j_][1])),HANDC if recent else (120,70,120),2 if recent else 1,cv2.LINE_AA)
        cv2.putText(img,text,(10,26),cv2.FONT_HERSHEY_SIMPLEX,0.62,(235,235,235),2,cv2.LINE_AA); panels.append(img)
    bar=np.full((BARH(2*P+(1 if len(S['hits']) else 0)),720,3),(24,20,16),np.uint8); real=float(S['fps'])>0
    for p in range(P):
        y=34+2*p*34; cv2.circle(bar,(22,y-6),8,TINT[p%4],-1,cv2.LINE_AA)
        if S['has'][p]:
            a=float(S[f'pitch{p}'][i]); sp=float(S[f'speed{p}'][i])*2.237
            sp=sp*(float(S['fps'])/30.0 if real else 1.0); near_hit=any(hp_==p and abs(i-hf_)<=4 for hf_,hp_ in S['hits'])
            # open or closed is only settled at a hit, where the ball shows which way the face pointed; elsewhere give the tilt alone
            nh_=[k_ for k_,(hf_,hp_) in enumerate(S['hits']) if hp_==p and abs(i-hf_)<=4]
            face="paddle "+str(S['ftxt'][nh_[0]]) if nh_ else f"paddle face tilted {abs(a):.0f} deg from upright"
            txt=f"{NAMES[p]}: {face}, tip {sp:.0f} mph"+('' if real else ' in this video')+('' if S[f'measured{p}'][i] else ' (paddle not seen)')
        else: txt=f"{NAMES[p]}: paddle not found"
        cv2.putText(bar,txt,(40,y),cv2.FONT_HERSHEY_SIMPLEX,0.6,(235,235,235),2,cv2.LINE_AA)
        if S['has'][p]:
            hs_=float(S[f'hspeed{p}'][i])*2.237; pk_=float(S[f'hspeed{p}'][:i+1].max())*2.237; c_=S[f'hcomp{p}'][i]*2.237; cv2.circle(bar,(22,y+28),6,HANDC,-1,cv2.LINE_AA)
            word=lambda v,a,b: f"{a} {abs(v):.0f}" if v>=0 else f"{b} {abs(v):.0f}"
            cv2.putText(bar,f"Hand {hs_:.0f} mph (peak {pk_:.0f}){'' if real else ' in this video'}: {word(c_[0],'forward','back')}, {word(c_[1],'right','left')}, {word(c_[2],'up','down')}",(40,y+34),cv2.FONT_HERSHEY_SIMPLEX,0.55,(225,190,225),2,cv2.LINE_AA)
    past=[h for h in S['hits'] if h[0]<=i]
    if len(S['hits']):
        y=34+2*P*34
        if past:
            hfm,hp=past[-1]; a=float(S[f'pitch{hp}'][hfm]); cv2.putText(bar,(f"SWING {len(past)}/{len(S['hits'])} {NAMES[hp]}: ball not seen at the paddle, {S['ftxt'][len(past)-1]}" if str(S['hlab'][len(past)-1]).startswith('SWING') else f"HIT {len(past)}/{len(S['hits'])} {NAMES[hp]}: {S['hlab'][len(past)-1]}, {S['ftxt'][len(past)-1]}"),(12,y),cv2.FONT_HERSHEY_SIMPLEX,0.62,(90,200,255),2,cv2.LINE_AA)
        else: cv2.putText(bar,'Ball tracked (white). Contact not reached yet',(12,y),cv2.FONT_HERSHEY_SIMPLEX,0.6,(170,170,170),2,cv2.LINE_AA)
    row3=np.hstack(panels); stamp=f"Groundies v{VERSION}  updated {UPDATED}"; (tw_,th_),_=cv2.getTextSize(stamp,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
    cv2.putText(row3,stamp,(row3.shape[1]-tw_-10,row3.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(150,150,150),1,cv2.LINE_AA)
    return np.vstack([r1,over,row3,bar]).tobytes()
if __name__=='__main__':
    t=time.time(); T,P,rep,info,pad=prep(); pad_big=None; zz=np.load(TMP+'/game_scene.npz'); HITS=zz['hits']; EX=1 if len(HITS) else 0
    for hfm,hp in HITS: print('CONTACT frame',hfm,NAMES[hp],'face pitch with ball rule',[round(float(v)) for v in pad[hp]['pitch'][hfm-3:hfm+4]],'| without',[round(float(v)) for v in pad[hp]['pitch_free'][hfm-3:hfm+4]])
    print('players',P,info); print(json.dumps(rep))
    for q in range(P):
        if not pad[q]: print(NAMES[q],'no paddle'); continue
        pt=pad[q]['pitch']; sp=pad[q]['speed']; d=np.abs(np.diff(pt)); fast=sp[1:]>np.percentile(sp,75); pk=int(np.argmax(sp))
        print(NAMES[q],'face change/frame: median',round(float(np.median(d)),1),'| fastest quarter',round(float(np.median(d[fast])),1),'| 90th pct',round(float(np.percentile(d,90)),1),'| max',round(float(d.max())),'| fastest frame',pk,'pitch around it',[round(float(v)) for v in pt[max(0,pk-4):pk+5]])
    sel=[int(T*0.2),int(T*0.5),int(T*0.8)] if not len(HITS) else ([max(0,int(HITS[0][0])-12),int(HITS[0][0]),min(T-1,int(HITS[0][0])+12)] if len(HITS)<3 else [int(h[0]) for h in HITS[:3]])
    import gc as _gc; del pad_big; _gc.collect()
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'720x{1170+BARH(2*P+EX)}','-framerate','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-g','6','-movflags','+faststart',OUT],stdin=subprocess.PIPE); frames={}
    with Pool(2,initializer=init) as pool:
        for q,bts in enumerate(pool.imap(draw,range(T),chunksize=4)):
            p.stdin.write(bts)
            if q in sel: frames[q]=bts
    p.stdin.close(); p.wait(); print('render secs',round(time.time()-t,1))
    cv2.imwrite(f'{D}/still.jpg',cv2.resize(np.hstack([np.frombuffer(frames[q],np.uint8).reshape(1170+BARH(2*P+EX),720,3) for q in sel]),None,fx=0.75,fy=0.75),[cv2.IMWRITE_JPEG_QUALITY,88]); print('stills',sel)
