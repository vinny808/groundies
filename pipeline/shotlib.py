"""Paddle fit and rendering for a shot with one or more players. Camera frame: x right, y down, z away."""
import numpy as np, cv2
LT=0.335; FACE_W=0.20; GRIP=0.065
HANDS={'left':dict(wr=62,idx=49,mid=53,ring=57,pky=61,fingers=list(range(46,62))),'right':dict(wr=41,idx=28,mid=32,ring=36,pky=40,fingers=list(range(25,41)))}
unit=lambda v: v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def fit_paddle(K,masks,f,W,H,mscale=2.0,pins=None):
    """K: T x 70 x 3 keypoints in camera space, masks: T x h x w paddle outline (picture / mscale)."""
    T=K.shape[0]; proj=lambda p: np.stack([f*p[...,0]/p[...,2]+W/2, f*p[...,1]/p[...,2]+H/2],-1); pre=[None]*T; obs=[None]*T
    for i in range(T):
        ys,xs=np.where(masks[i])
        if len(xs)<25: continue
        P=np.stack([(xs+0.5)*mscale,(ys+0.5)*mscale],1); gaps={}
        for name,h in HANDS.items():
            G=K[i][h['fingers']].mean(0); g2=proj(G); gaps[name]=(np.linalg.norm(P-g2,axis=1).min(),G,g2)
        pre[i]=(P,gaps)
    ids=[i for i in range(T) if pre[i] is not None]
    if len(ids)<5: return None
    cen=np.array([pre[i][0].mean(0) for i in ids]); spd=np.r_[0,np.linalg.norm(np.diff(cen,axis=0),axis=1)]
    fast=[ids[j] for j in np.argsort(-spd)[:max(8,len(ids)//4)]]
    dom=min(HANDS,key=lambda n: np.median([pre[i][1][n][0] for i in fast])); oth='right' if dom=='left' else 'left'
    vh=hand_velocity(K,dom)
    # Which hand holds the paddle on each frame: the one the outline is nearer to, settled by a vote over the frames
    # round it (four either side), because one frame's hand points can be a few centimetres out. A single "paddle
    # hand" for the whole clip hung the paddle from the wrong hand whenever the body model swapped the player's
    # left and right, which it does for a player seen from behind (measured: nearer hand left in 54 frames, right in 37).
    near={i:(dom if pre[i][1][dom][0]<=pre[i][1][oth][0] else oth) for i in ids}; held={}
    for j,i in enumerate(ids):
        w=[near[q] for q in ids[max(0,j-4):j+5] if abs(q-i)<=4]; nd=w.count(dom); held[i]=dom if 2*nd>=len(w) else oth
    for i in ids:
        P,gaps=pre[i]; name=held[i]; d,G,g2=gaps[name]
        mu=P.mean(0); Q=P-mu; ev,evec=np.linalg.eigh(np.cov(Q.T)); ax=evec[:,1]
        if (mu-g2)@ax<0: ax=-ax
        nr=np.array([-ax[1],ax[0]]); pa=Q@ax; pw=Q@nr; a_hi,a_lo=np.percentile(pa,[98.5,1.5]); w_hi,w_lo=np.percentile(pw,[98,2])
        obs[i]=dict(hand=name,G=G,g2=g2,tip2=mu+ax*a_hi+nr*(w_hi+w_lo)/2,La=a_hi-a_lo,Wa=w_hi-w_lo,mu=mu,gap=d)
    cands=[None]*T
    for i,o in enumerate(obs):
        if o is None: continue
        G=o['G']; r=unit(np.array([(o['tip2'][0]-W/2)/f,(o['tip2'][1]-H/2)/f,1.0])); b=r@G; disc=b*b-G@G+LT*LT
        o['clamped']=bool(disc<0); root=np.sqrt(max(disc,0.0)); lst=[]
        for sgn in (-1,1):
            a=unit(r*(b+sgn*root)-G); ctr=G+a*0.2; v=unit(ctr); e1=unit(np.cross(a,v)); e2=np.cross(a,e1)
            c=float(np.clip(o['Wa']*ctr[2]/f/FACE_W,0,1)); psi=np.arccos(c)
            for ps in (-1,1):
                n=unit(np.cos(psi)*e2-ps*np.sin(psi)*e1)
                if n@v>0: n=-n
                lst.append((a,n))
        o['psi']=float(np.degrees(psi)); cands[i]=lst
    def hand_guess(i,name):
        h=HANDS[name]; k=K[i]; a=unit(k[h['idx']]-k[h['pky']]); mcp=(k[h['idx']]+k[h['mid']]+k[h['ring']]+k[h['pky']])/4; g=unit(mcp-k[h['wr']]); return a,unit(np.cross(a,g))
    idx=[i for i in range(T) if cands[i] is not None]
    def solve(wp,phi=None):
        cost=np.zeros((len(idx),4)); back=np.zeros((len(idx),4),int)
        for j,i in enumerate(idx):
            ah,nh=hand_guess(i,obs[i]['hand'])
            for c in range(4):
                a,n=cands[i][c]; pr=1-a@ah
                if phi is not None: nn=nh*np.cos(phi)+np.cross(ah,nh)*np.sin(phi); pr+=1-abs(n@nn)
                pr*=wp
                if pins and i in pins:
                    vv=unit(obs[i]['G']); ni=(n-vv*(n@vv))[:2]; lead=float(n@unit(vh[i])); side=0.0 if abs(lead)<SIDE_MIN else np.sign(lead)
                    if side*(ni@np.asarray(pins[i]))<0: pr+=6.0
                if j==0: cost[j,c]=pr; continue
                ip=idx[j-1]; gapf=min(3,i-ip); bv=1e9
                for cp in range(4):
                    a0,n0=cands[ip][cp]; v=cost[j-1,cp]+(np.arccos(np.clip(a0@a,-1,1))+np.arccos(np.clip(abs(n0@n),0,1)))/gapf
                    if v<bv: bv=v; back[j,c]=cp
                cost[j,c]=bv+pr
        c=int(np.argmin(cost[-1])); path=[c]
        for j in range(len(idx)-1,0,-1): c=back[j,c]; path.append(c)
        return path[::-1]
    path=solve(0.6); phis=[]
    for j,i in enumerate(idx):
        a,n=cands[i][path[j]]; ah,nh=hand_guess(i,obs[i]['hand']); nh=unit(nh-a*(nh@a)); nn=unit(n-a*(n@a)); ang=np.arctan2(np.cross(nh,nn)@a,nh@nn); phis.append(((ang+np.pi/2)%np.pi)-np.pi/2)
    phi=float(np.median(phis)); path=solve(0.6,phi)
    A=np.full((T,3),np.nan); N=np.full((T,3),np.nan); G=np.full((T,3),np.nan)
    for j,i in enumerate(idx): A[i],N[i]=cands[i][path[j]]; G[i]=obs[i]['G']
    last=None
    for i in idx:
        if last is not None and N[i]@N[last]<0: N[i]=-N[i]
        last=i
    def fill(X):
        X=X.copy(); ok=~np.isnan(X[:,0]); ii=np.arange(T)
        for c in range(3): X[:,c]=np.interp(ii,ii[ok],X[ok,c])
        return X
    A,N,G=fill(A),fill(N),fill(G); k=np.array([0.25,0.5,0.25]); sm=lambda X: np.stack([np.convolve(np.pad(X[:,c],1,mode='edge'),k,mode='valid') for c in range(3)],1)
    A=unit(sm(A)); N=sm(N); N=unit(N-A*np.sum(N*A,1,keepdims=True))
    NH=np.zeros((T,3))
    for i in range(T): ah,nh=hand_guess(i,dom); NH[i]=unit(nh*np.cos(phi)+np.cross(ah,nh)*np.sin(phi))     # where the hand's own pose says the face points (either sign)
    # How well the fitted paddle, drawn back into the picture, covers the outline it was fitted to (overlap over union, 0 to 1), and
    # whether the outline can be trusted as the paddle on that frame. A reading at a hit is only given where it can (see face_reading).
    iou=np.zeros(T); ok=np.zeros(T,bool); hh,ww=masks.shape[1:]
    for i in idx:
        face,hd=paddle_geometry(G[i],A[i],N[i]); pm=np.zeros((hh,ww),np.uint8)
        for poly in (face,hd):
            if poly[:,2].min()>0.05: cv2.fillPoly(pm,[np.round(proj(poly)/mscale).astype(np.int32)],1)
        m=masks[i].astype(bool); u=int((pm.astype(bool)|m).sum()); iou[i]=float((pm.astype(bool)&m).sum())/u if u else 0.0
        ok[i]=(not obs[i]['clamped']) and obs[i]['gap']<=GAP_MAX*obs[i]['La'] and iou[i]>=IOU_MIN
    return dict(A=A,N=N,G=G,obs=obs,dom=dom,vh=vh,nhand=NH,iou=iou,ok=ok,phi_deg=float(np.degrees(phi)),measured=np.array([o is not None for o in obs]))
IOU_MIN=0.5        # the fitted paddle must cover at least this share of the outline (overlap over union) for the outline to count as the paddle
GAP_MAX=0.5        # and the outline must start within this many outline-lengths of the paddle hand
HAND_MIN=1.5       # metres a second: below this the hand's direction is noise
SIDE_MIN=0.25      # how squarely the face must lead the swing before we say which side struck the ball
DEPTH_DOUBT=(0.5,1.0,2.0)   # the hand's speed towards or away from the camera is tried at these multiples; the leading side must not change
TURN_TOL=20.0      # degrees: the two possible turns of the face count as one reading when this close
SMALL_PX=80.0      # picture pixels: with a paddle outline shorter than this, drawn paddles of known angle were read up to 14 degrees out
PUSH_MIN=0.2       # how much closer to the ball's push one turn's normal must lie than the other's (cosines) for the ball to pick it
RANGE_MAX=25.0     # degrees: a range wider than this ('open, between 43 and 72') tells the player nothing, so it is withheld
UP_TOL=10.0        # degrees: two estimates of up may move the reading by this much at most
def hand_velocity(K,dom):
    """Velocity of the paddle hand in camera space, per frame, smoothed over 5 frames (units: metres a frame)."""
    H=K[:,HANDS[dom]['fingers']].mean(1); k=np.ones(5)/5
    H=np.stack([np.convolve(np.pad(H[:,c],2,mode='edge'),k,mode='valid') for c in range(3)],1); return np.gradient(H,axis=0)
def contact_frame(ball,fh,before=5,after=3):
    """The frame near fh on which the tracked ball's path bends most sharply from one frame to the next. Hits are found from the bend
    measured over several frames, which in slow motion can sit a few frames after the touch, by when the paddle has turned.
    ball: T x 2 picture positions (nan where not tracked). Returns fh unless another frame's bend is clearly sharper (1.5 times)."""
    T=len(ball); ok=lambda q: 0<=q<T and bool(np.isfinite(ball[q][0])); ch={}
    for q in range(max(0,fh-before),min(T,fh+after+1)):
        if not ok(q): continue
        a=next((q-j for j in (1,2) if ok(q-j)),None); b=next((q+j for j in (1,2) if ok(q+j)),None)
        if a is not None and b is not None: ch[q]=float(np.linalg.norm((np.asarray(ball[b],float)-ball[q])/(b-q)-(np.asarray(ball[q],float)-ball[a])/(q-a)))
    if not ch: return int(fh)
    q=max(ch,key=lambda k:(ch[k],-abs(k-fh))); return int(q) if ch[q]>1.5*ch.get(fh,0.0) else int(fh)
def face_reading(R,up,fh,fps=None,dv=None,up_alt=None):
    """Paddle face angle at a hit on frame fh. up: the up direction in camera space. fps: real frames a second, if known.
    dv: the ball's change of velocity in the picture at the hit (after minus before), if the ball was tracked through it.
    up_alt: a second, independent estimate of up, if there is one. The reading must not depend on which is used.
    Neutral is the face standing straight up and down. Open: the face that struck the ball tilts up to the sky; closed: down to the ground.
    A number is given only when each of these holds, and withheld ('unsure') otherwise:
      the outline is the paddle - on the contact frame and a frame next to it the fitted paddle covers the outline (R['ok']);
      which face struck the ball is known - the one leading the swing (paddle hand's motion) and the one the ball left from (dv), not
        always the one towards the camera. A hand that is hardly moving says nothing; the hand's motion towards or away from the camera
        is the least sure part of it, so the answer must stay the same with that part halved or doubled; if hand and ball disagree no
        side is named. Hand and ball together can give 'good'; one of them alone gives 'likely' at most;
      which way the face is turned is known - a paddle seen at an angle looks the same turned either way, so both are worked out. They
        must be within 20 degrees, or the ball must pick one. The hand's pose was already used to choose the fitted turn, so it cannot
        confirm it; it can only contradict;
      up is known - with a second estimate of up the reading must be within UP_TOL degrees of the first."""
    T=len(R['A']); a0,a1=max(0,fh-3),min(T,fh+2); A=R['A'][fh]; N=R['N'][fh]; vv=unit(R['G'][fh]+A*0.2); e1=unit(np.cross(A,vv)); N2=N-2*(N@e1)*e1
    up=np.asarray(up,float); ups=[unit(up)]+([unit(np.asarray(up_alt,float))] if up_alt is not None else []); upm=unit(np.sum(ups,axis=0))
    vmean=R['vh'][a0:a1].mean(0); sp=float(np.linalg.norm(vmean)); peak=float(np.linalg.norm(R['vh'],axis=1).max())
    moving=sp*fps>=HAND_MIN if fps else sp>=0.35*peak and sp>=0.01
    seen=bool(R['measured'][max(0,fh-2):fh+3].any())
    okf=np.asarray(R['ok'],bool) if 'ok' in R else np.asarray(R['measured'],bool)
    trusted=bool(okf[fh] and ((fh>0 and okf[fh-1]) or (fh+1<T and okf[fh+1])))
    o_=R['obs'][fh] if 'obs' in R and R['obs'][fh] else None; small=bool(o_ and o_['La']<SMALL_PX)     # a small paddle in the picture never gets better than 'about'
    out=dict(face_frame=int(fh),face_seen=seen,face_outline_ok=trusted,face_outline_px=round(float(o_['La'])) if o_ else None)
    dvu=None if dv is None or np.linalg.norm(dv)<1e-6 else unit(np.asarray(dv,float))
    def lead_of(n):
        if not moving: return 0.0
        l=[float(n@unit(vmean*np.array([1.0,1.0,s]))) for s in DEPTH_DOUBT]           # depth of the hand is the body model's weakest part
        return l[len(l)//2] if all(x>0 for x in l) or all(x<0 for x in l) else 0.0
    def ball_of(n):
        ni=(n-vv*(n@vv))[:2]; return float(unit(ni)@dvu) if dvu is not None and np.linalg.norm(ni)>0.15 else 0.0
    def one(n,u):
        lead,ball=lead_of(n),ball_of(n); votes=[np.sign(x) for x in (lead,ball) if abs(x)>=SIDE_MIN]
        side=0.0 if not votes or (len(votes)==2 and votes[0]!=votes[1]) else float(votes[0])
        return float(np.degrees(np.arcsin(np.clip((n*(side or 1.0))@u,-1,1)))),side,lead,ball,len(votes)
    # What tells the two turns apart: whether hand and ball name the same striking side for it. The hand's pose can only object.
    nh=R['nhand'][fh] if 'nhand' in R else None; m1,m2=(abs(float(N@nh)),abs(float(N2@nh))) if nh is not None else (0.0,0.0)
    agree=lambda n: (lambda l,b: 0 if abs(l)<SIDE_MIN or abs(b)<SIDE_MIN else (1 if l*b>0 else -1))(lead_of(n),ball_of(n))
    f_hand=1 if m1-m2>0.15 else (-1 if m2-m1>0.15 else 0); f_ball=1 if agree(N)>agree(N2) else (-1 if agree(N2)>agree(N) else 0); swapped=False
    if agree(N)<0 and agree(N2)>0: N,N2=N2,N; f_ball=1; f_hand=-f_hand; m1,m2=m2,m1; swapped=True      # the fit's turn has hand and ball at odds and the other does not
    # The ball can also pick the turn by direction, not only by side: a struck ball is pushed along the face's normal, so
    # in the picture its change of velocity should lie along the normal as drawn there. The two turns' normals point
    # different ways in the picture (they are mirror images across the handle's line), so when one lies clearly closer
    # to the ball's push than the other, that is the turn. Only when the side is not in dispute and both can be compared.
    if dvu is not None and f_ball==0 and agree(N)>=0 and agree(N2)>=0:
        al1,al2=abs(ball_of(N)),abs(ball_of(N2))
        if al1>0 and al2>0 and abs(al1-al2)>=PUSH_MIN:
            if al2>al1: N,N2=N2,N; f_hand=-f_hand; m1,m2=m2,m1; swapped=True
            f_ball=1; out['face_turn_by_push']=[round(max(al1,al2),2),round(min(al1,al2),2)]
    (d1,s1,l1,b1,nv),(d2,s2,l2,b2,_)=one(N,upm),one(N2,upm); word=lambda d: 'square' if abs(d)<5 else ('open' if d>0 else 'closed')
    up_spread=abs(one(N,ups[0])[0]-one(N,ups[1])[0]) if len(ups)>1 else 0.0
    close=s2!=0 and abs(d1-d2)<=TURN_TOL; why=None
    out.update(face_deg=round(d1),face_other_reading_deg=round(d2),face_leads_swing=round(l1,2),face_ball_leaves=round(b1,2),face_towards_camera=bool(float((N*(s1 or 1.0))@vv)<0),
               face_matches_drawn=not swapped,face_turn_settled_by=[w for w,f_ in (('ball',f_ball),) if f_>0 and f_hand>=0],face_up_spread_deg=round(up_spread,1))
    if not seen: conf,why='unsure','paddle outline lost at contact'
    elif not trusted: conf,why='unsure','the outline at contact is not clearly the paddle (hidden, too small, or mixed with the hand or ball)'
    elif s1==0: conf,why='unsure',('hand and ball disagree about which side struck the ball' if abs(l1)>=SIDE_MIN and abs(b1)>=SIDE_MIN
                                          else 'paddle hand hardly moving and ball not tracked through the hit' if not moving else 'the striking side is not clear (paddle moving edge-first, or it hangs on how far the hand moved towards the camera)')
    elif up_spread>UP_TOL: conf,why='unsure','which way is up could not be worked out well enough from this camera angle'
    elif close and word(d1)==word(d2): conf='good' if nv==2 and not small else 'likely'
    elif close: conf='likely'; d1=d2=(d1+d2)/2; out['face_deg']=round(d1)                          # either side of upright and close together: give the middle
    elif swapped: conf,why='unsure','the ball and the fitted paddle disagree about which way the face is turned'
    elif f_ball>0 and f_hand>=0: conf='likely'
    elif s2!=0 and word(d1)==word(d2) and abs(abs(d1)-abs(d2))<=RANGE_MAX: conf='range'
    elif s2!=0 and word(d1)==word(d2): conf,why='unsure','the two ways the paddle could be turned give angles too far apart to be worth stating'
    else: conf,why='unsure','the paddle could be turned either way and nothing in the picture settles it'
    if s2==0: d2=d1
    lo,hi=sorted([abs(d1),abs(d2)])
    text={'good':(f"face {abs(d1):.0f} deg {word(d1)}" if word(d1)!='square' else 'face square (straight up and down)'),
          'likely':(f"face about {abs(d1):.0f} deg {word(d1)}" if word(d1)!='square' else 'face about square'),
          'range':f"face {word(d1)}, between {lo:.0f} and {hi:.0f} deg",'unsure':'face angle not clear on this shot'}[conf]
    if conf=='unsure': out['face_deg']=None; out['face_other_reading_deg']=None
    out.update(face_word=word(d1) if conf!='unsure' else None,face_confidence=conf,face_why=why,face_text=text); return out
THIN_MAX=0.5       # outline width over length: at or under this the paddle is seen near enough edge-on for edge_reading
EDGE_PX=40.0       # the outline must be at least this long in the picture
def edge_reading(masks,fh,dv,mscale=2.0,up2=(0.0,-1.0)):
    """The face angle read straight off the picture, for a paddle seen edge-on (a camera to the side of the shot).
    Seen edge-on, the paddle is a thin bar and its face points along the picture, square to the bar; so the bar's lean
    from upright IS the face's tilt, with no 3D fit, no guess at depth and no choice between two turns. Which way it
    faces is the way the ball was pushed (dv, the ball's change of velocity in the picture, which must be mostly
    sideways). masks: T x h x w outlines of this player's paddle; fh: contact frame; up2: up in the picture.
    Returns None when it does not apply, else dict(face_deg, face_word, lo, hi, frames, thin): the reading on the
    contact frame, and the least and most over that frame and its neighbours (the paddle turns fast through the ball,
    so one frame's doubt about when contact was is a real doubt about the angle)."""
    if dv is None or abs(dv[0])<2*abs(dv[1]) or abs(dv[0])<1e-6: return None
    tgt=np.array([np.sign(dv[0]),0.0]); up2=unit(np.asarray(up2,float)); got={}
    for i in range(max(0,fh-1),min(len(masks),fh+3)):
        ys,xs=np.where(masks[i])
        if len(xs)<25: continue
        P=np.stack([(xs+0.5)*mscale,(ys+0.5)*mscale],1); Q=P-P.mean(0); ev,evec=np.linalg.eigh(np.cov(Q.T)); ax,nr=evec[:,1],evec[:,0]
        La=float(np.ptp(Q@ax)); Wa=float(np.percentile(Q@nr,98)-np.percentile(Q@nr,2))
        if La<EDGE_PX or Wa/La>THIN_MAX: continue
        n=nr if nr@tgt>0 else -nr
        if abs(n@tgt)<0.7: continue                       # the bar lies along the shot, not across it: not a face seen edge-on
        got[i]=(float(np.degrees(np.arcsin(np.clip(n@up2,-1,1)))),Wa/La)
    if fh not in got and fh+1 not in got: return None
    k=fh if fh in got else fh+1; d=got[k][0]; vals=[v[0] for v in got.values()]
    word=lambda d: 'square' if abs(d)<5 else ('open' if d>0 else 'closed')
    return dict(face_deg=round(d),face_word=word(d),lo=round(min(vals)),hi=round(max(vals)),frames=sorted(int(q) for q in got),thin=round(got[k][1],2))
def paddle_geometry(G,a,n):
    w=np.cross(a,n); pts=[]; r=0.045; h0,h1,hw=GRIP,LT,FACE_W/2
    for cxs,cys,a0 in [(hw-r,h1-r,0),(-(hw-r),h1-r,90),(-(hw-r),h0+r,180),(hw-r,h0+r,270)]:
        for t in np.radians(np.linspace(a0,a0+90,6)): pts.append(G+w*(cxs+r*np.cos(t))+a*(cys+r*np.sin(t)))
    face=np.array(pts); handle=np.array([G-a*GRIP+w*0.016,G+a*GRIP+w*0.016,G+a*GRIP-w*0.016,G-a*GRIP-w*0.016]); return face,handle
def paddle_tris(G,a,n,color=(70,118,62)):
    face,handle=paddle_geometry(G,a,n); c=face.mean(0); verts=[c]+list(face)+list(handle); nf=len(face); tris=[]; cols=[]
    for q in range(nf): tris.append([0,1+q,1+(q+1)%nf]); cols.append(color)
    h0=1+nf; tris+=[[h0,h0+1,h0+2],[h0,h0+2,h0+3]]; cols+=[(46,42,40)]*2
    return np.array(verts,np.float32),np.array(tris,np.int32),np.array(cols,np.float32),face
def paint(img,uv,depth,faces,cols,shade,facing,two_sided,alpha=1.0):
    a=uv[faces]; e1=a[:,1]-a[:,0]; e2=a[:,2]-a[:,0]; area=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]; body=~two_sided
    flip=1 if (np.sign(area[body])==np.sign(facing[body])).mean()>0.5 else -1
    keep=((area*flip>0)|two_sided)&(depth[faces].min(1)>0.05); idx=np.where(keep)[0]; idx=idx[np.argsort(-depth[faces].mean(1)[idx])]
    col=(cols[idx]*np.clip(shade[idx],0.2,1.0)[:,None]).astype(np.int32); pts=np.round(a[idx]*16).astype(np.int32); canvas=img if alpha>=1 else img.copy()
    for q in range(len(idx)): cv2.fillConvexPoly(canvas,pts[q],(int(col[q,0]),int(col[q,1]),int(col[q,2])),lineType=cv2.LINE_AA,shift=4)
    if alpha<1: cv2.addWeighted(canvas,alpha,img,1-alpha,0,dst=img)
def label(img,text,y=30,scale=0.75,x=12,color=(255,255,255)):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),4,cv2.LINE_AA); cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
