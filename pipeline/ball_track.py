import sys, json, numpy as np, cv2
def reader(clip):
    cap=cv2.VideoCapture(clip)
    while True:
        ok,f=cap.read()
        if not ok: break
        yield f
def global_motion(clip,boxes):
    """affine from frame i to frame i+1 using background corners (players masked out); one frame in memory at a time"""
    A=[np.eye(3)]; prev=None; i=0; W=H=0
    for f in reader(clip):
        H,W=f.shape[:2]; g=cv2.cvtColor(cv2.resize(f,(W//2,H//2)),cv2.COLOR_BGR2GRAY)
        if prev is not None:
            mask=np.full(prev.shape,255,np.uint8)
            for b in boxes[:,i-1]: cv2.rectangle(mask,(int(b[0]/2-10),int(b[1]/2-10)),(int(b[2]/2+10),int(b[3]/2+10)),0,-1)
            p=cv2.goodFeaturesToTrack(prev,400,0.01,8,mask=mask); M=None
            if p is not None and len(p)>20:
                q,st,_=cv2.calcOpticalFlowPyrLK(prev,g,p,None); ok=st[:,0]==1
                if ok.sum()>20: M,_=cv2.estimateAffinePartial2D(p[ok]*2,q[ok]*2,method=cv2.RANSAC,ransacReprojThreshold=1.5)
            A.append(np.vstack([M,[0,0,1]]) if M is not None else np.eye(3))
        prev=g; i+=1
    C=[np.eye(3)]
    for k in range(1,i): C.append(A[k]@C[-1])
    return C,W,H
def candidates(clip,C,W,H,gap=3):
    T=len(C); s=W/1280.0; out=[None]*T; buf={}
    def do(i):
        ds=[]
        for j in (i-gap,i+gap):
            if 0<=j<T:
                M=(C[i]@np.linalg.inv(C[j]))[:2]; w=cv2.warpAffine(buf[j],M,(W,H),borderMode=cv2.BORDER_REPLICATE); ds.append(cv2.absdiff(buf[i],w).max(2))
        d=ds[0] if len(ds)==1 else cv2.min(ds[0],ds[1])
        hsv=cv2.cvtColor(buf[i],cv2.COLOR_BGR2HSV); yel=cv2.inRange(hsv,(18,45,110),(52,255,255))
        m=cv2.bitwise_and((d>26).astype(np.uint8),(yel>0).astype(np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,lab,st,cen=cv2.connectedComponentsWithStats(m,connectivity=8); cs=[]
        for k in range(1,n):
            x,y,w,h,ar=st[k]
            if ar<4*s*s or ar>400*s*s or max(w,h)>45*s: continue
            cs.append((float(cen[k][0]),float(cen[k][1]),float(ar)))
        out[i]=cs
    for j,f in enumerate(reader(clip)):
        buf[j]=cv2.GaussianBlur(f,(0,0),0.8*s)
        i=j-gap
        if i>=0: do(i)
        buf.pop(j-2*gap,None)
    for i in range(max(0,T-gap),T): do(i)
    return out
def link(c,C,s):
    """tracklets in stabilised (frame-0) coordinates with constant-velocity prediction"""
    T=len(c); st=[]
    for i in range(T):
        Ci=np.linalg.inv(C[i]); st.append([(Ci@np.array([x,y,1]))[:2] for x,y,a in c[i]])
    tr=[]; live=[]
    for i in range(T):
        used=set(); nl=[]
        for t in live:
            last_i=t['f'][-1]; dt=i-last_i
            if dt>5: continue
            v=t['v'] if t['v'] is not None else np.zeros(2); pred=t['p'][-1]+v*dt; rad=(22 if t['v'] is not None else 45)*s*(1+0.5*(dt-1))
            best=None
            for q,p in enumerate(st[i]):
                if q in used: continue
                d=np.linalg.norm(p-pred)
                if d<rad and (best is None or d<best[0]): best=(d,q)
            if best:
                q=best[1]; used.add(q); nv=(st[i][q]-t['p'][-1])/dt; t['v']=nv if t['v'] is None else 0.5*t['v']+0.5*nv; t['p'].append(st[i][q]); t['f'].append(i); t['a'].append(c[i][q][2])
            nl.append(t)
        for q,p in enumerate(st[i]):
            if q not in used: t=dict(p=[p],f=[i],a=[c[i][q][2]],v=None); tr.append(t); nl.append(t)
        live=nl
    return tr
def split_hand(tr,C,K2,boxes):
    """cut out stretches where the tracked thing rides on a player's hand (it is the hand, not the ball)"""
    if K2 is None or K2.shape[0]==0: return tr
    out=[]
    for t in tr:
        n=len(t['f']); near=np.zeros(n,bool)
        for j,(p,f) in enumerate(zip(t['p'],t['f'])):
            q=(C[f]@np.array([p[0],p[1],1]))[:2]
            for pl in range(K2.shape[0]):
                R=0.055*(boxes[pl,f,3]-boxes[pl,f,1])
                if min(np.hypot(*(K2[pl,f,w]-q)) for w in (41,62))<R: near[j]=True
        # runs of at least 5 near-hand frames
        j=0; cuts=[]
        while j<n:
            if near[j]:
                k=j
                while k<n and (near[k] or (k+1<n and near[k+1])): k+=1
                if k-j>=5: cuts.append((j,k))
                j=k
            else: j+=1
        if not cuts: out.append(t); continue
        a=0
        for j,k in cuts+[(n,n)]:
            if j-a>=1: out.append(dict(p=t['p'][a:j],f=t['f'][a:j],a=t['a'][a:j],v=None))
            a=k
    return out
def choose(tr,boxes,C,s,T,K2=None):
    tr=split_hand(tr,C,K2,boxes); sc=[]; aside=[]
    for t in tr:
        if len(t['f'])<5: continue
        P=np.array(t['p']); F=np.array(t['f']); travel=np.linalg.norm(P[-1]-P[0]); path=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
        # share of points inside a player's box (frame coordinates)
        ins=0
        for p,f in zip(P,F):
            q=(C[f]@np.array([p[0],p[1],1]))[:2]; b=boxes[:,f]
            ins+=bool(((q[0]>b[:,0])&(q[0]<b[:,2])&(q[1]>b[:,1])&(q[1]<b[:,3])).any())
        ins/=len(F); straight=travel/(path+1e-6)
        if travel<25*s: continue
        if ins>0.85 and travel<120*s:
            # Mostly inside a player's box and not gone far: usually a yellow speck on the player, so it is set
            # aside. But when the player fills the picture (close or slow-motion footage) the real ball's flight
            # after the hit is like this too, so it gets a second chance below if it carries on from a kept track.
            if straight>=0.8 and travel/max(1,int(F[-1]-F[0]))>=4.0*s: aside.append(t)
            continue
        # A ball in play moves. A yellow speck that sits in view for the whole clip can last more
        # frames than the real ball and used to win on length alone (the owner's 1 s trim).
        if travel / max(1, int(F[-1] - F[0])) < 4.0 * s: continue
        sc.append((len(F)*straight*(1.3-ins),t))
    sc.sort(key=lambda x:-x[0]); taken=np.zeros(T,bool); keep=[]
    for score,t in sc:
        F=np.array(t['f'])
        if taken[F[0]:F[-1]+1].mean()>0.2: continue
        # must connect roughly to neighbours already kept
        taken[F[0]:F[-1]+1]=True; keep.append(t)
    # Second chance: a set-aside track that starts just after a kept one ends (or ends just before one starts), close
    # by, is the same ball on the other side of the paddle, where it is hidden for a few frames.
    hgt=float(np.median(boxes[:,:,3]-boxes[:,:,1])) if boxes.size else 300*s
    for t in sorted(aside,key=lambda t:t['f'][0]):
        F=np.array(t['f'])
        if taken[F[0]:F[-1]+1].mean()>0.2: continue
        for k in list(keep):
            after=0<F[0]-k['f'][-1]<=15 and np.linalg.norm(np.array(t['p'][0])-np.array(k['p'][-1]))<0.6*hgt
            before=0<k['f'][0]-F[-1]<=15 and np.linalg.norm(np.array(t['p'][-1])-np.array(k['p'][0]))<0.6*hgt
            if after or before:
                taken[F[0]:F[-1]+1]=True; keep.append(t); break
    keep.sort(key=lambda t:t['f'][0]); return keep
def run(clip,npz):
    Z=np.load(npz); boxes=Z['boxes']; C,W,H=global_motion(clip,boxes); T=len(C); s=W/1280
    c=candidates(clip,C,W,H); tr=link(c,C,s); keep=choose(tr,boxes,C,s,T,Z['pred_keypoints_2d'] if 'pred_keypoints_2d' in Z.files else None)
    ball=np.full((T,2),np.nan,np.float32)
    for t in keep:
        for p,f in zip(t['p'],t['f']): ball[f]=(C[f]@np.array([p[0],p[1],1]))[:2]
    pan=[float(C[i][0,2]) for i in range(T)]
    return None,ball,keep,C,pan

GAP_HIT=14         # frames: the longest gap in the ball's track that a hit is looked for in
def events(ball,C,masks,s,mscale=2.0,boxes=None):
    """contacts and bounces from sharp changes in the ball's path (camera movement removed)"""
    T=len(ball); ok=np.isfinite(ball[:,0]); S=np.full((T,2),np.nan)
    for f in np.where(ok)[0]: S[f]=(np.linalg.inv(C[f])@np.array([ball[f,0],ball[f,1],1]))[:2]
    def vel(a,b):
        idx=[f for f in range(a,b+1) if 0<=f<T and ok[f]]
        if len(idx)<3: return None
        t=np.array(idx,float); return np.array([np.polyfit(t,S[idx,0],1)[0],np.polyfit(t,S[idx,1],1)[0]])
    dv=np.zeros(T); V={}
    for k in range(T):
        if not ok[k]: continue
        a=vel(k-5,k); b=vel(k,k+5)
        if a is None or b is None: continue
        dv[k]=np.linalg.norm(b-a); V[k]=(a,b)
    # The ball is hidden for a few frames right at the paddle, most of all in close or slow-motion footage, so the
    # bend often falls in a gap of the track where the loop above cannot look. For each short gap, the paths either
    # side are carried into it as straight lines; where they come closest is when and where the ball was struck.
    seen=np.where(ok)[0]; gaps={}
    for a_,b_ in zip(seen[:-1],seen[1:]):
        if not 2<=b_-a_<=GAP_HIT: continue
        va,vb=vel(a_-5,a_),vel(b_,b_+5)
        if va is None or vb is None: continue
        rel=va-vb; d0=S[a_]-S[b_]-va*a_+vb*b_; den=float(rel@rel)
        t=-(d0@rel)/den if den>1e-9 else None
        if t is None or not a_<=t<=b_: t=(a_+b_)/2            # the lines do not meet inside the gap: the ball was at the paddle while hidden, so the middle of the gap
        t=float(t)
        k=int(round(t)); pos=(S[a_]+va*(t-a_)+S[b_]+vb*(t-b_))/2
        if np.linalg.norm(vb-va)>dv[k]:
            dv[k]=np.linalg.norm(vb-va); V[k]=(va,vb); gaps[k]=(C[k]@np.array([pos[0],pos[1],1.0]))[:2]
    ev=[]
    for k in sorted(V,key=lambda k:-dv[k]):
        if dv[k]<3.0*s or any(abs(k-e['frame'])<8 for e in ev): continue
        if any(abs(k-e['frame'])<15 and e['change']>=3*dv[k] for e in ev): continue      # a faint bend right beside a sharp one is the same touch seen twice (slow motion)
        a,b=V[k]; best=(1e9,-1)
        for p in range(masks.shape[0]):
            for f in range(max(0,k-2),min(T,k+3)):
                if k in gaps and f!=k: continue
                if k not in gaps and not ok[f]: continue
                ys,xs=np.where(masks[p,f])
                if len(xs)<5: continue
                bx,by=gaps[k] if k in gaps else ball[f]
                d=np.hypot(xs*mscale-bx,ys*mscale-by).min()
                if d<best[0]: best=(d,p)
        kind='hit' if best[0]<26*s else ('bounce' if a[1]>0.5*s and b[1]<a[1]-1.5*s else 'unknown')
        ev.append(dict(frame=int(k),kind=kind,player=int(best[1]) if kind=='hit' else -1,paddle_gap_px=round(float(best[0]),1),v_before=[round(float(v),1) for v in a],v_after=[round(float(v),1) for v in b],change=round(float(dv[k]),1),in_gap=bool(k in gaps)))
    if boxes is not None:
        # A "ball" that never leaves the player's own outline is something on the player (a hand, a wristband, the
        # paddle's edge) that the tracker took for the ball. A struck ball arrives from outside or leaves to outside.
        for e in ev:
            if e['kind']=='hit' and on_player(ball,boxes[e['player']],e['frame']): e['kind']='unknown'; e['player']=-1; e['why_not_hit']='the tracked dot never left the player'
    ev.sort(key=lambda e:e['frame']); return ev,S


def at(ball, f, reach=20):
    """Where the ball was at frame f. A bounce or a hit can be placed inside a short stretch where the ball was not
    seen, so the place is read off the straight line between the sightings either side (or the nearest one)."""
    ball = np.asarray(ball, float); T = len(ball); f = int(f)
    if 0 <= f < T and np.isfinite(ball[f]).all():
        return ball[f].copy()
    a = next((q for q in range(min(f, T) - 1, max(-1, f - reach - 1), -1) if np.isfinite(ball[q]).all()), None)
    b = next((q for q in range(max(f, -1) + 1, min(T, f + reach + 1)) if np.isfinite(ball[q]).all()), None)
    if a is not None and b is not None:
        return ball[a] + (ball[b] - ball[a]) * (f - a) / (b - a)
    if a is not None or b is not None:
        return ball[a if a is not None else b].copy()
    return None


ON_PLAYER_REACH = 10    # frames either side of a hit in which the ball must be seen away from the player


def on_player(ball, box, k, reach=ON_PLAYER_REACH, least=4, still=0.25):
    """True when the tracked dot near frame k is something on the player, not the ball: every sighting within
    `reach` frames lies inside the player's box at that frame (box: T x 4, x0 y0 x1 y1), there are at least `least`
    of them, and the dot keeps its place on the body (it moves less than `still` of the player's height relative
    to the middle of the box). A real ball crosses the body: with the camera close, or behind the player, it can
    be inside the box the whole time and is still a ball."""
    ball = np.asarray(ball, float); box = np.asarray(box, float); T = min(len(ball), len(box)); rel = []; hs = []
    for f in range(max(0, int(k) - reach), min(T, int(k) + reach + 1)):
        if not np.isfinite(ball[f]).all() or not np.isfinite(box[f]).all():
            continue
        if not (box[f, 0] <= ball[f, 0] <= box[f, 2] and box[f, 1] <= ball[f, 1] <= box[f, 3]):
            return False
        rel.append(ball[f] - [(box[f, 0] + box[f, 2]) / 2, (box[f, 1] + box[f, 3]) / 2]); hs.append(box[f, 3] - box[f, 1])
    if len(rel) < least:
        return False
    rel = np.array(rel)
    return bool(np.ptp(rel, axis=0).max() < still * float(np.median(hs)))


ON_PADDLE_RUN = 3       # frames in a row on the paddle before a tracked dot is taken for the paddle itself


def off_paddle(ball, masks, mscale=2.0, run=ON_PADDLE_RUN):
    """The ball track without the stretches where the tracker was following the paddle (a bright paddle edge looks
    like the ball): sightings that lie on a paddle outline for `run` frames in a row or more are removed. A ball
    really at the paddle is there for a frame or two. masks: players x frames x h x w at 1/mscale of the picture.
    Returns (track, frames removed)."""
    ball = np.array(ball, float); T = min(len(ball), masks.shape[1] if masks.ndim == 4 else 0); on = np.zeros(len(ball), bool)
    for f in range(T):
        if not np.isfinite(ball[f]).all():
            continue
        x = int(round(ball[f, 0] / mscale)); y = int(round(ball[f, 1] / mscale))
        if 0 <= y < masks.shape[2] and 0 <= x < masks.shape[3] and masks[:, f, max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
            on[f] = True
    gone = []; f = 0
    while f < len(on):
        if on[f]:
            g = f
            while g + 1 < len(on) and (on[g + 1] or not np.isfinite(ball[g + 1]).all()) and any(on[g + 1:g + 4]):
                g += 1
            while g > f and not on[g]:
                g -= 1
            idx = [q for q in range(f, g + 1) if on[q]]
            if len(idx) >= run:
                gone += idx
            f = g + 1
        else:
            f += 1
    ball[gone] = np.nan
    return ball, gone

