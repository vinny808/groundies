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
def still_candidates(clip,W,H):
    """Ball-sized yellow blobs, including ones that barely moved.

    The motion test drops a ball that hangs by the paddle for a frame. These
    sightings are only used to carry an existing track across that gap.
    """
    T_out=[]; s=W/1280.0
    for f in reader(clip):
        hsv=cv2.cvtColor(cv2.GaussianBlur(f,(0,0),0.8*s),cv2.COLOR_BGR2HSV)
        yel=cv2.inRange(hsv,(18,45,110),(52,255,255))
        n,lab,st,cen=cv2.connectedComponentsWithStats(yel,connectivity=8); cs=[]
        for k in range(1,n):
            x,y,w,h,ar=st[k]
            if ar<4*s*s or ar>180*s*s or max(w,h)>28*s or min(w,h)<3: continue
            if max(w,h)>2.4*max(1,min(w,h)): continue
            cs.append((float(cen[k][0]),float(cen[k][1]),float(ar)))
        T_out.append(cs)
    return T_out

def carry_still(tr, still, C, s):
    """Fill a one-to-three frame gap with a still yellow blob on the track's path."""
    T=len(still)
    st=[]
    for i in range(T):
        Ci=np.linalg.inv(C[i]); st.append([(Ci@np.array([x,y,1]))[:2] for x,y,a in still[i]])
    for t in tr:
        if len(t['f'])<2: continue
        travel=float(np.linalg.norm(np.asarray(t['p'][-1])-np.asarray(t['p'][0])))
        if travel<18*s: continue
        have=set(t['f'])
        for i in range(t['f'][0], min(T, t['f'][-1]+4)):
            if i in have or not st[i]: continue
            # predict from the nearest earlier point on this track
            prev=[(f,p) for f,p in zip(t['f'], t['p']) if f<i]
            if not prev: continue
            f0,p0=prev[-1]; dt=i-f0
            if dt>3: continue
            v=t['v'] if t['v'] is not None else np.zeros(2)
            pred=np.asarray(p0)+np.asarray(v)*dt
            best=None
            for q,p in enumerate(st[i]):
                d=float(np.linalg.norm(p-pred))
                if d<28*s and (best is None or d<best[0]): best=(d,q)
            if best is None: continue
            q=best[1]
            t['p'].append(st[i][q]); t['f'].append(i); t['a'].append(still[i][q][2])
        order=np.argsort(t['f'])
        t['f']=[t['f'][k] for k in order]; t['p']=[t['p'][k] for k in order]; t['a']=[t['a'][k] for k in order]
    return tr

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
    tr=split_hand(tr,C,K2,boxes); sc=[]
    for t in tr:
        if len(t['f'])<5: continue
        P=np.array(t['p']); F=np.array(t['f']); travel=np.linalg.norm(P[-1]-P[0]); path=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
        # share of points inside a player's box (frame coordinates)
        ins=0
        for p,f in zip(P,F):
            q=(C[f]@np.array([p[0],p[1],1]))[:2]; b=boxes[:,f]
            ins+=bool(((q[0]>b[:,0])&(q[0]<b[:,2])&(q[1]>b[:,1])&(q[1]<b[:,3])).any())
        ins/=len(F); straight=travel/(path+1e-6)
        if travel<25*s or (ins>0.85 and travel<120*s): continue
        # A ball in play moves. A yellow speck that sits in view for the whole clip can last more
        # frames than the real ball and used to win on length alone (the owner's 1 s trim).
        if travel / max(1, int(F[-1] - F[0])) < 4.0 * s: continue
        score=len(F)*straight*(1.3-ins)
        # A ball in a hit window meets the paddle hand. A longer track that never
        # comes near the hand is usually a shoe, a floor mark, or the head.
        # split_hand has already cut stretches that ride on the hand itself.
        if K2 is not None and K2.shape[0]:
            near=0
            for p,f in zip(P,F):
                q=(C[f]@np.array([p[0],p[1],1]))[:2]
                hit=False
                for pl in range(K2.shape[0]):
                    R=0.22*(boxes[pl,f,3]-boxes[pl,f,1])
                    if min(np.hypot(*(K2[pl,f,w]-q)) for w in (41,62))<R:
                        hit=True; break
                near+=hit
            score=score*(0.2+near/len(F))
        sc.append((score,t))
    sc.sort(key=lambda x:-x[0]); taken=np.zeros(T,bool); keep=[]
    for score,t in sc:
        F=np.array(t['f'])
        if taken[F[0]:F[-1]+1].mean()>0.2: continue
        # must connect roughly to neighbours already kept
        taken[F[0]:F[-1]+1]=True; keep.append(t)
    keep.sort(key=lambda t:t['f'][0]); return keep
def run(clip,npz):
    Z=np.load(npz); boxes=Z['boxes']; C,W,H=global_motion(clip,boxes); T=len(C); s=W/1280
    c=candidates(clip,C,W,H); tr=link(c,C,s)
    tr=carry_still(tr, still_candidates(clip,W,H), C, s)
    keep=choose(tr,boxes,C,s,T,Z['pred_keypoints_2d'] if 'pred_keypoints_2d' in Z.files else None)
    ball=np.full((T,2),np.nan,np.float32)
    for t in keep:
        for p,f in zip(t['p'],t['f']): ball[f]=(C[f]@np.array([p[0],p[1],1]))[:2]
    pan=[float(C[i][0,2]) for i in range(T)]
    return None,ball,keep,C,pan

def events(ball,C,masks,s,mscale=2.0):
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
    ev=[]
    for k in sorted(V,key=lambda k:-dv[k]):
        if dv[k]<3.0*s or any(abs(k-e['frame'])<8 for e in ev): continue
        a,b=V[k]; best=(1e9,-1)
        for p in range(masks.shape[0]):
            for f in range(max(0,k-2),min(T,k+3)):
                if not ok[f]: continue
                ys,xs=np.where(masks[p,f])
                if len(xs)<5: continue
                d=np.hypot(xs*mscale-ball[f,0],ys*mscale-ball[f,1]).min()
                if d<best[0]: best=(d,p)
        kind='hit' if best[0]<26*s else ('bounce' if a[1]>0.5*s and b[1]<a[1]-1.5*s else 'unknown')
        ev.append(dict(frame=int(k),kind=kind,player=int(best[1]) if kind=='hit' else -1,paddle_gap_px=round(float(best[0]),1),v_before=[round(float(v),1) for v in a],v_after=[round(float(v),1) for v in b],change=round(float(dv[k]),1)))
    ev.sort(key=lambda e:e['frame']); return ev,S
