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
    for i in ids:
        P,gaps=pre[i]; name=oth if (gaps[dom][0]>0.25*np.sqrt(len(P))*mscale+18 and gaps[oth][0]<10) else dom; d,G,g2=gaps[name]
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
                    vv=unit(obs[i]['G']); ni=(n-vv*(n@vv))[:2]
                    if ni@np.asarray(pins[i])<0: pr+=6.0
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
    return dict(A=A,N=N,G=G,obs=obs,dom=dom,phi_deg=float(np.degrees(phi)),measured=np.array([o is not None for o in obs]))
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
