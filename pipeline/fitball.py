import sys, json, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); import speed as SP
def fit_segment(K,R,t,obs_px,frames,dt=None,ground_end=None,p0_prior=None,k=0.040):
    """obs_px: N x 2 ball pixels (reference-frame coordinates), frames: N frame numbers. Returns p0, v0, dt, rms px."""
    fr=np.asarray(frames)-frames[0]; n=int(fr[-1])+1
    def unpack(x): return x[:3],x[3:6],(dt if dt is not None else np.exp(x[6]))
    def res(x):
        p0,v0,d=unpack(x); P=SP.fly(p0,v0,n,d,k=k); uv=SP.proj(K,R,t,P[fr]); r=list(((uv-obs_px)/3.0).ravel())
        if ground_end is not None: r+=[(P[-1,2]-0.037)/0.03,(P[-1,0]-ground_end[0])/0.15,(P[-1,1]-ground_end[1])/0.15]
        if p0_prior is not None: r+=list((p0-p0_prior[0])/p0_prior[1]*(1.0 if ground_end is not None else 0.35*np.sqrt(len(fr))))
        r.append(min(0.0,p0[2])*50)
        return np.array(r)
    best=None
    for d0 in ([dt] if dt is not None else [1/30,1/60,1/120,1/240]):
        for start in (p0_prior[0] if p0_prior is not None else np.array([-4.0,2.0,2.5]),):
            T_=n*d0; end=np.array([ground_end[0],ground_end[1],0.04]) if ground_end is not None else start+np.array([-8.0,0,3.0])
            v0=(end-start)/T_+np.array([0,0,0.5*9.81*T_]); x0=list(start)+list(v0)+([] if dt is not None else [np.log(d0)])
            try: s=least_squares(res,x0,loss='soft_l1',max_nfev=400)
            except Exception as e: continue
            if best is None or s.cost<best.cost: best=s
    p0,v0,d=unpack(best.x); P=SP.fly(p0,v0,n,d,k=k); uv=SP.proj(K,R,t,P[fr]); rms=float(np.sqrt(((uv-obs_px)**2).sum(1).mean()))
    return dict(p0=p0,v0=v0,dt=d,rms_px=rms,path=P,speed0=float(np.linalg.norm(v0)),speed_end=float(np.linalg.norm((P[-1]-P[-2])/d)),apex=float(P[:,2].max()),secs=float(n*d))
