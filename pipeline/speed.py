import sys, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
FT=0.3048
def camera_from_court(Hm,W,H):
    """Full camera (focal, rotation, position) from the court-plane mapping. Court metres: x from net, y from far sideline, z up."""
    G=np.linalg.inv(Hm)@np.diag([1/FT,1/FT,1.0]); c=np.array([W/2,H/2]); Tc=np.array([[1,0,-c[0]],[0,1,-c[1]],[0,0,1.0]]); G=Tc@G; h1,h2=G[:,0],G[:,1]
    # zero-skew, square pixels, centre principal point:  h1.w.h2=0 and h1.w.h1=h2.w.h2 with w=diag(1/f2,1/f2,1)
    a=h1[0]*h2[0]+h1[1]*h2[1]; b=h1[2]*h2[2]; f2a=-a/b if b!=0 else np.nan
    n=(h1[0]**2+h1[1]**2)-(h2[0]**2+h2[1]**2); d=h2[2]**2-h1[2]**2; f2b=n/d if d!=0 else np.nan
    return G,f2a,f2b
def build(G,f,W,H):
    Ki=np.diag([1/f,1/f,1.0]); A=Ki@G; s=1/np.sqrt(np.linalg.norm(A[:,0])*np.linalg.norm(A[:,1])); A=A*s
    if A[2,2]<0: A=-A
    r1,r2,t=A[:,0],A[:,1],A[:,2]; U,_,Vt=np.linalg.svd(np.stack([r1,r2,np.cross(r1,r2)],1)); R=U@Vt
    if R[1,2]>0: R[:,2]=-R[:,2]          # court z (up) must point up in the picture (image y decreases)
    K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.0]]); return K,R,t
def proj(K,R,t,X): x=(K@(R@X.T+t[:,None])).T; return x[:,:2]/x[:,2:3]
def fly(p0,v0,n,dt,k=0.040,g=9.81,sub=4):
    P=[p0.copy()]; p=p0.copy(); v=v0.copy(); h=dt/sub
    for _ in range(n-1):
        for _ in range(sub):
            a=np.array([0,0,-g])-k*np.linalg.norm(v)*v; v=v+a*h; p=p+v*h
        P.append(p.copy())
    return np.array(P)
