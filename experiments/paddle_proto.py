import cv2, numpy as np, json, subprocess, sys, math
name=sys.argv[1]; src=sys.argv[2]; hand=sys.argv[3]; t_from=float(sys.argv[4])
P=json.load(open(f'/home/claude/clips/pose/{name}.json')); W,H=P['width'],P['height']
# background: median of frames spread over the whole source video
dur=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',src],capture_output=True,text=True).stdout)
bgf=[]
for k in range(11):
    raw=subprocess.run(['ffmpeg','-loglevel','error','-ss',f'{max(0,min(dur-1,t_from-14+k*4)):.2f}','-i',src,'-frames:v','1','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    bgf.append(np.frombuffer(raw,np.uint8).reshape(H,W,3))
bg=np.median(np.stack(bgf),axis=0).astype(np.uint8); cv2.imwrite(f'/home/claude/clips/pd/{name}_bg.jpg',bg)
cap=cv2.VideoCapture(f'/home/claude/clips/{name}.mp4'); out=[]; res=[]
wr,el,ix,pk=(15,13,19,17) if hand=='left' else (16,14,20,18)
i=0
while True:
    ok,fr=cap.read()
    if not ok or i>=len(P['frames']): break
    f=P['frames'][i]; i+=1
    if not f: res.append(None); continue
    p=lambda j: np.array([f[j]['x']*W,f[j]['y']*H])
    U=np.linalg.norm((p(11)+p(12))/2-(p(23)+p(24))/2)
    Wp=p(wr); half=int(1.3*U); cx,cy=int(Wp[0]),int(Wp[1]); x0,y0=max(0,cx-half),max(0,cy-half); x1,y1=min(W,cx+half),min(H,cy+half)
    crop=fr[y0:y1,x0:x1]; d=cv2.absdiff(crop,bg[y0:y1,x0:x1]).max(axis=2); fg=(cv2.GaussianBlur(d,(3,3),0)>28).astype(np.uint8)
    body=np.zeros_like(fg)
    def cap_(a,b,r): cv2.line(body,(int(a[0]-x0),int(a[1]-y0)),(int(b[0]-x0),int(b[1]-y0)),1,int(2*r*U))
    for a,b,r in [(11,13,.15),(13,15,.11),(12,14,.15),(14,16,.11),(23,25,.2),(25,27,.15),(24,26,.2),(26,28,.15),(11,12,.2),(23,24,.25)]: cap_(p(a),p(b),r)
    cap_((p(11)+p(12))/2,(p(23)+p(24))/2,.42); cv2.circle(body,(int(p(0)[0]-x0),int(p(0)[1]-y0)),int(.32*U),1,-1)
    for hw in (15,16): cv2.circle(body,(int(p(hw)[0]-x0),int(p(hw)[1]-y0)),int(.1*U),1,-1)
    m=fg&(1-body); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(m,8)
    best=None
    for c in range(1,n):
        area=stats[c,cv2.CC_STAT_AREA]
        if area<0.02*U*U or area>0.6*U*U: continue
        ys,xs=np.where(lab==c); pts=np.stack([xs+x0,ys+y0],1).astype(np.float32)
        dist=np.hypot(pts[:,0]-Wp[0],pts[:,1]-Wp[1]).min()
        if dist>0.25*U: continue
        mu=pts.mean(0); q=pts-mu; ev,evec=np.linalg.eigh(np.cov(q.T)); ax=evec[:,1]; pr=q@ax; pw=q@evec[:,0]
        L=(pr.max()-pr.min())/U; Wd=(pw.max()-pw.min())/U; fill=area/max(1,(pr.max()-pr.min())*(pw.max()-pw.min()))
        cd=np.linalg.norm(mu-Wp)/U
        if not (0.4<=L<=1.3 and 0.04<=Wd<=0.6 and fill>=0.55 and 0.15<=cd<=0.9): continue
        if best is None or area>best[0]: best=(area,c,mu,ax,L,Wd,pr,pw,fill)
    r=None
    if best:
        area,c,mu,ax,L,Wd,pr,pw,fill=best
        if (mu-Wp)@ax<0: ax=-ax
        nrm=np.array([-ax[1],ax[0]]); cc=mu+ax*(pr.max()+pr.min())/2*np.sign((mu-Wp)@best[3] if False else 1)
        a0=best[3]; cc=mu+a0*(pr.max()+pr.min())/2+np.array([-a0[1],a0[0]])*0  # centre along major axis
        e0=np.array([-a0[1],a0[0]]) if abs(np.dot(np.array([-a0[1],a0[0]]),np.linalg.eigh(np.cov((np.stack([np.where(lab==c)[1]+x0,np.where(lab==c)[0]+y0],1)-mu).T))[1][:,0]))>0 else None
        box=[(cc+a0*sx*L*U/2+np.array([-a0[1],a0[0]])*sy*Wd*U/2).tolist() for sx,sy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        r=dict(c=cc.tolist(),ax=ax.tolist(),L=float(L),W=float(Wd),box=box,fill=float(fill))
    res.append(r)
    if (i-1)%6==0:
        vis=fr[y0:y1,x0:x1].copy(); vis[m>0]=(0.5*vis[m>0]+np.array([0,0,127])).astype(np.uint8)
        if r: cv2.polylines(vis,[np.int32(np.array(r['box'])-[x0,y0])],True,(0,255,255),1)
        cv2.circle(vis,(int(Wp[0]-x0),int(Wp[1]-y0)),3,(255,0,255),-1)
        vis=cv2.resize(vis,(200,200)); cv2.putText(vis,f"{P['times'][i-1]:.1f}"+(f" L{r['L']:.2f} W{r['W']:.2f}" if r else ''),(3,14),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1); out.append(vis)
json.dump(res,open(f'/home/claude/clips/pd/{name}.json','w'))
out=out[:60]; rows=[np.hstack(out[k:k+10]) for k in range(0,len(out)-len(out)%10,10)]
cv2.imwrite(f'/home/claude/clips/pd/{name}_viz.jpg',np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,85]); print('found',sum(1 for r in res if r),'of',len(res))
