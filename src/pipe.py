"""One lidar pipeline for every fire. Usage: pipe.py [fire ...]. Writes data/feat/<fire>.parquet."""
import sys,os; sys.path.insert(0,'src')
import numpy as np,pandas as pd,time,datetime,zlib
from collections import OrderedDict; from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd; from pyproj import Transformer
from ept import EPT; from fires import SURV,homes
R=.5; TILE=200; M=62; CAP=int(os.environ.get('CAP',3000)); SP=.6; THIN=9.
class Src:
    def __init__(s,name,cut,utm):
        s.e=EPT(name); s.span=s.e.m.get('span',s.e.m.get('ticks',128)); s.cut=(cut-datetime.datetime(1980,1,6)).total_seconds()-1e9; s.c=OrderedDict(); s.h={}
        s.F=Transformer.from_crs(3857,utm,always_xy=True); s.I=Transformer.from_crs(utm,3857,always_xy=True); s.loaded=set(); s.load('0-0-0-0')
    def load(s,k): s.h.update(s.e.ss.get(f'{s.e.u}/ept-hierarchy/{k}.json',timeout=60).json()); s.loaded.add(k)
    def nodes(s,bb,maxd):
        out=[];fr=[(0,0,0,0)]
        while fr:
            nx=[]
            for t in fr:
                k='-'.join(map(str,t)); c=s.h.get(k)
                if c is None: continue
                if c==-1 and k not in s.loaded: s.load(k); c=s.h.get(k,0)
                x0,y0,x1,y1=s.e.box(t)
                if x0>bb[2] or x1<bb[0] or y0>bb[3] or y1<bb[1]: continue
                if c>0: out.append(k)
                if t[0]<maxd: nx+=[(t[0]+1,2*t[1]+a,2*t[2]+b,2*t[3]+c_) for a in(0,1) for b in(0,1) for c_ in(0,1)]
            fr=nx
        return out
    def xy(s,k,X,Y):
        t=tuple(map(int,k.split('-')))
        if t[0]<8 or not len(X): return s.F.transform(X,Y)
        b=s.e.box(t); cx=np.array([b[0],b[2],b[0],b[2]]);cy=np.array([b[1],b[1],b[3],b[3]]); U=np.c_[s.F.transform(cx,cy)]; A=np.linalg.lstsq(np.c_[cx-b[0],cy-b[1],np.ones(4)],U-U[0],rcond=None)[0]
        dx,dy=X-b[0],Y-b[1]; return dx*A[0,0]+dy*A[1,0]+A[2,0]+U[0,0],dx*A[0,1]+dy*A[1,1]+A[2,1]+U[0,1]
    def get(s,k):
        if k in s.c: s.c.move_to_end(k); return s.c[k]
        p=s.e.read(k); g=np.asarray(p.gps_time); c=np.asarray(p.classification); f=~np.isin(c,(7,18))
        if len(g) and g.max()>1e6: f&=g<s.cut          # drop every pulse on or after ignition day
        x,y=s.xy(k,np.asarray(p.x)[f],np.asarray(p.y)[f]); r=(x,y,np.asarray(p.z)[f].astype('f4'),c[f]==2,np.asarray(p.number_of_returns)[f]>1,np.asarray(p.return_number)[f]==1)
        s.c[k]=r
        while len(s.c)>int(os.environ.get('LRU',110)): s.c.popitem(last=False)
        return r
    def window(s,x0,y0,x1,y1,ex):
        X,Y=s.I.transform([x0,x1,x0,x1],[y0,y0,y1,y1]); bb=min(X),min(Y),max(X),max(Y); k=(bb[2]-bb[0])/(x1-x0)
        top=int(np.ceil(np.log2(s.e.w/s.span/(SP*k)))); maxd=min(top,getattr(s,'md',99)); ks=s.nodes(bb,maxd); P=[q for q in ex.map(s.get,ks)]
        if not hasattr(s,'md'):       # first windows: learn the shallowest octree level that already gives the target density
            c={}
            for q,z in zip(ks,P): d=int(q.split('-')[0]); c[d]=c.get(d,0)+int(((z[0]>=x0)&(z[0]<x1)&(z[1]>=y0)&(z[1]<y1)).sum())
            area=(x1-x0)*(y1-y0); r=0; need=top
            for d in sorted(c):
                r+=c[d]
                if r/area>=5.5: need=d; break
            if r/area>2: s.learn=getattr(s,'learn',[])+[need]
            if len(getattr(s,'learn',[]))>=4: s.md=int(np.ceil(np.median(s.learn))); print(s.e.u.split('/')[-1],'level',s.md,'of',top,flush=True)
        P=[q for q in P if len(q[0])]
        if not P: return None
        A=[np.concatenate(z) for z in zip(*P)]; m=(A[0]>=x0)&(A[0]<x1)&(A[1]>=y0)&(A[1]<y1); return [a[m] for a in A]
def fill(a,ok): return a[tuple(nd.distance_transform_edt(~ok,return_distances=False,return_indices=True))]
u=lambda a,n:nd.uniform_filter(a.astype('f4'),n)
def layers(P,x0,y0,W,H,zs=1.):
    n=len(P[0]); lim=int(THIN*W*H*R*R)
    if n>lim: q=np.random.default_rng(0).random(n)<lim/n; P=[a[q] for a in P]   # same density for every survey
    x,y,z,g,mu,fr=P; ix=((y-y0)/R).astype(int)*W+((x-x0)/R).astype(int); z=z*zs
    top=np.full(W*H,-9e3,'f4'); np.maximum.at(top,ix[fr],z[fr]); top=top.reshape(H,W); hit=top>-8e3
    nf=np.bincount(ix[fr],minlength=W*H).reshape(H,W); nm=np.bincount(ix[fr&mu],minlength=W*H).reshape(H,W)
    k=4; h2,w2=-(-H//k),-(-W//k); gi=((y-y0)/(R*k)).astype(int)*w2+((x-x0)/(R*k)).astype(int); gm=np.full(w2*h2,9e3,'f4'); np.minimum.at(gm,gi[g],z[g]); gm=gm.reshape(h2,w2)
    if hit.mean()<.12 or (gm<8e3).mean()<.05: return None
    near=nd.binary_dilation(hit,iterations=3); gs=nd.gaussian_filter(fill(gm,gm<8e3),1.2)
    gr=nd.map_coordinates(gs,np.mgrid[0:H,0:W].astype('f4')/k-.375,order=1,mode='nearest'); hf=fill(np.where(hit,top-gr,0),hit); hf[~near]=0
    multi=u(nm,5)/np.maximum(u(nf,5),1e-3); lap=u(np.abs(nd.laplace(nd.median_filter(hf,3))),5)
    b=(hf>2.2)&(hf<25)&(multi<.25)&(lap<.9); b=nd.binary_closing(nd.binary_opening(b,iterations=3),iterations=1); L,n=nd.label(b); ar=np.bincount(L.ravel(),minlength=n+1)*R*R; ok=ar>=30; ok[0]=False; L=np.where(ok[L],L,0)
    if L.any():
        dd,(ii,jj)=nd.distance_transform_edt(L==0,return_indices=True); med=nd.median_filter(hf,5); L=np.where((L>0)|((dd<=4)&(hf>2)&(np.abs(hf-med[ii,jj])<3.5)),L[ii,jj],0)
    b=L>0; far=~nd.binary_dilation(b,iterations=3)&near; veg=(hf>2)&far&(multi>=.12); shr=(hf>.5)&(hf<=2)&far
    return dict(hf=hf,gr=gr,near=near,L=L,b=b,veg=veg,shr=shr,dens=nf.mean()/R/R)
def ring(X,D,a,b,cov): q=(D>a)&(D<=b)&cov; return X[q].mean() if q.sum()>20 else np.nan
def pair(Y,pts):
    """Match home records to roofs: a point on a roof takes it; otherwise nearest unclaimed roof >=45 m2 within 20 m."""
    L=Y['L']; ar=np.bincount(L.ravel())*R*R; w=int(20/R); C=[]
    for i,(cx,cy) in enumerate(pts):
        r0,c0=max(cy-w,0),max(cx-w,0); S=L[r0:cy+w+1,c0:cx+w+1]; yy,xx=np.nonzero(S); q=np.hypot(yy+r0-cy,xx+c0-cx)*R; l=S[yy,xx]
        for k in np.unique(l):
            m=q[l==k].min()
            if m<=20 and (ar[k]>=45 or m<=.5): C.append((m,i,k))
    got={};used=set()
    for m,i,k in sorted(C):
        if i in got or (k in used and m>.5): continue
        got[i]=(k,m); used.add(k)
    return got
def feats(Y,l,sn):
    L,b=Y['L'],Y['b']; H,W=L.shape
    me=L==l; ys,xs=np.nonzero(me); p=int(61/R); A=(slice(max(ys.min()-p,0),ys.max()+p),slice(max(xs.min()-p,0),xs.max()+p)); me=me[A]; D=nd.distance_transform_edt(~me)*R; LL=L[A]; ot=(LL>0)&~me; cov=Y['near'][A]; hf=Y['hf'][A]; gr=Y['gr'][A]
    ids=np.unique(LL[ot]); dm=np.sort(nd.minimum(D,LL,ids)) if len(ids) else np.array([]); gy,gx=np.gradient(nd.gaussian_filter(gr,6),R); hh=hf[me]
    return dict(snap=sn,edge=int(ys.min()<4 or xs.min()<4 or ys.max()>H-5 or xs.max()>W-5),bx=xs.mean(),by=ys.mean(),area=me.sum()*R*R,height=np.percentile(hh,90),rough=hh.std(),gap1=min(dm[0],60) if len(dm) else 60,gap2=min(dm[1],60) if len(dm)>1 else 60,n30=int((dm<=30).sum()),n60=int((dm<=60).sum()),
        bld30=ring(ot,D,0,30,cov),bld60=ring(ot,D,30,60,cov),veg10=ring(Y['veg'][A],D,1.5,10,cov),veg30=ring(Y['veg'][A],D,10,30,cov),veg60=ring(Y['veg'][A],D,30,60,cov),shr10=ring(Y['shr'][A],D,1.5,10,cov),shr30=ring(Y['shr'][A],D,10,30,cov),canh=ring(np.where(Y['veg'][A],hf,0),D,1.5,30,cov),
        slope=np.degrees(np.arctan(np.hypot(gx,gy)[me].mean())),relz=gr[me].mean()-gr[(D>0)&(D<=60)].mean(),dens=Y['dens'])
def utm(lon,lat): return 26900+int((lon+180)//6)+1
def tiles(h):
    h['tx']=(h.X//TILE).astype(int);h['ty']=(h.Y//TILE).astype(int); T=list(h.groupby(['tx','ty'])); rng=np.random.default_rng(7)
    # sample whole 1 km blocks until CAP homes, then run in spatial order
    n=0;keep=[];B={}
    for k,g in T: B.setdefault((k[0]//5,k[1]//5),[]).append((k,g))
    ks=list(B); rng.shuffle(ks)
    for bk in map(tuple,ks):
        if (n>=CAP or len(keep)>=300) and h.fire.iloc[0]!='Marshall': break
        keep+=B[bk]; n+=sum(len(g) for _,g in B[bk])
    return sorted(keep,key=lambda t:(t[0][0]//5,t[0][1]//5,t[0]))
def run(fire,limit=None,dbg=None):
    h=homes(); h=h[h.fire==fire].reset_index(drop=True); ep=utm(h.lon.median(),h.lat.median()); h['X'],h['Y']=Transformer.from_crs(4326,ep,always_xy=True).transform(h.lon.values,h.lat.values)
    S=[Src(n,h.start.iloc[0].to_pydatetime(),ep) for n in SURV[fire]]; out=[]; t0=time.time(); T=tiles(h); T=T[:limit] if limit else T
    with ThreadPoolExecutor(int(os.environ.get('TH',14))) as ex:
        for i,((tx,ty),g) in enumerate(T):
            x0,y0=np.floor(g.X.min()-M),np.floor(g.Y.min()-M); W=int((np.ceil(g.X.max()+M)-x0)/R);H=int((np.ceil(g.Y.max()+M)-y0)/R); Y=None
            for si,s in enumerate(S):
                try: P=s.window(x0,y0,x0+W*R,y0+H*R,ex)
                except Exception as e: print(fire,'tile error',repr(e)[:120],flush=True); P=None
                if P is None or len(P[0])<200: continue
                Y=layers(P,x0,y0,W,H,ZS.get(SURV[fire][si],1.))
                if Y: break
            got=pair(Y,[(int((a-x0)/R),int((c-y0)/R)) for a,c in zip(g.X,g.Y)]) if Y else {}
            for j,r in enumerate(g.itertuples()):
                o=dict(id=r.id,fire=fire,y=r.y,lon=r.lon,lat=r.lat,X=r.X,Y=r.Y,yb=r.yb,mobile=r.mobile,multi=r.multi,survey=SURV[fire][si] if Y else None)
                if Y:
                    f=feats(Y,*got[j]) if j in got else dict(snap=99.); f['bx']=x0+f['bx']*R if 'bx' in f else np.nan; f['by']=y0+f['by']*R if 'by' in f else np.nan; o.update(f)
                out.append(o)
            if dbg is not None and Y: dbg.append((Y,x0,y0,g))
    F=pd.DataFrame(out)
    if limit is None: os.makedirs('data/feat',exist_ok=True); F.to_parquet(f'data/feat/{fire}.parquet')
    F=F.reindex(columns=list(dict.fromkeys([*F.columns,'snap','height','area','gap1','veg10','dens']))); ok=F.snap<=15; print(f'{fire}: {len(F)} homes, {len(T)} tiles, lidar {F.survey.notna().mean():.2f}, building found {ok.mean():.2f}, height {F[ok].height.median():.1f}, area {F[ok].area.median():.0f}, gap {F[ok].gap1.median():.1f}, veg10 {F[ok].veg10.median():.2f}, dens {F[ok].dens.median():.1f}, burned {F.y.mean():.2f}, {time.time()-t0:.0f}s',flush=True); return F
ZS={f'USGS_LPC_CA_Sonoma_{a}_2013_LAS_2017':.3048 for a in ('A2','A3','A4')}
if __name__=='__main__':
    for f in (sys.argv[1:] or SURV): 
        if not os.path.exists(f'data/feat/{f}.parquet'): run(f)
