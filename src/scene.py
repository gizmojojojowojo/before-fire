"""Build a compact labelled point cloud for a neighbourhood. Records: x,y,z,building (u16) cls,h (u8) = 10 bytes.
Every roof gets an index and a kind: 0 home, 1 other building with a record or address, 2 nothing on file, 3 units disagree."""
import sys,json,os,re; sys.path.insert(0,'src'); import pipe,numpy as np,pandas as pd,geopandas as gpd
from concurrent.futures import ThreadPoolExecutor; from pyproj import Transformer
S={'louisville':('Marshall',26913,485878,4424516,1100,800),'altadena':('Eaton',26911,393093,3783235,1000,750),'palisades':('Palisades',26911,357527,3768201,1000,750)}
HOME={'house','semidetached_house','apartments','residential','static_caravan','detached','terrace','bungalow','duplex','townhouse'}
def extras(name,fire,ep,have):
    """Buildings outside the study set. Louisville: every other address, with the county lists deciding the outcome. California: every non-residential inspection."""
    T=Transformer.from_crs(4326,ep,always_xy=True)
    if fire!='Marshall':
        d=pd.read_parquet('data/dins.parquet'); d=d[(d.INCIDENTNAME==fire)&~d.DAMAGE.str.contains('Inaccessible',na=True)&~d.OBJECTID.astype(str).isin(have)]; X,Y=T.transform(d.lon.values,d.lat.values)
        ty=np.select([d.STRUCTURETYPE.str.contains('School',na=False),d.STRUCTURETYPE.str.contains('Church',na=False),d.STRUCTURECATEGORY.eq('Other Minor Structure'),d.STRUCTURECATEGORY.str.contains('Commercial',na=False)],['School','Church','Garage or outbuilding','Commercial building'],'Other building')
        return pd.DataFrame(dict(id='X'+d.OBJECTID.astype(str),y=d.DAMAGE.str.contains('Destroyed').astype(int).values,lon=d.lon.values,lat=d.lat.values,X=X,Y=Y,kind=1,type=ty))
    a=gpd.read_parquet('data/addr.parquet'); a['key']=a.key.str.replace(r'\bSAINT\b','ST',regex=True); s=gpd.read_parquet('data/study.parquet'); a=a.drop_duplicates('key'); a=a[~a.key.isin(set(s.key))]
    b=gpd.read_parquet('data/bld.parquet')[['class','area','geometry']]; j=gpd.sjoin_nearest(a,b,max_distance=12,how='left').drop_duplicates('key'); c=j['class'].astype(object).where(j['class'].notna(),None); k=np.array([0 if (q in HOME or (q is None and not ar>700)) else 1 for q,ar in zip(c,j.area)])
    ll=j.to_crs(4326).geometry; txt=open('data/commercial.txt').read().upper(); lost=[int(bool(re.search(r'\b'+re.escape(q.split(' ')[0])+r'\b[^\n]*'+re.escape(q.split(' ')[1] if len(q.split(' '))>1 else '~')+r'[^\n]*DESTROYED',txt))) if kk else 0 for q,kk in zip(j.key,k)]
    return pd.DataFrame(dict(id=['A%d'%i for i in range(len(j))],y=lost,lon=ll.x.values,lat=ll.y.values,X=j.geometry.x.values,Y=j.geometry.y.values,kind=k,type=['Home' if not q else 'School' if v=='school' else 'Garage or outbuilding' if v in('garage','garages','shed') else 'Commercial building' if v in('retail','commercial','office') else 'Other building' for q,v in zip(k,c)]))
def build(name):
    fire,ep,X0,Y0,WW,HH=S[name]; M=62; h=pipe.homes(); h=h[h.fire==fire].reset_index(drop=True); T=Transformer.from_crs(4326,ep,always_xy=True); h['X'],h['Y']=T.transform(h.lon.values,h.lat.values); h['kind']=0; h['type']='Home'; h['study']=1
    e=extras(name,fire,ep,set(h.id)); e['study']=0; h=pd.concat([h,e],ignore_index=True)
    x0,y0=X0-M,Y0-M; W,H=int((WW+2*M)/pipe.R),int((HH+2*M)/pipe.R); g=h[(h.X>x0+5)&(h.X<x0+W*.5-5)&(h.Y>y0+5)&(h.Y<y0+H*.5-5)].reset_index(drop=True); start=h.start.dropna().iloc[0].to_pydatetime()
    with ThreadPoolExecutor(8) as ex:
        parts=[]; srcs=[pipe.Src(n,start,ep) for n in pipe.SURV[fire]]
        for i in range(0,W//2,300):
            for j in range(0,H//2,300):
                q=[s.window(x0+i,y0+j,min(x0+i+300,x0+W/2),min(y0+j+300,y0+H/2),ex) for s in (srcs if fire=='Marshall' else srcs[:1])]
                for a in q:
                    if a is None or not len(a[0]): continue
                    k=min(1,8.5*300*300/len(a[0])); w=np.random.default_rng(i+j).random(len(a[0]))<k; parts.append([v[w] for v in a])
                for s in srcs:
                    while len(s.c)>40: s.c.popitem(last=False)
    P=[np.concatenate(z) for z in zip(*parts)]; del parts; [s.c.clear() for s in srcs]; print(name,'points',len(P[0]),'records',len(g),flush=True)
    Y=pipe.layers(P,x0,y0,W,H); got=pipe.pair(Y,[(int((a-x0)*2),int((b-y0)*2)) for a,b in zip(g.X,g.Y)]); R=[]
    for j,r in enumerate(g.itertuples()):
        if j not in got: continue
        o=dict(id=r.id,fire=fire,y=r.y,lon=r.lon,lat=r.lat,X=r.X,Y=r.Y,yb=r.yb,kind=r.kind,type=r.type,study=r.study,lab=int(got[j][0])); 
        if r.kind==0: o.update(pipe.feats(Y,*got[j]))
        R.append(o)
    F=pd.DataFrame(R); L=Y['L']; ids=np.arange(1,L.max()+1); from scipy import ndimage as nd; ar=np.bincount(L.ravel(),minlength=L.max()+1)[1:]/4; cen=np.array(nd.center_of_mass(L>0,L,ids)); al=pd.DataFrame(dict(lab=ids,area_m2=ar,bx=x0+cen[:,1]/2,by=y0+cen[:,0]/2)); al=al[(al.area_m2>=30)&(al.bx>X0)&(al.bx<X0+WW)&(al.by>Y0)&(al.by<Y0+HH)]
    # one drawn building per roof. Home records win over others on the same roof; lost only if every record that counts was lost
    if fire=='Marshall':   # condo units can share one address point that sits between several buildings: give every nearby unmatched roof the same units
        b=gpd.read_parquet('data/bld.parquet')[['class','geometry']]; u=al[~al.lab.isin(F.lab)&al.area_m2.between(100,450)]; uj=gpd.sjoin(gpd.GeoDataFrame(u,geometry=gpd.points_from_xy(u.bx,u.by),crs=ep),b,how='left',predicate='within').drop_duplicates('lab'); sh=g[g.kind==0].copy(); sh['px']=sh.X.round(1);sh['py']=sh.Y.round(1); pts=sh.groupby(['px','py']).size(); pts=pts[pts>=6]
        for r in uj.itertuples():
            if len(pts)==0: break
            ds=[(np.hypot(a-r.bx,b_-r.by),a,b_) for a,b_ in pts.index]; dd,a,b_=min(ds)
            if dd<=50: F=pd.concat([F,sh[(sh.px==a)&(sh.py==b_)][['id','y','lon','lat','X','Y','yb','kind','type','study']].assign(fire=fire,lab=r.lab)],ignore_index=True)
    # kind 3: units on this roof disagree, so the records can't say what happened to it
    F['k0']=F.groupby('lab').kind.transform('min'); A=F[F.kind==F.k0].groupby('lab').agg(share=('y','mean'),units=('y','size'),gone=('y','sum'),kind=('kind','first'),type=('type','first'),study=('study','max')).reset_index(); A['y']=(A.share>=.9).astype(int); A.loc[(A.share>0)&(A.share<.9),'kind']=3; B=al.merge(A,on='lab',how='left'); B[['units','gone']]=B[['units','gone']].fillna(0).astype(int); B['kind']=B.kind.fillna(2).astype(int); B['y']=B.y.fillna(0).astype(int); B['type']=B.type.fillna(''); B=B.sort_values(['kind','lab']).reset_index(drop=True); B['idx']=B.index+1
    lut=np.zeros(L.max()+1,'u2'); lut[1:]=65535; lut[B.lab.astype(int)]=B.idx; F=F.merge(B[['lab','idx']],on='lab',how='left'); F.to_parquet(f'data/scene/{name}.parquet')
    x,y,z,gd,mu,fr=P; m=(x>X0)&(x<X0+WW)&(y>Y0)&(y<Y0+HH); x,y,z=x[m],y[m],z[m]; ix,iy=((x-x0)*2).astype(int),((y-y0)*2).astype(int); ht=z-Y['gr'][iy,ix]; l=L[iy,ix]; ok=(ht>-1.5)&(ht<45); x,y,z,ix,iy,ht,l=[a[ok] for a in (x,y,z,ix,iy,ht,l)]
    roof=(l>0)&(ht>1.6); c=np.where(roof,4,np.where(ht>2,3,np.where(ht>.5,2,1))).astype('u1'); hm=np.where(roof,lut[l],0).astype('u2')
    rng=np.random.default_rng(0); o=rng.permutation(len(x)); keep=np.zeros(len(x),bool)
    for k,(a,b) in {1:(1.9,99),2:(1.5,1.2),3:(1.45,1.5),4:(.7,2.)}.items():
        i=o[c[o]==k]; key=(np.floor(x[i]/a).astype('i8')*400009+np.floor(y[i]/a).astype('i8'))*997+np.floor(z[i]/b).astype('i8'); keep[i[np.unique(key,return_index=True)[1]]]=True
    x,y,z,c,hm,ht=[a[keep] for a in (x,y,z,c,hm,ht)]; zb=np.percentile(z,.05)-1
    rec=np.zeros(len(x),dtype=[('x','<u2'),('y','<u2'),('z','<u2'),('h','<u2'),('c','u1'),('t','u1')]); rec['x']=np.round((x-X0)*50);rec['y']=np.round((y-Y0)*50);rec['z']=np.clip((z-zb)*100,0,65535);rec['h']=hm;rec['c']=c;rec['t']=np.clip(ht*8,0,255)
    rec=rec[rng.permutation(len(rec))]; os.makedirs('data/bin',exist_ok=True); rec.tofile(f'data/bin/{name}.bin'); B['g']=[float(Y['gr'][int((b-y0)*2),int((a-x0)*2)]-zb) for a,b in zip(B.bx,B.by)]; B.to_parquet(f'data/scene/{name}_b.parquet'); json.dump(dict(W=WW,H=HH,n=len(rec),x0=X0,y0=Y0,zmax=float((z-zb).max())),open(f'data/scene/{name}.json','w'))
    h0=B[B.kind==0]; print(name,'kept',len(rec),'| homes',len(h0),'(in study',int(h0.study.sum()),') lost',int(h0.y.sum()),'| other',int((B.kind==1).sum()),'lost',int(B[B.kind==1].y.sum()),B[B.kind==1].type.value_counts().to_dict(),'| unclear',int((B.kind==3).sum()),'| nothing on file',int((B.kind==2).sum()),'of which home-sized',int(((B.kind==2)&B.area_m2.between(80,400)).sum()),flush=True)
if __name__=='__main__':
    for n in (sys.argv[1:] or S): build(n)
