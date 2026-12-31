"""All headline numbers. Reads data/feat/*.parquet, writes out/results.json.
No field coded by an inspector after the fire enters any model. Year built comes from assessor parcels."""
import sys,glob,json,itertools,math,warnings; sys.path.insert(0,'src'); warnings.filterwarnings('ignore')
import numpy as np,pandas as pd; from scipy.spatial import cKDTree; from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingClassifier as HGB; from sklearn.linear_model import LogisticRegression; from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.model_selection import StratifiedKFold,GroupKFold; from sklearn.metrics import roc_auc_score as auc,log_loss
import fires,pipe
Q='--quick' in sys.argv; NB=60 if Q else 1000; rng=np.random.default_rng(0); R={}
F=pd.concat([pd.read_parquet(f) for f in glob.glob('data/feat/*.parquet')],ignore_index=True); F=F[(F.fire!='Marshall')|F.id.str.startswith('M')]; R['sampled']=len(F)
sel=F[F.survey.notna()].assign(ok=lambda d:d.snap<=20).groupby(['fire','y']).ok.mean().unstack(); R['found_by_outcome']={'survived':round(float(sel[0].mean()),3),'lost':round(float(sel[1].mean()),3)}
F=F[(F.snap<=20)&F.area.between(35,2500)].drop_duplicates(['fire','X','Y']).reset_index(drop=True); g=F.groupby('fire').y.agg(['sum','size']); F=F[F.fire.isin(g[(g['sum']>=20)&(g['size']-g['sum']>=20)].index)].reset_index(drop=True)
HOUSE=['yb','area','height','rough'];YARD=['veg10','veg30','shr10','shr30','canh'];SPACE=['gap1','gap2','n30','n60','bld30','bld60'];TERR=['slope','relz','veg60']; ALL=HOUSE+YARD+SPACE+TERR
# fate of the neighbours, from the full inventory of residences (hindsight only, never a predictor of risk)
A=fires.homes(); F['nb']=np.nan;F['nn']=0
for f,i in F.groupby('fire').groups.items():
    a=A[A.fire==f]; ep=pipe.utm(a.lon.median(),a.lat.median()); xy=np.c_[Transformer.from_crs(4326,ep,always_xy=True).transform(a.lon.values,a.lat.values)]; t=cKDTree(xy); q=F.loc[i,['X','Y']].values; y=a.y.values
    for j,k,p in zip(i,t.query_ball_point(q,100),q):
        k=np.array(k); k=k[np.hypot(*(xy[k]-p).T)>8]
        if len(k): F.loc[j,'nb']=(y[k].sum()+.0)/len(k);F.loc[j,'nn']=len(k)
F['blk']=F.fire+'_'+(F.X//500).astype(int).astype(str)+'_'+(F.Y//500).astype(int).astype(str); y=F.y.values; fire=F.fire.values; fs=sorted(F.fire.unique()); R['homes']=len(F);R['fires']=len(fs);R['lost']=int(y.sum()); print(len(F),'homes',len(fs),'fires',y.mean().round(3))
hgb=lambda:HGB(max_depth=4,learning_rate=.06,max_iter=180,min_samples_leaf=40,l2_regularization=2,random_state=0)
lr=lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
def oof(cols,mk,sp,X=None,w=None):
    X=F[cols] if X is None else X; p=np.zeros(len(F))
    for a,b in sp: 
        m=mk(); p[b]=m.fit(X.iloc[a],y[a]).predict_proba(X.iloc[b])[:,1]
    return p
rnd=list(StratifiedKFold(5,shuffle=True,random_state=0).split(F,y)); blk=list(GroupKFold(8).split(F,y,F.blk)); lofo=[(np.where(fire!=f)[0],np.where(fire==f)[0]) for f in fs]
fi={f:np.where(fire==f)[0] for f in fs}
def within(p): return {f:auc(y[i],p[i]) for f,i in fi.items()}
def ci(p):
    v=[]
    for _ in range(NB):
        s=[]
        for f in rng.choice(fs,len(fs)): i=rng.choice(fi[f],len(fi[f])); s.append(auc(y[i],p[i]) if 0<y[i].sum()<len(i) else .5)
        v.append(np.mean(s))
    return [round(float(x),3) for x in np.percentile(v,[2.5,97.5])]
M={}
sets={'All lidar + year built, trees':(ALL,hgb),'All lidar + year built, logistic':(ALL,lr),'Lidar only, trees':([c for c in ALL if c!='yb'],hgb),'Spacing only':(SPACE,hgb),'Yard only':(YARD,hgb),'House only':(HOUSE,hgb),'Terrain only':(TERR,hgb),'Nearest gap alone':(['gap1'],lr),'Coordinates only':(['lon','lat'],hgb)}
P={}
for n,(c,mk) in sets.items():
    r=oof(c,mk,rnd); b=oof(c,mk,blk); l=oof(c,mk,lofo); P[n]=l; w=within(l); M[n]=dict(random=round(auc(y,r),3),random_within=round(np.mean(list(within(r).values())),3),block_within=round(np.mean(list(within(b).values())),3),fire=round(np.mean(list(w.values())),3),ci=ci(l),by={k:round(v,3) for k,v in w.items()}); print(n,{k:v for k,v in M[n].items() if k!='by'},flush=True)
# add the flattering kitchen sink: features + coordinates + random split
r=oof(ALL+['lon','lat'],hgb,rnd); M['All + coordinates']=dict(random=round(auc(y,r),3)); print('all+coords random',M['All + coordinates']); R['models']=M
nbm=F.nb.notna(); R['neighbour_rule']={'within':round(np.mean([auc(y[i][nbm.values[i]],F.nb.values[i][nbm.values[i]]) for i in fi.values()]),3),'pooled':round(auc(y[nbm],F.nb[nbm]),3),'coverage':round(nbm.mean(),3)}; print('neighbour fate',R['neighbour_rule'])
# leak checks: do missing year, survey density or roof-match distance carry the outcome?
R['leak_checks']={c:round(float(np.mean([auc(y[i],v[i]) for i in fi.values()])),3) for c,v in {'year missing':F.yb.isna().astype(int).values,'survey density':F.dens.values,'match distance':F.snap.values}.items()}; print(R['leak_checks'])
# Shapley split of explained log loss, blocks held out
D=pd.get_dummies(F.fire).astype(float); G={'Which fire':D,'The house':F[HOUSE],'The yard':F[YARD],'Spacing & terrain':F[SPACE+TERR],"Neighbors' fate":F[['nb','nn']]}
nm=list(G); base=log_loss(y,np.full(len(y),y.mean())); val={():0.}; LL={}
for k in range(1,len(nm)+1):
    for s in itertools.combinations(nm,k): p=np.clip(oof(None,hgb,blk,X=pd.concat([G[q] for q in s],axis=1)),.005,.995); L=-(y*np.log(p)+(1-y)*np.log(1-p)); LL[s]=L; val[s]=1-L.mean()/base
def shap(v): 
    n=len(nm); return {q:sum(math.factorial(len(s))*math.factorial(n-len(s)-1)/math.factorial(n)*(v[tuple(x for x in nm if x in s or x==q)]-v[tuple(s)]) for k in range(n) for s in itertools.combinations([x for x in nm if x!=q],k)) for q in nm}
S=shap(val); tot=val[tuple(nm)]; bs=[]; ub=F.blk.unique(); bi={b:i for b,i in F.groupby('blk').indices.items()}
for _ in range(NB//4):
    i=np.concatenate([bi[b] for b in rng.choice(ub,len(ub))]); yy=y[i].mean(); b0=-(y[i]*np.log(yy)+(1-y[i])*np.log(1-yy)).mean(); s=shap({(): 0.,**{k:1-L[i].mean()/b0 for k,L in LL.items()}}); bs.append([s[q] for q in nm])
bs=np.array(bs); R['shapley']=dict(total=round(tot,3),parts={q:dict(v=round(S[q],3),ci=[round(x,3) for x in np.percentile(bs[:,j],[2.5,97.5])],alone=round(val[(q,)],3),last=round(tot-val[tuple(x for x in nm if x!=q)],3)) for j,q in enumerate(nm)}); print(json.dumps(R['shapley'],indent=0))
# within-block effects: compare homes in the same 500 m block (block means removed), percentage points, block bootstrap
E=F.copy(); E['new']=np.where(E.yb.isna(),np.nan,(E.yb>=2008).astype(float)); E['trees']=E.veg10*10; E['shrubs']=E.shr10*10; E['gapm']=np.minimum(E.gap1,30)/3.048; E['larea']=np.log2(E.area); E['sl']=E.slope/5
def eff(cols,lab):
    d=E.dropna(subset=cols); k=d.groupby('blk').y.agg(['sum','size']); d=d[d.blk.isin(k[(k['sum']>0)&(k['sum']<k['size'])].index)]; Z=d[['y',*cols]].astype(float); Z=(Z-Z.groupby(d.blk.values).transform('mean')).values; b=pd.factorize(d.blk)[0]; nb=b.max()+1
    XX=np.zeros((nb,len(cols),len(cols)));XY=np.zeros((nb,len(cols))); np.add.at(XX,b,Z[:,1:,None]*Z[:,None,1:]); np.add.at(XY,b,Z[:,1:]*Z[:,:1]); f=lambda w:np.linalg.solve((XX*w[:,None,None]).sum(0),(XY*w[:,None]).sum(0)); e=f(np.ones(nb)); v=np.array([f(np.bincount(rng.integers(0,nb,nb),minlength=nb).astype(float)) for _ in range(NB)]); lo,hi=np.percentile(v,[2.5,97.5],axis=0)
    return {l:dict(pp=round(100*x,1),ci=[round(100*p,1),round(100*q,1)],n=len(d),blocks=int(nb),fires=int(d.fire.nunique())) for l,x,p,q in zip(lab,e,lo,hi)}
X5=['trees','shrubs','gapm','larea','sl']; L5=['10 points more tree cover within 33 ft','10 points more shrub cover within 33 ft','10 ft more space to the nearest building','Twice the roof area','5 degrees steeper']
R['effects']=eff(X5,L5); R['effects_yb']=eff(['new',*X5],['Built 2008 or later',*L5]); print(json.dumps(R['effects'],indent=0)); print(json.dumps(R['effects_yb']['Built 2008 or later']))
# calibration of the honest model
p=P['All lidar + year built, trees']; q=pd.qcut(p,10,labels=False,duplicates='drop'); R['calib']=[dict(p=round(float(p[q==k].mean()),3),o=round(float(y[q==k].mean()),3),n=int((q==k).sum())) for k in np.unique(q)]; R['brier']=dict(model=round(float(((p-y)**2).mean()),3),average=round(float(y.mean()*(1-y.mean())),3))
R['table']=[dict(fire=f,n=len(i),lost=round(float(y[i].mean()),3),auc=round(auc(y[i],p[i]),3),lo=0,hi=0,start=str(pd.Timestamp(A[A.fire==f].start.iloc[0]).date()),survey=F.survey.values[i[0]],lat=round(float(np.median(F.lat.values[i])),2),lon=round(float(np.median(F.lon.values[i])),2)) for f,i in fi.items()]
for t in R['table']:
    i=fi[t['fire']]; bk=pd.Series(i).groupby(F.blk.values[i]).apply(np.array).to_dict(); ks=list(bk); v=[]
    for _ in range(NB//2):
        j=np.concatenate([bk[ks[z]] for z in rng.integers(0,len(ks),len(ks))]); 
        if 0<y[j].sum()<len(j): v.append(auc(y[j],p[j]))
    t['lo'],t['hi']=[round(float(x),3) for x in np.percentile(v,[2.5,97.5])]
print(pd.DataFrame(R['table']).to_string()); F.to_parquet('data/model_table.parquet'); json.dump(R,open('out/results_quick.json' if Q else 'out/results.json','w'),indent=1)
