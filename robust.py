"""Try to break the headline. Recomputes the house/yard/spacing/fire/block split under less favourable choices."""
import sys,json,math,itertools,warnings; sys.path.insert(0,'src'); warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,fires,pipe; from scipy.spatial import cKDTree; from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingClassifier as HGB; from sklearn.model_selection import GroupKFold; from sklearn.metrics import log_loss
F=pd.read_parquet('data/model_table.parquet'); A=fires.homes(); HOUSE=['yb','area','height','rough'];YARD=['veg10','veg30','shr10','shr30','canh'];ST=['gap1','gap2','n30','n60','bld30','bld60','slope','relz','veg60']
C=['ROOFCONSTRUCTION','EAVES','VENTSCREEN','EXTERIORSIDING','WINDOWPANE','DECKPORCHONGRADE','DECKPORCHELEVATED','PATIOCOVERCARPORT','FENCEATTACHEDTOSTRUCTURE']
d=pd.read_parquet('data/dins.parquet'); d['id']=d.OBJECTID.astype(str); F=F.merge(d[['id',*C]],on='id',how='left')
for c in C: F[c+'_b']=F[c].fillna('').str.strip().isin(['','Unknown']).astype(int)
FL=[c+'_b' for c in C]; F['complete']=F[FL].sum(axis=1)==0
for c in C: F[c]=F[c].fillna('').str.strip().astype('category').cat.codes
def nbr(lo,hi,name):
    F[name]=np.nan;F[name+'n']=0
    for f,i in F.groupby('fire').groups.items():
        a=A[A.fire==f]; T=Transformer.from_crs(4326,pipe.utm(a.lon.median(),a.lat.median()),always_xy=True); xy=np.c_[T.transform(a.lon.values,a.lat.values)]; t=cKDTree(xy); q=F.loc[i,['X','Y']].values; y=a.y.values
        for j,k,p in zip(i,t.query_ball_point(q,hi),q):
            k=np.array(k); k=k[np.hypot(*(xy[k]-p).T)>lo]
            if len(k): F.loc[j,name]=y[k].mean();F.loc[j,name+'n']=len(k)
nbr(30,100,'ring');nbr(100,250,'far')
def split(D,G,seed=0):
    D=D.reset_index(drop=True); y=D.y.values; sp=list(GroupKFold(8).split(D,y,D.blk)); base=log_loss(y,np.full(len(y),y.mean())); nm=list(G); X={k:(pd.get_dummies(D.fire).astype(float) if v=='fire' else D[v]) for k,v in G.items()}; val={():0.}; n=len(nm)
    for k in range(1,n+1):
        for s in itertools.combinations(nm,k):
            Z=pd.concat([X[q] for q in s],axis=1); p=np.zeros(len(y))
            for a,b in sp: p[b]=HGB(max_depth=4,learning_rate=.06,max_iter=180,min_samples_leaf=40,l2_regularization=2,random_state=seed).fit(Z.iloc[a],y[a]).predict_proba(Z.iloc[b])[:,1]
            val[s]=1-log_loss(y,np.clip(p,.005,.995))/base
    S={q:sum(math.factorial(len(s))*math.factorial(n-len(s)-1)/math.factorial(n)*(val[tuple(x for x in nm if x in s or x==q)]-val[tuple(s)]) for k in range(n) for s in itertools.combinations([x for x in nm if x!=q],k)) for q in nm}; tot=sum(S.values())
    return dict(total=round(tot,3),n=len(D),share={k:round(100*v/tot,1) for k,v in S.items()})
base=dict(house=HOUSE,yard=YARD,spacing=ST,fire='fire'); R={}
def go(name,D,G): R[name]=split(D,G); print(name,R[name],flush=True)
w=F.loc[np.concatenate([g.sample(min(len(g),300),random_state=0).index for _,g in F.groupby('fire')])]; CA=F[F.fire!='Marshall']; K=CA[CA.complete]; k=K.groupby('fire').y.agg(['sum','size']); K=K[K.fire.isin(k[(k['sum']>=15)&(k['size']-k['sum']>=15)].index)]; print('complete forms',len(K),'lost share',K.y.mean().round(3),'fires',K.fire.nunique())
T=dict(a=lambda:go('neighbours 30-100 m only',F,dict(base,block=['ring','ringn'])),b=lambda:go('neighbours 100-250 m only',F,dict(base,block=['far','farn'])),
 c=lambda:go('house also gets every inspector field',CA,dict(base,house=HOUSE+C,block=['nb','nn'])),d=lambda:go('house gets only which boxes were blank or unknown',CA,dict(base,house=HOUSE+FL,block=['nb','nn'])),
 e=lambda:go('complete forms only, house without inspector fields',K,dict(base,block=['nb','nn'])),f=lambda:go('complete forms only, house with every inspector field',K,dict(base,house=HOUSE+C,block=['nb','nn'])),
 g=lambda:go('at most 300 homes per fire',w,dict(base,block=['nb','nn'])),h=lambda:go('without the Los Angeles fires',F[~F.fire.isin(['Eaton','Palisades'])],dict(base,block=['nb','nn'])))
import os; R=json.load(open('out/robust.json')) if os.path.exists('out/robust.json') else {}
for k_ in (sys.argv[1] if len(sys.argv)>1 else 'abcdefgh'): T[k_]()
json.dump(R,open('out/robust.json','w'),indent=1)
