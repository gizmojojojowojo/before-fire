"""Score every home in the three scenes with a model that never saw that fire, and write the page's home files."""
import json,sys,base64; sys.path.insert(0,'src'); import numpy as np,pandas as pd; from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression; from sklearn.impute import SimpleImputer; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
from scipy.spatial import cKDTree
F=pd.read_parquet('data/model_table.parquet'); ALL=['yb','area','height','rough','veg10','veg30','shr10','shr30','canh','gap1','gap2','n30','n60','bld30','bld60','slope','relz','veg60']; ft=3.28084; out={}
for n in ('louisville','altadena','palisades'):
    m=json.load(open(f'data/scene/{n}.json')); B=pd.read_parquet(f'data/scene/{n}_b.parquet').set_index('idx'); S=pd.read_parquet(f'data/scene/{n}.parquet').dropna(subset=['idx']); fire=S.fire.iloc[0]; S=S[(S.kind==0)&S.area.notna()]; T=F[F.fire!=fire]
    M=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=3000)).fit(T[ALL],T.y); S['p']=M.predict_proba(S[ALL].astype(float))[:,1]
    G=S.groupby('idx').agg(p=('p','mean'),gap=('gap1','first'),veg=('veg10','first'),yb=('yb','median')); B=B.join(G); H=B.kind.isin([0,3]); B['rank']=B.p.where(H).rank(pct=True); Z=B[B.kind==0]; tr=cKDTree(Z[['bx','by']].values); ids=Z.index.values
    B['nl']=[(lambda q:np.mean([Z.y.values[k] for k in q]) if q else -1)([k for k in tr.query_ball_point((r.bx,r.by),100) if ids[k]!=r.Index]) for r in B.itertuples()]
    q=B[(B.kind==0)&B.p.notna()]; out[n]=dict(homes=int((B.kind==0).sum()),lost=int(B[B.kind==0].y.sum()),unclear=int((B.kind==3).sum()),other=int((B.kind==1).sum()),blank=int((B.kind==2).sum()),auc=round(roc_auc_score(q.y,q.p),3)); print(n,out[n]); num=lambda v,d=-1:d if v!=v else int(np.floor(v+.5))
    raw=open(f'data/bin/{n}.bin','rb').read()[:9_000_000]; m['n']=len(raw)//10; open(f'docs/data/{n}.points.json','w').write('"'+base64.b64encode(raw).decode()+'"')   # points are in random order, so a prefix is a fair sample
    types=sorted(set(B.type)); json.dump(dict(W=m['W'],H=m['H'],n=m['n'],types=types,homes=[[round(r.bx-m['x0'],1),round(r.by-m['y0'],1),round(r.g,1),int(r.y),num(r.gap*ft),num(100*r.veg),int(round(r.area_m2*ft*ft,-1)),num(100*r.rank),num(100*r.nl) if r.nl>=0 else -1,num(r.yb,0),int(r.kind),types.index(r.type),int(r.units),int(r.gone)] for r in B.itertuples()]),open(f'docs/data/{n}.json','w'),separators=(',',':'))
json.dump(out,open('out/scenes.json','w'))
