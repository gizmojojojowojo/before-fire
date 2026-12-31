"""How much can the inspection form alone 'predict', using nothing but which boxes were left blank or Unknown?
Leave-one-fire-out vs random split, on fires that recorded survivors."""
import sys; sys.path.insert(0,'src'); import pandas as pd,numpy as np,json
from sklearn.ensemble import HistGradientBoostingClassifier as HGB; from sklearn.model_selection import StratifiedKFold; from sklearn.metrics import roc_auc_score
from fires import homes
h=homes(True); h=h[h.fire!='Marshall']; g=h.groupby('fire').y.agg(['sum','size']); ok=g[(g['sum']>=60)&(g['size']-g['sum']>=60)].index; h=h[h.fire.isin(ok)]
d=pd.read_parquet('data/dins.parquet'); d['id']=d.OBJECTID.astype(str); C=['ROOFCONSTRUCTION','EAVES','VENTSCREEN','EXTERIORSIDING','WINDOWPANE','DECKPORCHONGRADE','DECKPORCHELEVATED','PATIOCOVERCARPORT','FENCEATTACHEDTOSTRUCTURE']
h=h.merge(d[['id',*C]],on='id'); y=h.y.values; f=h.fire.values
A=h[C].fillna('').apply(lambda s:s.str.strip().astype('category').cat.codes); Bk=h[C].fillna('').apply(lambda s:s.str.strip().isin(['','Unknown']).astype(int))
mk=lambda:HGB(max_depth=4,learning_rate=.08,max_iter=150,random_state=0)
def rnd(X): 
    p=np.zeros(len(y)); 
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y): p[b]=mk().fit(X.iloc[a],y[a]).predict_proba(X.iloc[b])[:,1]
    return p
def lofo(X):
    p=np.zeros(len(y))
    for u in np.unique(f): b=f==u; p[b]=mk().fit(X[~b],y[~b]).predict_proba(X[b])[:,1]
    return p
wf=lambda p:float(np.mean([roc_auc_score(y[f==u],p[f==u]) for u in np.unique(f)]))
R={}
for n,X in (('form answers',A),('only which boxes were blank or unknown',Bk)):
    a,b=rnd(X),lofo(X); R[n]=dict(random=round(roc_auc_score(y,a),3),lofo_within=round(wf(b),3),lofo_pooled=round(roc_auc_score(y,b),3)); print(n,R[n])
h['b']=0
lab=dict(zip(C,['Roof','Eaves','Vents','Siding','Windows','Ground-level deck','Raised deck','Patio cover','Attached fence'])); W=[]
for c in C:
    u=Bk[c].values; s=[(u[(f==q)&(y==1)].mean(),u[(f==q)&(y==0)].mean()) for q in np.unique(f)]; W.append(dict(field=lab[c],lost=round(float(np.mean([a for a,_ in s])),3),survived=round(float(np.mean([b for _,b in s])),3)))
print(pd.DataFrame(W)); R['fields']=W
print(len(h),'homes',len(ok),'fires'); json.dump(dict(R,n=len(h),fires=len(ok)),open('out/leak.json','w'))
