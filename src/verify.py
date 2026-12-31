"""Independent checks: different code paths and models from the ones that produced the page."""
import sys; sys.path.insert(0,'src'); import numpy as np,pandas as pd,datetime,json,warnings; warnings.filterwarnings('ignore')
import pipe,fires; from pyproj import Transformer; from sklearn.ensemble import RandomForestClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as auc
R=json.load(open('out/results.json')); F=pd.read_parquet('data/model_table.parquet')
if '--dates' not in sys.argv: F0=F; F=F.iloc[:0]
print('1. newest pulse kept, sampled at 6 homes per fire and survey (run with --dates)')
D=lambda v:(datetime.datetime(1980,1,6)+datetime.timedelta(seconds=float(v)+1e9)).date(); bad=0
for (f,s),g in F.groupby(['fire','survey']):
    st=fires.homes().query('fire==@f').start.iloc[0]; ep=pipe.utm(g.lon.median(),g.lat.median()); S=pipe.Src(s,st.to_pydatetime(),ep); mx=[];mn=[];raw=[]
    for r in g.sample(min(6,len(g)),random_state=2).itertuples():
        x,y=Transformer.from_crs(4326,ep,always_xy=True).transform(r.lon,r.lat); X,Y=S.I.transform([x-5,x+5],[y-5,y+5]); k=S.nodes((X[0],Y[0],X[1],Y[1]),10)[-1]; t=np.asarray(S.e.read(k).gps_time); raw.append(t.max()); t=t[t<S.cut]; mx+=[t.max()] if len(t) else []; mn+=[t.min()] if len(t) else []
    ok=min(raw)>1e6 and D(max(mx))<st.date(); bad+=not ok; print(f'   {f:22s}{s[:44]:46s}{D(min(mn))} to {D(max(mx))}  fire {st.date()}',"ok" if ok else "CHECK")
print('   problems:',bad if '--dates' in sys.argv else 'not checked')
if '--dates' not in sys.argv: F=F0
A=['yb','area','height','rough','veg10','veg30','shr10','shr30','canh','gap1','gap2','n30','n60','bld30','bld60','slope','relz','veg60']; X=F[A].fillna(F[A].median()); y=F.y.values; w=[];c=[];nb=[]
for f in F.fire.unique():
    m=(F.fire==f).values; w.append(auc(y[m],RandomForestClassifier(300,min_samples_leaf=15,n_jobs=2,random_state=1).fit(X[~m],y[~m]).predict_proba(X[m])[:,1])); q=m&F.nb.notna().values; nb.append(auc(y[q],F.nb[q]))
print('2. random forest on unseen fires, mean within-fire AUC %.3f (page: trees %.3f, logistic %.3f)'%(np.mean(w),R['models']['All lidar + year built, trees']['fire'],R['models']['All lidar + year built, logistic']['fire'])); print('   neighbours alone %.3f'%np.mean(nb))
h=fires.homes(True); d=pd.read_parquet('data/dins.parquet'); d['id']=d.OBJECTID.astype(str); C=['ROOFCONSTRUCTION','EAVES','VENTSCREEN','EXTERIORSIDING','WINDOWPANE','DECKPORCHONGRADE','DECKPORCHELEVATED','PATIOCOVERCARPORT','FENCEATTACHEDTOSTRUCTURE']; h=h[h.fire!='Marshall'].merge(d[['id',*C]],on='id'); g=h.groupby('fire').y.agg(['sum','size']); h=h[h.fire.isin(g[(g['sum']>=60)&(g['size']-g['sum']>=60)].index)]; B=h[C].fillna('').apply(lambda s:s.str.strip().str.lower().isin(['','unknown'])).astype(int); B['eaves_not_roof']=B.EAVES*(1-B.ROOFCONSTRUCTION); w=[]
for f in h.fire.unique(): m=(h.fire==f).values; w.append(auc(h.y[m],LogisticRegression(max_iter=1000).fit(B[~m],h.y[~m]).predict_proba(B[m])[:,1]))
print('3. blank boxes only, plain logistic: mean AUC %.3f, fires above 0.7: %d of %d'%(np.mean(w),sum(np.array(w)>.7),len(w)))
m=fires.homes().query("fire=='Marshall'"); print('4. Marshall: lost',int(m.y.sum()),'of',len(m),'study homes; county list 1084 destroyed')
