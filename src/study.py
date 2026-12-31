"""Study population: every address within 150 m of a destroyed home; labels from the county list."""
import pandas as pd,geopandas as gpd,re,pdfplumber,numpy as np
from scipy.spatial import cKDTree
d=pd.read_parquet('data/damage.parquet'); a=gpd.read_parquet('data/addr.parquet')
a['key']=a.key.str.replace(r'\bSAINT\b','ST',regex=True); d['key']=d.key.str.replace(r'\bSAINT\b','ST',regex=True)
ks=set(a.key)
ORD={'1ST':'S','2ND':'S','3RD':'S','4TH':'S'}
def fix(k):
    k=re.sub(r' (SUPERIOR|UNINCORPORATED)$','',k); k=re.sub(r' AV$',' AVE',k); k=k.replace('CAYOUGA','CAYAUGA'); k=re.sub(r'(3RD)$',r'\1 AVE',k)
    if k in ks: return k
    k2=re.sub(r' \d+$','',k)
    if k2 in ks: return k2
    n,r=k.split(' ',1); r2=re.sub(r'^(N|S|E|W) ','',r)
    c=[x for x in (f'{n} {r2}',*(f'{n} {p} {r2}' for p in 'NSEW')) if x in ks]
    return c[0] if len(c)==1 else None
d['akey']=d.key.map(fix); print('matched',d.akey.notna().sum(),'of',len(d),d.groupby('status').akey.apply(lambda s:s.notna().mean()).round(3).to_dict()); print('still missing',d[d.akey.isna()].key.tolist()[:50])
com=[]
with pdfplumber.open('data/damage_residential.pdf') as p:
    on=False
    for pg in p.pages:
        for l in (pg.extract_text() or '').split('\n'):
            if l.startswith('Commercial'): on=True
            if on: com.append(l)
print('commercial lines',len(com))
ctext=' | '.join(com).upper()
sev=d.dropna(subset='akey').assign(s=lambda x:(x.status=='Destroyed')*1+1).groupby('akey').s.max()
a=a.drop_duplicates('key').copy(); a['label']=a.key.map(sev).fillna(0).astype(int)
xy=np.c_[a.geometry.x,a.geometry.y]; D=xy[a.label==2]; a['d_destroyed']=cKDTree(D).query(xy)[0]
s=a[a.d_destroyed<=150].copy(); print('study addresses',len(s),s.label.value_counts().to_dict(),s.total_bounds.round())
s.to_parquet('data/study.parquet'); open('data/commercial.txt','w').write('\n'.join(com))
