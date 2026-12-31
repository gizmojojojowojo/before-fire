import pdfplumber,re,duckdb,geopandas as gpd,pandas as pd,shapely
rows=[];un=[]
with pdfplumber.open('data/damage_residential.pdf') as p:
    com=False
    for pg in p.pages:
        for l in (pg.extract_text() or '').split('\n'):
            if l.startswith('Commercial structures'): com=True
            if l.startswith('Residential structures'): com=False
            if com: continue
            m=re.match(r'^(\d+)(\S*)\s+(.+?)\s+(Destroyed|Damaged)\s*(.*)$',l)
            if m: rows.append(m.groups())
            else: un.append(l)
d=pd.DataFrame(rows,columns=['num','suf','street','status','jur'])
print(len(d),d.groupby(['jur','status']).size().to_dict()); print('unparsed',[u for u in un if not re.match('(Residential|House Number|List of)',u)][:25])
S={'STREET':'ST','LANE':'LN','CIRCLE':'CIR','COURT':'CT','DRIVE':'DR','AVENUE':'AVE','ROAD':'RD','PLACE':'PL','WAY':'WAY','BOULEVARD':'BLVD','PARKWAY':'PKWY','TRAIL':'TRL','TERRACE':'TER','SOUTH':'S','NORTH':'N','EAST':'E','WEST':'W','POINT':'PT','LOOP':'LOOP','SQUARE':'SQ'}
def norm(s): return ' '.join(S.get(w,w) for w in re.sub(r'[^A-Z0-9 ]','',str(s).upper()).split())
d['key']=d.num+' '+d.street.map(norm)
a=pd.read_parquet('data/addresses.parquet',columns=['geometry','number','street','postal_city'])
a=gpd.GeoDataFrame(a.drop(columns='geometry'),geometry=shapely.from_wkb(a.geometry),crs=4326).to_crs(26913)
a['key']=a.number.astype(str).str.extract(r'^(\d+)')[0].fillna('')+' '+a.street.map(norm)
print(a.head(3).to_string())
d['hit']=d.key.isin(set(a.key)); print('address match',d.hit.mean().round(4),d.groupby('status').hit.agg(['sum','count']).to_dict())
print('misses',d[~d.hit].key.head(60).tolist())
dup=d[d.duplicated('key',keep=False)]; print('dup keys in list',len(dup),dup.key.head(8).tolist())
g=a.drop_duplicates(['key']).merge(d.drop_duplicates('key')[['key','status','jur']],on='key'); print('ambiguous address keys',a[a.key.isin(d.key)].groupby('key').geometry.apply(lambda s:shapely.MultiPoint(list(s)).length if 0 else s.x.max()-s.x.min()).gt(200).sum())
b=pd.read_parquet('data/buildings.parquet',columns=['id','geometry','height','class','sources'])
b['src']=[s[0]['dataset'] for s in b.sources]; b['upd']=[s[0].get('update_time') for s in b.sources]
b=gpd.GeoDataFrame(b.drop(columns=['geometry','sources']),geometry=shapely.from_wkb(b.geometry),crs=4326).to_crs(26913); b['area']=b.area
j=gpd.sjoin(g,b[['id','area','src','upd','geometry']],predicate='within',how='left').drop_duplicates('key')
print('address inside a footprint',j.id.notna().mean().round(3), j.groupby('status').id.apply(lambda s:s.notna().mean()).to_dict())
print(j.src.value_counts().to_dict()); print('footprint edit year',pd.to_datetime(j.upd,errors='coerce',utc=True).dt.year.value_counts().sort_index().to_dict())
print('bounds destroyed',g[g.status=='Destroyed'].total_bounds)
d.to_parquet('data/damage.parquet'); a.to_parquet('data/addr.parquet'); b.to_parquet('data/bld.parquet')
