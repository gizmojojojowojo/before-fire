"""Page the public CAL FIRE DINS feature service into parquet."""
import requests,pandas as pd,sys
from concurrent.futures import ThreadPoolExecutor
U='https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/POSTFIRE_MASTER_DATA_SHARE/FeatureServer/0'
m=requests.get(U,params={'f':'json'},timeout=60).json()
if 'fields' not in m: print(m); sys.exit(1)
n=requests.get(U+'/query',params={'where':'1=1','returnCountOnly':'true','f':'json'},timeout=60).json()['count']; pg=min(m.get('maxRecordCount',1000),2000); print(n,'records, page',pg,'last edit',m.get('editingInfo'))
print([(f['name'],f.get('alias')) for f in m['fields']])
def get(o):
    for a in range(5):
        try:
            r=requests.get(U+'/query',params={'where':'1=1','outFields':'*','outSR':4326,'orderByFields':m['objectIdField'],'resultOffset':o,'resultRecordCount':pg,'f':'json'},timeout=120).json(); 
            return [{**f['attributes'],'lon':(f.get('geometry') or {}).get('x'),'lat':(f.get('geometry') or {}).get('y')} for f in r['features']]
        except Exception as e: err=e
    raise err
with ThreadPoolExecutor(4) as ex: d=pd.DataFrame([x for p in ex.map(get,range(0,n,pg)) for x in p])
print(d.shape, d[m['objectIdField']].nunique()); d.to_parquet('data/dins.parquet')
