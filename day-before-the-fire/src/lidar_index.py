"""For every usable fire, find public lidar surveys that cover its homes, and date them from GPS time."""
import sys; sys.path.insert(0,'src')
import pandas as pd,numpy as np,datetime,requests,re,warnings; warnings.filterwarnings('ignore')
from ept import EPT,B as BASE; from pyproj import Transformer; from concurrent.futures import ThreadPoolExecutor
d=pd.read_parquet('data/dins.parquet'); r=d[d.STRUCTURECATEGORY.isin(['Single Residence','Multiple Residence','Mixed Commercial/Residential'])].copy()
r['des']=r.DAMAGE.str.contains('Destroyed',na=False);r['nod']=r.DAMAGE.str.contains('No Damage',na=False); r['t']=pd.to_datetime(r.INCIDENTSTARTDATE,unit='ms',errors='coerce')
g=r.groupby('INCIDENTNAME').agg(n=('des','size'),des=('des','sum'),nod=('nod','sum'),t=('t','median')); g=g[(g.des>=60)&(g.nod>=60)].sort_values('n',ascending=False); print(len(g),'fires',g.n.sum())
F=Transformer.from_crs(4326,3857,always_xy=True).transform
names=[]
for p in ('CA_','USGS_LPC_CA','ARRA-CA'):
    names+=re.findall('<Prefix>([^<]*)/</Prefix>',requests.get(BASE[:-0] or BASE,params={'list-type':2,'delimiter':'/','prefix':p},timeout=60).text)
names=[n for n in names if not re.search('Scripps|SaltonSea|Levee',n)]
def op(n):
    try: return n,EPT(n)
    except Exception as e: return n,None
with ThreadPoolExecutor(12) as ex: E={n:e for n,e in ex.map(op,names) if e}
print(len(E),'surveys readable')
def deep(e,x,y):
    """deepest node containing the point"""
    k=(0,0,0,0); cache=e.__dict__.setdefault('h',{}); 
    if not cache: cache.update(e.ss.get(f'{e.u}/ept-hierarchy/0-0-0-0.json',timeout=60).json())
    best=None; front=[(0,0,0,0)]
    while front:
        nx=[]
        for t in front:
            s='-'.join(map(str,t)); c=cache.get(s)
            if c is None: continue
            if c==-1: cache.update(e.ss.get(f'{e.u}/ept-hierarchy/{s}.json',timeout=60).json()); c=cache.get(s,0)
            if c>0:
                best=s
                D=t[0]+1; w=e.w/2**D; X=int((x-e.b[0])/w);Y=int((y-e.b[1])/w); nx+=[(D,X,Y,2*t[3]),(D,X,Y,2*t[3]+1)]
        front=nx
    return best
out=[]
def job(a):
    fire,n=a; e=E[n]; q=r[r.INCIDENTNAME==fire].sample(24,random_state=1); x,y=F(q.lon.values,q.lat.values)
    if not ((x>e.b[0])&(x<e.b[3])&(y>e.b[1])&(y<e.b[4])).any(): return None
    e=EPT(n); ks=[deep(e,*p) for p in zip(x,y)]; res=[e.w/2**int(k.split('-')[0]) if k else 1e9 for k in ks]; ok=np.array(res)<400
    if ok.mean()<.2: return None
    ds=[]
    for k in [k for k,o in zip(ks,ok) if o][:6]:
        try: p=e.read(k); gt=np.asarray(p.gps_time); ds+=[gt.min(),gt.max()]
        except Exception: pass
    f=lambda v:str((datetime.datetime(1980,1,6)+datetime.timedelta(seconds=float(v)+1e9)).date()) if v>1e6 else 'weektime'
    return dict(fire=fire,start=str(g.t[fire].date()),n=int(g.n[fire]),survey=n,cover=round(ok.mean(),2),d0=f(min(ds)) if ds else '',d1=f(max(ds)) if ds else '')
with ThreadPoolExecutor(6) as ex: out=[o for o in ex.map(job,[(f,n) for f in g.index for n in E]) if o]
o=pd.DataFrame(out); o['pre']=(o.d1<o.start)&(o.d1!='weektime'); o.to_csv('data/lidar_index.csv',index=False); pd.set_option('display.width',200,'display.max_rows',200); print(o.to_string())
