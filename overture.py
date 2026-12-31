"""Pull Overture buildings + addresses for a bbox by reading parquet footers and pruning row groups on bbox stats."""
import re,sys,requests,fsspec,pyarrow.parquet as pq,pyarrow as pa,pyarrow.compute as pc
from concurrent.futures import ThreadPoolExecutor
R='release/2026-12-16.0/'; H='https://overturemaps-us-west-2.s3.amazonaws.com/'
W,S,E,N=-105.245,39.925,-105.115,39.995
fs=fsspec.filesystem('https',client_kwargs={'trust_env':True})
def keys(p):
    out=[];tok=None
    while True:
        r=requests.get(H,params={'list-type':2,'prefix':R+p,**({'continuation-token':tok} if tok else {})},timeout=60).text
        out+=re.findall('<Key>([^<]*)',r); t=re.search('<NextContinuationToken>([^<]*)',r)
        if not t: return [k for k in out if k.endswith('.parquet')]
        tok=t[1]
def one(k,cols):
    for a in range(3):
        try:
            f=pq.ParquetFile(fs.open(H+k,block_size=2**20)); m=f.metadata
            ix={m.schema.column(i).path:i for i in range(m.num_columns)}; keep=[]
            for g in range(m.num_row_groups):
                s=lambda c:m.row_group(g).column(ix['bbox.'+c]).statistics
                if s('xmin').min<=E and s('xmax').max>=W and s('ymin').min<=N and s('ymax').max>=S: keep.append(g)
            if not keep: return None
            t=f.read_row_groups(keep,columns=cols); b=t['bbox']; q=lambda c:pc.struct_field(b,c)
            return t.filter(pc.and_(pc.and_(pc.less_equal(q('xmin'),E),pc.greater_equal(q('xmax'),W)),pc.and_(pc.less_equal(q('ymin'),N),pc.greater_equal(q('ymax'),S))))
        except Exception as e: err=e
    raise err
for name,p,cols in (('addresses','theme=addresses/',['id','geometry','bbox','number','street','postal_city','sources']),('buildings','theme=buildings/type=building/',['id','geometry','bbox','height','subtype','class','sources'])):
    ks=keys(p)
    with ThreadPoolExecutor(16) as ex: ts=[t for t in ex.map(lambda k:one(k,cols),ks) if t is not None and t.num_rows]
    t=pa.concat_tables(ts,promote_options='permissive'); pq.write_table(t,f'data/{name}.parquet')
    src={}
    for r in t['sources'].to_pylist(): d=r[0]['dataset']; src[d]=src.get(d,0)+1
    print(name,len(ks),'files ->',t.num_rows,src,flush=True)
