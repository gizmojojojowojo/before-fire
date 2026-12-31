"""Minimal EPT reader: fetch nodes that intersect a bbox (EPSG:3857) down to a max depth."""
import json,io,requests,laspy,threading,numpy as np
_L=threading.local()
def _sess():
    if not hasattr(_L,'s'): _L.s=requests.Session()
    return _L.s
from concurrent.futures import ThreadPoolExecutor
B='https://s3-us-west-2.amazonaws.com/usgs-lidar-public/'
class EPT:
    def __init__(s,name):
        s.u=B+name; s.ss=requests.Session(); s.m=s.ss.get(s.u+'/ept.json',timeout=60).json(); s.b=s.m['bounds']; s.w=s.b[3]-s.b[0]
    def box(s,k):
        d,x,y,z=k; w=s.w/2**d; return s.b[0]+x*w,s.b[1]+y*w,s.b[0]+(x+1)*w,s.b[1]+(y+1)*w
    def nodes(s,bb,maxd):
        out={}; todo=['0-0-0-0']
        while todo:
            hs=[s.ss.get(f'{s.u}/ept-hierarchy/{k}.json',timeout=60).json() for k in todo]; todo=[]
            for h in hs:
                for k,n in h.items():
                    t=tuple(map(int,k.split('-'))); x0,y0,x1,y1=s.box(t)
                    if t[0]>maxd or x0>bb[2] or x1<bb[0] or y0>bb[3] or y1<bb[1]: continue
                    if n==-1: todo.append(k)
                    elif n>0: out[k]=n
        return out
    def read(s,k):
        for a in range(4):
            try:
                r=_sess().get(f'{s.u}/ept-data/{k}.laz',timeout=120); r.raise_for_status(); return laspy.read(io.BytesIO(r.content))
            except Exception as e: err=e
        raise err
