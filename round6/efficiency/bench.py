"""Paired wall-clock medians, same scores and count profiles, single-threaded."""
import os,time,platform,json
from pathlib import Path
import numpy as np,pandas as pd
from fast_directional import *
from directional import safe_logcdf,safe_logsf,weighted_directional
P=Path(__file__).resolve().parent
def timed(a,b,reps=5):
    ta=[];tb=[]
    for i in range(reps):
        for tag,fn in ((('old',a),('new',b)) if i%2==0 else (('new',b),('old',a))):
            t=time.perf_counter();v=fn();duration=time.perf_counter()-t
            (ta if tag=='old' else tb).append(duration)
    return ta,tb
def append(rows,kind,N,old,new,err,stats,detail=''):
    rows.append(dict(kernel=kind,N=N,old_median=np.median(old) if old else np.nan,old_min=min(old) if old else np.nan,old_max=max(old) if old else np.nan,new_median=np.median(new),new_min=min(new),new_max=max(new),speedup=np.median(old)/np.median(new) if old else np.nan,max_error=err,stats=str(stats),detail=detail))
    pd.DataFrame(rows).to_csv(P/'runtime.csv',index=False)
    print(rows[-1],flush=True)
rows=[]
# Compile already loaded; warm both code paths on small arrays.
old_maxplus(np.arange(8.),np.arange(8.))
merge(np.arange(8.),np.arange(8.))
tail_arrays(12,4,2)
for N in [128,512,2048,8192,32768]:
    # Identical exactly discrete-concave score arrays; integer-valued increments.
    a=np.cumsum(-np.arange(N,dtype=np.float64));b=np.cumsum(-np.arange(N,dtype=np.float64)*2)
    stats={};ref=old_maxplus(a,b);got=merge(a,b,stats)
    err=float(np.max(np.abs(ref-got)));assert err==0
    t,u=timed(lambda:old_maxplus(a,b),lambda:merge(a,b,stats),reps=5)
    append(rows,'maxplus',N,t,u,err,stats)
for N in [128,512,2048,8192]:
    n=int(.2*N);x=int(.43*n);K=np.arange(N+1)
    def old():return safe_logcdf(x,N,K,n),safe_logsf(x-1,N,K,n)
    def new():return tail_arrays(N,n,x)
    ref=old();got=new();err=0.
    for aa,bb in zip(ref,got):
      assert np.array_equal(np.isfinite(aa),np.isfinite(bb))
      mask=np.isfinite(aa);err=max(err,max(abs(aa[mask]-bb[mask])))
    t,u=timed(old,new,reps=5)
    append(rows,'tails',N,t,u,err,{},'m=floor(.2*N)')
for N in [128,512,2048,8192]:
    M=np.array([N,N+7,N+19,N+29]);m=np.floor(.2*M).astype(int);x=np.rint(m*np.array([.2,.4,.6,.8])).astype(int);q=np.array([.25,.35,.65,.75]);ns=[M[:2].sum(),M[2:].sum()];pc=[0]*4
    stats={}
    def old():return weighted_directional(M,m,x,ns,pc,q)
    def new():return weighted_directional_fast(M,m,x,ns,pc,q,stats=stats)
    ref=old();got=new();err=max(abs(np.array(ref)-got));assert err<1e-14
    t,u=timed(old,new,reps=5 if N<8192 else 3);append(rows,'end_to_end',int(sum(M)),t,u,err,stats,'per-stratum base '+str(N)+'; nominal 95%')
for N in [32768,131072,524288]:
    M=np.array([N,N+7,N+19,N+29]);m=np.floor(.2*M).astype(int);x=np.rint(m*np.array([.2,.4,.6,.8])).astype(int);q=np.array([.25,.35,.65,.75]);ns=[M[:2].sum(),M[2:].sum()];pc=[0]*4
    stats={};u=[]
    for _ in range(3):
      t=time.perf_counter();c=weighted_directional_fast(M,m,x,ns,pc,q,stats=stats);u.append(time.perf_counter()-t)
    assert c[0]<=c[1]
    append(rows,'fast_only',int(sum(M)),[],u,np.nan,stats,'prior algorithm not timed at these scales; bounds '+str(c))
print(platform.platform(),platform.machine(),np.__version__, 'longdouble mantissa',np.finfo(np.longdouble).nmant)
