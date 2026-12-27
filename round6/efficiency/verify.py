"""Exact small finite laws, brute max-plus and prior-profile endpoint checks."""
import sys,itertools,math,time,json
from pathlib import Path
import numpy as np,pandas as pd
from fast_directional import *
from directional import weighted_directional,safe_logcdf,safe_logsf
from scipy.stats import hypergeom
R=Path(__file__).resolve().parent
# Exact integer hypergeometric pmfs via binomial coefficients; all N<=22.
err=0.;n_cases=0;nt=0
for N in range(1,23):
 for m in range(N+1):
  den=math.comb(N,m)
  for x in range(m+1):
   lc,ls=tail_arrays(N,m,x)
   for K in range(N+1):
    masses=[math.comb(K,j)*math.comb(N-K,m-j) for j in range(max(0,m+K-N),min(m,K)+1)]
    ks=range(max(0,m+K-N),min(m,K)+1)
    a=sum(v for j,v in zip(ks,masses) if j<=x);b=sum(v for j,v in zip(ks,masses) if j>=x)
    for l,num in ((lc[K],a),(ls[K],b)):
      if num==0:assert np.isneginf(l)
      else:
        exact=math.log(num/den)
        err=max(err,abs(l-exact));assert abs(l-exact)<5e-13
      nt+=1
    n_cases+=1
print('integer tail oracle',n_cases,'observation/count/size tuples',nt,'inclusive tails', 'max log error',err,flush=True)
# Guarded merge parity on arbitrary finite sequences, including nonconcave fallback.
rng=np.random.default_rng(62026);stats={};err=0.
for mode in ('concave','arbitrary'):
 for _ in range(250):
    n,m=rng.integers(2,100,2)
    a=np.r_[0,np.cumsum(np.sort(rng.integers(-10,10,n-1))[::-1])] if mode=='concave' else rng.normal(size=n)
    b=np.r_[0,np.cumsum(np.sort(rng.integers(-10,10,m-1))[::-1])] if mode=='concave' else rng.normal(size=m)
    a=np.r_[[-np.inf]*int(rng.integers(0,4)),a,[-np.inf]*int(rng.integers(0,4))]
    b=np.r_[[-np.inf]*int(rng.integers(0,4)),b,[-np.inf]*int(rng.integers(0,4))]
    A=old_maxplus(a,b);B=merge(a,b,stats)
    assert np.array_equal(np.isfinite(A),np.isfinite(B))
    mask=np.isfinite(A);err=max(err,max(abs(A[mask]-B[mask])))
assert err==0
print('500 merge oracle max error',err,'guard stats',stats,flush=True)
# random frames, old end-to-end parity and finite tail comparisons
stats={};ep=0;err=0
for i in range(500):
 M=rng.integers(3,120,4);m=np.array([rng.integers(1,N+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);x=rng.hypergeometric(K,M-K,m);q=rng.uniform(.01,.99,4)
 ns=[M[:2].sum()+2,M[2:].sum()+2];pc=[1,0,1,0]
 a=weighted_directional(M,m,x,ns,pc,q);b=weighted_directional_fast(M,m,x,ns,pc,q,stats=stats)
 ep=max(ep,max(abs(np.array(a)-b)))
 for N,n,s in zip(M,m,x):
    t=tail_arrays(N,n,s);p=(safe_logcdf(s,N,np.arange(N+1),n),safe_logsf(s-1,N,np.arange(N+1),n))
    for u,v in zip(t,p):
      assert np.array_equal(np.isfinite(u),np.isfinite(v))
      mask=np.isfinite(u);err=max(err,max(abs(u[mask]-v[mask])))
assert ep==0
print('500 random frames endpoint error',ep,'max finite log tail error',err,stats,flush=True)
# Prior Round5 raw records: no new experiments; fixed observed sufficient-statistic profiles.
D=R.parents[1]/'round5'/'narrow_ci'
rows=[];stats={}
for panel in ['independent','polite']:
 d=pd.read_csv(D/(panel+'_records.csv'));d=d[d.method=='weighted_directional']
 for row in d.itertuples():
    M=np.array([int(z) for z in row.M.split(';')]);m=np.array([int(z) for z in row.m.split(';')]);x=np.array([int(z) for z in row.x.split(';')]);q=np.array([float(z) for z in row.qbar.split(';')]);ns=[M[:2].sum(),M[2:].sum()];pc=[0,0,0,0]
    a=weighted_directional_fast(M,m,x,ns,pc,q,stats=stats)
    err=max(abs(np.array(a)-[row.lo,row.hi]))
    assert err<1e-14,(panel,row.audit_hash,a,row.lo,row.hi)
    rows.append(dict(panel=panel,dataset=row.dataset,audit_hash=row.audit_hash,old_lo=row.lo,old_hi=row.hi,fast_lo=a[0],fast_hi=a[1],max_abs_error=err,total_N=sum(M)))
p=pd.DataFrame(rows);p.to_csv(R/'profile_parity.csv',index=False)
print('prior profiles',len(p),'max endpoint error',p.max_abs_error.max(),stats,flush=True)
