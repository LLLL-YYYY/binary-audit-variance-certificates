import numpy as np
from fast_directional import group_bounds,endpoint,old_maxplus,old_endpoint
rng=np.random.default_rng(71252);stats={};ep=0.;gap=0.
for mode in ('tiny','arbitrary'):
 for _ in range(400):
    n,m=rng.integers(2,100,2)
    if mode=='tiny':
        a=np.cumsum(-np.repeat(np.arange((n+9)//10),10)[:n].astype(float))+rng.normal(scale=1e-13,size=n)
        b=np.cumsum(-np.repeat(np.arange((m+9)//10),10)[:m].astype(float))+rng.normal(scale=1e-13,size=m)
    else:a=rng.normal(size=n);b=rng.normal(size=m)
    a=np.r_[[-np.inf]*int(rng.integers(0,4)),a,[-np.inf]*int(rng.integers(0,4))]
    b=np.r_[[-np.inf]*int(rng.integers(0,4)),b,[-np.inf]*int(rng.integers(0,4))]
    lo,hi=group_bounds(a,b,stats);ref=old_maxplus(a,b);mask=np.isfinite(ref)
    assert np.all(lo[mask]<=ref[mask]) and np.all(ref[mask]<=hi[mask]),(mode,lo,ref,hi)
    if mode=='tiny':gap=max(gap,np.max(hi[mask]-lo[mask]))
print('800 score bracket oracles',stats,'max tiny bracket gap',gap,flush=True)
stats={}
for mode in ('tiny','arbitrary'):
 for _ in range(500):
    M=rng.integers(3,25,4)
    s=[]
    for N in M:
      if mode=='tiny':s.append(np.cumsum(-np.repeat(np.arange((N+10)//10),10)[:N+1].astype(float))+rng.normal(scale=1e-13,size=N+1))
      else:s.append(rng.normal(size=N+1))
    ns=[M[:2].sum()+2,M[2:].sum()+2];pc=[1,0,1,0];th=float(rng.uniform(-1,max(1,np.sum([max(a) for a in s]))))
    for side,ind in [('lo',0),('hi',1)]:
      a=old_endpoint(s,th,ns,pc,side);b=endpoint(s,th,ns,pc,side,stats)
      err=abs(a-b);ep=max(ep,err);assert err<1e-14,(mode,side,a,b)
print('2000 bracket endpoint oracles max error',ep,stats)
