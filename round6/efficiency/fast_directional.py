"""Linear-time kernel for four-stratum weighted directional confidence projection.
Compile with python build.py. Fallback is exactly the previous max-plus algorithm.
"""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'round5'/'narrow_ci'))
from directional import score_weights,exp_weights_critical,maxplus as old_maxplus
from directional import endpoint as old_endpoint
try:
    dll=ct.CDLL(str(ROOT/'libmerge.so'))
    A=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    dll.merge_concave.argtypes=[A,ct.c_int,A,ct.c_int,A]; dll.merge_concave.restype=ct.c_int
    dll.merge_bracket.argtypes=[A,ct.c_int,A,ct.c_int,A,A];dll.merge_bracket.restype=ct.c_int
    dll.project_monotone.argtypes=[A,ct.c_int,ct.c_int,A,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_bool,ct.POINTER(ct.c_double)]
    dll.project_monotone.restype=ct.c_int
except OSError:
    dll=None

def order_tails(N,m,j):
    """Arrays log P(T_j<=K), log P(T_j>K), K=0..N; 1<=j<=m<=N."""
    assert 1<=j<=m<=N
    last=N-m+j
    # long double stable relative log-mass recursion, normalized. No binomial coefficients.
    k=np.arange(j,last,dtype=np.longdouble)
    delta=np.log1p((j-1)/(k-j+1))+np.log1p(-(m-j)/(N-k))
    logp=np.r_[np.longdouble(0),np.cumsum(delta,dtype=np.longdouble)]
    logp-=np.logaddexp.reduce(logp)
    L=np.logaddexp.accumulate(logp)
    R=np.r_[np.logaddexp.accumulate(logp[::-1])[::-1][1:],np.longdouble(-np.inf)]
    # Avoid cancellation near one: use complementary directly computed small tail
    with np.errstate(divide="ignore",invalid="ignore"):
        LC=np.where(L>np.log(.5),np.log1p(-np.exp(np.minimum(R,0))),L)
        RC=np.where(R>np.log(.5),np.log1p(-np.exp(np.minimum(L,0))),R)
    low=np.full(N+1,-np.inf);up=np.zeros(N+1)
    low[j:last+1]=LC; low[last+1:]=0.
    up[j:last+1]=RC;up[last+1:]=-np.inf
    return np.minimum(low,0),np.minimum(up,0)

def tail_arrays(N,m,x):
    """Inclusive logcdf(X<=x), logsf(X>=x) for every possible count K."""
    assert 0<=x<=m<=N
    lc=np.zeros(N+1) if x==m else order_tails(N,m,x+1)[1]
    ls=np.zeros(N+1) if x==0 else order_tails(N,m,x)[0]
    return lc,ls

def trim(a):
    a=np.asarray(a,dtype=np.float64)
    ix=np.flatnonzero(np.isfinite(a))
    if not len(ix):return 0,np.empty(0,dtype=np.float64)
    l,r=int(ix[0]),int(ix[-1])+1
    if len(ix)!=r-l:return l,None
    return l,np.ascontiguousarray(a[l:r])

def merge(a,b,stats=None):
    """Return full-support output, using compiled linear merge only for exactly concave floating inputs."""
    if stats is None:stats={}
    l,x=trim(a);r,y=trim(b);out=np.full(len(a)+len(b)-1,-np.inf)
    if x is not None and y is not None and len(x) and len(y):
        if dll is not None:
            z=np.empty(len(x)+len(y)-1,dtype=np.float64)
            res=dll.merge_concave(x,len(x),y,len(y),z)
        else:
            # Conservative no-compiler portability fallback to Python reference.
            res=1
        if res==0:
            out[l+r:l+r+len(z)]=z
            stats['linear_merge']=stats.get('linear_merge',0)+1
            return out
    stats['fallback_merge']=stats.get('fallback_merge',0)+1
    return old_maxplus(a,b)

def group_bounds(a,b,stats):
    l,x=trim(a);r,y=trim(b);size=len(a)+len(b)-1
    if x is not None and y is not None and len(x) and len(y) and dll is not None:
        z=np.empty(len(x)+len(y)-1,dtype=np.float64)
        res=dll.merge_concave(x,len(x),y,len(y),z)
        if res==0:
            out=np.full(size,-np.inf);out[l+r:l+r+len(z)]=z
            stats["linear_merge"]=stats.get("linear_merge",0)+1
            return out,out
        low=np.empty_like(z);up=np.empty_like(z)
        res=dll.merge_bracket(x,len(x),y,len(y),low,up)
        if res==0:
            # Monotonicity of true group maximum when both input supports are
            # monotone in the same direction; tighten score envelopes safely.
            if np.all(np.diff(x)>=0) and np.all(np.diff(y)>=0):
                low=np.maximum.accumulate(low);up=np.minimum.accumulate(up[::-1])[::-1]
            elif np.all(np.diff(x)<=0) and np.all(np.diff(y)<=0):
                low=np.maximum.accumulate(low[::-1])[::-1];up=np.minimum.accumulate(up)
            assert np.all(low<=up)
            lo=np.full(size,-np.inf);hi=np.full(size,-np.inf)
            lo[l+r:l+r+len(z)]=low;hi[l+r:l+r+len(z)]=up
            stats["envelope_merge"]=stats.get("envelope_merge",0)+1
            return lo,hi
    stats["fallback_merge"]=stats.get("fallback_merge",0)+1
    out=old_maxplus(a,b);return out,out

def project_arrays(a,b,th,ns,pc,side,stats):
    i,x=trim(a);j,y=trim(b);lower=side=="lo"
    if dll is not None and x is not None and y is not None and len(x) and len(y):
        v=ct.c_double()
        res=dll.project_monotone(x,len(x),i,y,len(y),j, float(th-2e-12),float(ns[0]),float(ns[1]),int(sum(pc[:2])),int(sum(pc[2:])),lower,ct.byref(v))
        if res in (0,2):
            stats["linear_projection"]=stats.get("linear_projection",0)+1
            return (v.value,True) if res==0 else ((-1. if lower else 1.),False)
    stats["fallback_projection"]=stats.get("fallback_projection",0)+1
    order=np.argsort(-b,kind="stable");vals=b[order]
    ids=np.minimum.accumulate(order) if lower else np.maximum.accumulate(order)
    jx=np.searchsorted(-vals,a-th+2e-12,side="right")-1
    ok=(jx>=0)&np.isfinite(a)
    if not np.any(ok):return (-1. if lower else 1.),False
    i=np.flatnonzero(ok);jj=ids[jx[ok]]
    contrasts=(jj+sum(pc[2:]))/ns[1]-(i+sum(pc[:2]))/ns[0]
    return float(contrasts.min() if lower else contrasts.max()),True

def endpoint(scores,th,ns,pc,side,stats=None):
    if stats is None:stats={}
    al,au=group_bounds(scores[0],scores[1],stats)
    bl,bu=group_bounds(scores[2],scores[3],stats)
    low=project_arrays(al,bl,th,ns,pc,side,stats)
    if al is au and bl is bu:return low[0]
    high=project_arrays(au,bu,th,ns,pc,side,stats)
    # If feasible endpoint of attainable lower score envelope matches that of
    # dominating upper envelope (or both empty), exact discrete endpoint certified.
    if low==high:
        stats["envelope_certified"]=stats.get("envelope_certified",0)+1
        return low[0]
    stats["envelope_fallback"]=stats.get("envelope_fallback",0)+1
    return old_endpoint(scores,th,ns,pc,side)

def weighted_directional_fast(M,m,x,ns,pc,qbar,alpha=.05,power=.5,stats=None):
    a=score_weights(M,m,ns,qbar)**power
    threshold=-exp_weights_critical(a,alpha/2)
    lo=[];hi=[]
    for h,(N,n,s) in enumerate(zip(M,m,x)):
        K=np.arange(N+1)
        lc,ls=tail_arrays(N,n,s)
        possible=(K>=s)&(K<=N-n+s)
        l,r=(lc,ls) if h<2 else (ls,lc)
        lo.append(np.where(possible,a[h]*l if a[h]>0 else 0.,-np.inf))
        hi.append(np.where(possible,a[h]*r if a[h]>0 else 0.,-np.inf))
    return endpoint(lo,threshold,ns,pc,"lo",stats),endpoint(hi,threshold,ns,pc,"hi",stats)
