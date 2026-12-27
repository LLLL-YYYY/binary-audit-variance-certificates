"""Equal-denominator EESI-style sorted-increment comparator (own implementation).
Not a claim of testing the published authors' executable.
"""
import sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import chi2
from fast_directional import endpoint,tail_arrays,trim
from directional import safe_logcdf,safe_logsf,directional
P=Path(__file__).resolve().parent
def scores(M,m,x,tail_fn=tail_arrays):
    l=[];u=[]
    for N,n,s in zip(M,m,x):
      lc,ls=tail_fn(N,n,s);K=np.arange(N+1);possible=(K>=s)&(K<=N-n+s)
      l.append(np.where(possible,lc,-np.inf));u.append(np.where(possible,ls,-np.inf))
    return [l[0],l[1],u[2],u[3]],[u[0],u[1],l[2],l[3]]

def scipy_tails(N,n,s):
    K=np.arange(N+1);return safe_logcdf(s,N,K,n),safe_logsf(s-1,N,K,n)

def eesi_sorted(M,m,x,ns,pc,alpha=.05,tail_fn=tail_arrays):
    assert ns[0]==ns[1] and list(pc)==[0]*4  # equal groups, no pilot in benchmark
    lo,hi=scores(M,m,x,tail_fn)
    th=-chi2.ppf(1-alpha/2,2*len(M))/2
    def lower(scores,base):
        o=0;start=np.longdouble(0);dw=[]
        for s in scores:
            k,a=trim(s);assert a is not None and len(a)
            o+=k;start+=np.longdouble(a[0]);dw.append(np.diff(a.astype(np.longdouble)))
        d=np.sort(np.concatenate(dw))[::-1]
        a=np.r_[start,start+np.cumsum(d,dtype=np.longdouble)]
        idx=np.flatnonzero(a>=th-2e-12)
        if not len(idx):return -1.
        return float((o+int(idx[0])-base)/ns[0])
    # Negative group's successes become failures for lower orientation,
    # positive group's successes become failures for opposite orientation.
    return lower([lo[0][::-1],lo[1][::-1],lo[2],lo[3]],sum(M[:2])), -lower([hi[0],hi[1],hi[2][::-1],hi[3][::-1]],sum(M[2:]))

def contrast_linear(M,m,x,ns,pc,alpha=.05):
    lo,hi=scores(M,m,x);th=-chi2.ppf(1-alpha/2,2*len(M))/2
    return endpoint(lo,th,ns,pc,'lo'),endpoint(hi,th,ns,pc,'hi')

def run():
    rows=[];rng=np.random.default_rng(6222);mx=0.
    for _ in range(300):
      N=int(rng.integers(4,150));M=np.array([N,N+2,N+1,N+1]);m=np.array([rng.integers(1,z+1) for z in M]);K=np.array([rng.integers(z+1) for z in M]);x=rng.hypergeometric(K,M-K,m);ns=[sum(M[:2]),sum(M[2:])];pc=[0]*4
      r=directional(M,m,x,ns,pc);a=contrast_linear(M,m,x,ns,pc);b=eesi_sorted(M,m,x,ns,pc);c=eesi_sorted(M,m,x,ns,pc,tail_fn=scipy_tails)
      err=max(np.max(np.abs(np.array(r)-z)) for z in [a,b,c]);mx=max(mx,err);assert err<1e-14
    print('EESI-style prior parity random frames 300',mx,flush=True)
    for N in [128,512,2048,8192,32768]:
      M=np.array([N,N+2,N+1,N+1]);m=np.floor(.2*M).astype(int);x=np.rint(m*np.array([.2,.4,.6,.8])).astype(int);ns=[sum(M[:2]),sum(M[2:])];pc=[0]*4
      fs={'linear':lambda:contrast_linear(M,m,x,ns,pc),'sorted_same_tails':lambda:eesi_sorted(M,m,x,ns,pc)}
      if N<=8192:fs['sorted_scipy_tails']=lambda:eesi_sorted(M,m,x,ns,pc,tail_fn=scipy_tails)
      rr=[f() for f in fs.values()];err=max(np.max(abs(np.array(rr[0])-a)) for a in rr);assert err<1e-14
      times={k:[] for k in fs}
      for i in range(3):
        for k in list(fs) if i%2==0 else list(fs)[::-1]:
          t=time.perf_counter();v=fs[k]();times[k].append(time.perf_counter()-t)
      for k,v in times.items():rows.append(dict(total_N=sum(M),method=k,median=np.median(v),minimum=min(v),maximum=max(v),max_endpoint_discrepancy=err))
      pd.DataFrame(rows).to_csv(P/'eesi_runtime.csv',index=False)
      print(N,{k:np.median(v) for k,v in times.items()},err,flush=True)
if __name__=='__main__':run()
