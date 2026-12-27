"""Use a verified cutoff bracket with fast or reference projection; audit against arithmetic endpoint certificates."""
from pathlib import Path
import sys,time,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'efficiency'))
from fast_directional import tail_arrays,endpoint,score_weights
from directional import safe_logcdf,safe_logsf,endpoint as ref_endpoint
from certify import critical
def projected(M,m,x,ns,qbar,c,fast=True,stats=None):
 a=score_weights(M,m,ns,qbar)**.5;lo=[];hi=[];pc=[0]*4
 for h,(N,n,s) in enumerate(zip(M,m,x)):
  K=np.arange(N+1)
  lc,ls=tail_arrays(N,n,s) if fast else (safe_logcdf(s,N,K,n),safe_logsf(s-1,N,K,n))
  possible=(K>=s)&(K<=N-n+s);l,r=(lc,ls) if h<2 else (ls,lc)
  lo.append(np.where(possible,a[h]*l if a[h]>0 else 0.,-np.inf));hi.append(np.where(possible,a[h]*r if a[h]>0 else 0.,-np.inf))
 if fast:return endpoint(lo,-c,ns,pc,'lo',stats),endpoint(hi,-c,ns,pc,'hi',stats)
 return ref_endpoint(lo,-c,ns,pc,'lo'),ref_endpoint(hi,-c,ns,pc,'hi')
def verified_fast(M,m,x,ns,qbar):
 a=score_weights(M,m,ns,qbar)**.5
 try:c=critical(a)[1]
 except Exception:return (-1.,1.)
 return projected(M,m,x,ns,qbar,c,True,{})
def main():
 d=pd.read_csv(P/'verified_profiles_final.csv');base=P.parents[1]/'round5'/'narrow_ci'
 r=pd.concat([pd.read_csv(base/'independent_records.csv'),pd.read_csv(base/'polite_records.csv')]);r=r[r.method=='weighted_directional'];m=d.merge(r[['audit_hash','M','m','x','qbar']],on='audit_hash')
 records=[]
 for _,r in m.iterrows():
  M=[int(v) for v in r.M.split(';')];n=[int(v) for v in r.m.split(';')];x=[int(v) for v in r.x.split(';')];q=[float(v) for v in r.qbar.split(';')];ns=[sum(M[:2]),sum(M[2:])]
  stat={};z=projected(M,n,x,ns,q,r.c_hi,True,stat);err=max(abs(z[0]-r.lo),abs(z[1]-r.hi));records.append(dict(dataset=r.dataset,audit_hash=r.audit_hash,certified_lo=r.lo,certified_hi=r.hi,accelerated_lo=z[0],accelerated_hi=z[1],max_error=err,stats=json.dumps(stat)))
 df=pd.DataFrame(records);df.to_csv(P/'verified_fast_parity.csv',index=False);print('Certified cutoff fast replay',len(df),'exact count endpoint matches',(df.max_error<1e-12).sum(),'max error',df.max_error.max(),flush=True)
 # paired timing with identical verified cutoff computation on each method
 out=[]
 for N in [128,512,2048,8192]:
  M=np.array([N,N+7,N+19,N+29]);n=np.floor(.2*M).astype(int);x=np.rint(n*np.array([.2,.4,.6,.8])).astype(int);q=np.array([.25,.35,.65,.75]);ns=[M[:2].sum(),M[2:].sum()]
  def fn(f):
   c=critical(score_weights(M,n,ns,q)**.5)[1]
   return projected(M,n,x,ns,q,c,f,{})
  y,z=fn(False),fn(True);assert np.max(np.abs(np.array(y)-z))<1e-12
  times=[[],[]]
  for i in range(3 if N==8192 else 5):
   for f in ([False,True] if i%2==0 else [True,False]):
    t=time.perf_counter();fn(f);times[int(f)].append(time.perf_counter()-t)
  out.append(dict(N=sum(M),old=np.median(times[0]),fast=np.median(times[1]),speedup=np.median(times[0])/np.median(times[1]),endpoint_error=np.max(np.abs(np.array(y)-z))))
  pd.DataFrame(out).to_csv(P/'verified_cutoff_runtime.csv',index=False);print(out[-1],flush=True)
if __name__=='__main__':main()
