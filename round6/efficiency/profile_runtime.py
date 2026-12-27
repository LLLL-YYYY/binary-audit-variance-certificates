"""Paired timing on deterministic subset of recorded public frame count profiles."""
import time
from pathlib import Path
import numpy as np,pandas as pd
from fast_directional import weighted_directional_fast
from directional import weighted_directional
P=Path(__file__).resolve().parent;D=P.parents[1]/'round5'/'narrow_ci'
a=pd.read_csv(D/'independent_records.csv')
a=a[(a.method=='weighted_directional')&(a.f==.2)&(a.seed==3030)].copy()
b=pd.read_csv(D/'polite_records.csv')
b=b[(b.method=='weighted_directional')&(b.trial.isin([0,1,2]))].copy()
rows=[]
for panel,df in [('independent',a),('polite',b)]:
 for row in df.itertuples():
    M=np.array([int(z) for z in row.M.split(';')]);m=np.array([int(z) for z in row.m.split(';')]);x=np.array([int(z) for z in row.x.split(';')]);q=np.array([float(z) for z in row.qbar.split(';')]);ns=[M[:2].sum(),M[2:].sum()];pc=[0]*4
    st={};old=lambda:weighted_directional(M,m,x,ns,pc,q);new=lambda:weighted_directional_fast(M,m,x,ns,pc,q,stats=st)
    r=old();v=new();err=np.max(np.abs(np.array(r)-v));assert err<1e-14
    t={'old':[],'new':[]}
    for i in range(5):
      for key,fn in ([('old',old),('new',new)] if i%2==0 else [('new',new),('old',old)]):
        s=time.perf_counter();v=fn();t[key].append(time.perf_counter()-s)
    rows.append(dict(panel=panel,dataset=row.dataset,audit_hash=row.audit_hash,N=sum(M),n=sum(m),old_median=np.median(t['old']),new_median=np.median(t['new']),speedup=np.median(t['old'])/np.median(t['new']),old_min=min(t['old']),old_max=max(t['old']),new_min=min(t['new']),new_max=max(t['new']),error=err,stats=str(st)))
    print(rows[-1],flush=True)
df=pd.DataFrame(rows);df.to_csv(P/'profile_runtime.csv',index=False)
print(df.groupby('panel')[['old_median','new_median','speedup']].median())
print('overall',df.speedup.median(),'min',df.speedup.min(),'max',df.speedup.max())
