"""Strict intervals on author's original SRS audit IDs, binary secondary endpoint."""
import hashlib
from pathlib import Path
import numpy as np,pandas as pd
from fast_controls import strict_intervals
ROOT=Path(__file__).resolve().parent
def run():
    np.random.seed(1)
    data=pd.read_csv(ROOT.parent/'rep_pi'/'official/text_data/Polite_data.csv').sample(frac=1).reset_index(drop=True).dropna()
    g=data.to_numpy()[:,4].astype(int);p=(data['gpt_score'].to_numpy(float)-1)/24
    y=data['Politeness'].to_numpy(float);N=len(y);assert N==5512 and set(np.unique(y))=={0.,1.}
    groups=[]
    for h in (0,1):
      ii=np.flatnonzero(g==h);ii=ii[np.argsort(p[ii],kind='stable')];groups.extend(np.array_split(ii,2))
    M=np.array(list(map(len,groups)));ns=np.array([(g==h).sum() for h in (0,1)])
    qbar=np.array([p[z].mean() for z in groups]);truth=y[g==1].mean()-y[g==0].mean()
    hmap=np.zeros(N,dtype=int)
    for h,z in enumerate(groups):hmap[z]=h
    rows=[]
    for bi,f in enumerate(np.linspace(.10,.30,30)):
      n=int(f*N)
      for j in range(50):
        s=np.random.choice(N,n,replace=False)
        if bi not in (0,14,29):continue
        m=np.bincount(hmap[s],minlength=4);x=np.bincount(hmap[s],weights=y[s],minlength=4).astype(int)
        ci=strict_intervals(M,m,x,ns,np.zeros(4,dtype=int),qbar)
        for method,(lo,hi) in ci.items():rows.append(dict(dataset='Politeness-binary',budget_index=bi,trial=j,N=N,n=n,method=method,truth=truth,lo=lo,hi=hi,width=hi-lo,hit=int(lo-1e-12<=truth<=hi+1e-12),M=';'.join(map(str,M)),m=';'.join(map(str,m)),x=';'.join(map(str,x)),qbar=';'.join(map(str,qbar)),audit_hash=hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()))
      if bi in (0,14,29):
        pd.DataFrame(rows).to_csv(ROOT/'polite_records.csv',index=False);print(bi,n,len(rows),flush=True)
if __name__=='__main__':run()
