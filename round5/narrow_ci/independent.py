"""New random splits from existing 11 round-four data families, not unseen sources."""
import sys,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'round4'))
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fresh4 import new4
from fast_controls import strict_intervals
ROOT=Path(__file__).resolve().parent
def run():
    rows=[]
    for name,X,y,xgroup in new4():
      for seed in range(3030,3040):
        tr,te=np.split(np.random.default_rng(seed).permutation(len(y)),[int(.65*len(y))])
        scaler=StandardScaler().fit(X[tr]);clf=LogisticRegression(C=1,max_iter=2000,random_state=seed).fit(scaler.transform(X[tr]),y[tr]);q=clf.predict_proba(scaler.transform(X[te]))[:,1]
        g=(xgroup[te]>np.median(xgroup[tr])).astype(int);yt=y[te];ns=np.array([(g==h).sum() for h in range(2)])
        if min(ns)<12:continue
        groups=[]
        for h in (0,1):
          ii=np.flatnonzero(g==h);ii=ii[np.argsort(q[ii],kind='stable')]
          groups.extend(np.array_split(ii,2))
        M=np.array([len(z) for z in groups]);qbar=np.array([q[z].mean() for z in groups])
        orders=[np.random.default_rng(np.random.SeedSequence([seed,19,h])).permutation(z) for h,z in enumerate(groups)]
        truth=yt[g==1].mean()-yt[g==0].mean()
        for f in (.10,.15,.20,.25,.30):
          m=np.minimum(M,np.maximum(2,np.ceil(M*f).astype(int)));ss=[z[:n] for z,n in zip(orders,m)];x=np.array([int(yt[z].sum()) for z in ss])
          ci=strict_intervals(M,m,x,ns,np.zeros(4,dtype=int),qbar)
          for method,(lo,hi) in ci.items():rows.append(dict(dataset=name,seed=seed,f=f,N=len(yt),n=int(sum(m)),method=method,truth=truth,lo=lo,hi=hi,width=hi-lo,hit=int(lo-1e-12<=truth<=hi+1e-12),M=';'.join(map(str,M)),m=';'.join(map(str,m)),x=';'.join(map(str,x)),qbar=';'.join(map(str,qbar)),audit_hash=hashlib.sha256(te[np.concatenate(ss)].astype('<i8').tobytes()).hexdigest()))
      pd.DataFrame(rows).to_csv(ROOT/'independent_records.csv',index=False)
      print(name,len(rows),flush=True)
if __name__=='__main__':run()
