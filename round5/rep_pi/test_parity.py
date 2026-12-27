# run with PYTHONPATH=deps:official NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=1
import numpy as np,pandas as pd
from scipy.stats import norm
import run
from baselines import classical_ols_ci
from ppi import ppi_ols_ci
from reppi import ppi_opt_ols_ci_crossfit
np.random.seed(1)
d=pd.read_csv(run.ROOT/'official/text_data/Polite_data.csv').sample(frac=1).reset_index(drop=True).dropna()
g=d.to_numpy()[:,4].astype(int)
X=np.column_stack([g,np.ones(len(g))]); N=len(g)
maxerr={}
for bi,n in enumerate((551,900,1653)):
  s=np.random.choice(N,n,replace=False); u=np.setdiff1d(np.arange(N),s)
  seed=830001+bi
  xs=X[s];xu=X[u]
  for outcome,y,p in [('original',d['Normalized Score'].to_numpy(float),d['gpt_score'].to_numpy(float)),('binary',d['Politeness'].to_numpy(float),(d['gpt_score'].to_numpy(float)-1)/24)]:
    ys=y[s];ps=p[s];pu=p[u]
    for name in ('XY-only','PPI','PPI++','RePPI-linear'):
      if name=='XY-only':
        a,b=classical_ols_ci(xs,ys,alpha=.05)
        v,se=run.xy(xs,ys)
      elif name=='RePPI-linear':
        np.random.seed(seed);a,b=ppi_opt_ols_ci_crossfit(xs,ys,ps,xu,pu,alpha=.05,method='linreg')
        ix=np.random.RandomState(seed).permutation(n)
        v,se=run.reppi(xs,ys,ps,xu,pu,(ix[:n//3],ix[n//3:2*n//3],ix[2*n//3:]))
      else:
        l=1 if name=='PPI' else None
        a,b=ppi_ols_ci(xs,ys,ps,xu,pu,alpha=.05,lhat=l)
        v,se=run.ppi(xs,ys,ps,xu,pu,l)
      er=np.max(np.abs(np.array([a[0],b[0]])-np.array([v-norm.ppf(.975)*se,v+norm.ppf(.975)*se])))
      maxerr[name]=max(maxerr.get(name,0),er)
      print(outcome,n,name,er,flush=True)
      assert er<1e-8
print('PARITY PASS',maxerr)
