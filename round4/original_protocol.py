import numpy as np,pandas as pd,hashlib,json
from pathlib import Path
from scipy.stats import norm,hypergeom,chi2
from exact_joint_ci import maxplus
def hlogp(M,m,x):
 K=np.arange(M+1)
 z=np.minimum(1,2*np.minimum(hypergeom.cdf(x,M,K,m),hypergeom.sf(x-1,M,K,m)))
 with np.errstate(divide="ignore"):return np.log(z)
P=Path(__file__).resolve().parent
def interval_scores(y,p,s):
 N=len(y)
 groups=np.array_split(np.argsort(p,kind='stable'),2);logs=[]
 for z in groups:
  b=s[np.isin(s,z)];logs.append(hlogp(len(z),len(b),int(y[b].sum())))
 return maxplus(*logs)
def ci_pp(y,p,u,lam,alpha):
 est=y.mean()+lam*(u.mean()-p.mean())
 se=np.sqrt(np.var(y-lam*p)/len(y)+lam**2*np.var(u)/len(u))
 z=norm.ppf(1-alpha/2);return est,est-z*se,est+z*se
def run(part=0,parts=1):
 a=np.load(P/'original_data/forest.npz');y=a['Y'];p=a['Yhat'];N=len(y);assert N==1596 and set(np.unique(y))<={0,1}
 truth=y.mean();pv=np.var(p,ddof=1);rng=np.random.default_rng(20261227);rows=[]
 for ni,n in enumerate(range(100,1001,100)):
  for trial in range(100):
   o=rng.permutation(N)
   if ni%parts!=part:continue
   s=o[:n];u=o[n:];ys=y[s];ps=p[s];pu=p[u];cov=np.mean((ys-ys.mean())*(ps-ps.mean()))
   # official scalar lambda: sample centered covariance / [(1+n/N_unlabeled) pooled sample variance]
   lam=float(np.clip(cov/((1+n/len(u))*pv),0,1))
   # finite-frame SRS compatible leave-one-label-out averaging (each pilot size n-1).
   k=n-1;sumy=ys.sum();sump=ps.sum();cross=(ys*ps).sum()
   cov_loo=(cross-ys*ps-(sumy-ys)*(sump-ps)/k)/(k-1)
   l=np.clip(cov_loo/pv,0,2)
   loo=ys.mean()+(N-n)/N*np.mean(l*(pu.mean()-ps))
   # exact mean estimator arithmetic oracle for a single trial
   if trial==0:
    v=[]
    for i in range(n):
     pilot=np.delete(s,i);rest=np.r_[u,s[i]];v.append((y[pilot].sum()+l[i]*p[rest].sum()+len(rest)*(y[s[i]]-l[i]*p[s[i]]))/N)
    assert np.isclose(np.mean(v),loo,atol=1e-12)
   scores=interval_scores(y,p,s);cp_scores=hlogp(N,n,int(ys.sum()))
   for alpha in (.1,.05):
    methods={z:ci_pp(ys,ps,pu,L,alpha) for z,L in [('Classical',0),('PPI',1),('PPI++',lam)]}
    Q=np.flatnonzero(scores>=-chi2.ppf(1-alpha,df=4)/2-1e-12);il,iu=(Q.min()/N,Q.max()/N) if len(Q) else (0.,1.);K=np.flatnonzero(cp_scores>=np.log(alpha)-1e-12);cl,cu=K.min()/N,K.max()/N
    methods['LOO-compatible/Fisher']=(loo,il,iu);methods['LOO-compatible/CP']=(loo,cl,cu)
    for lab,(v,l0,u0) in methods.items():rows.append(dict(n=n,trial=trial,alpha=alpha,method=lab,estimate=v,truth=truth,se=(v-truth)**2,ae=abs(v-truth),bias=v-truth,lo=l0,hi=u0,width=u0-l0,hit=int(l0-1e-12<=truth<=u0+1e-12),audit_hash=hashlib.sha256(s.tobytes()).hexdigest()))
  if ni%parts==part:print(n,flush=True)
 out=pd.DataFrame(rows);out.to_csv(P/'results'/f'original_forest_{part}.csv',index=False)
 out.groupby(['alpha','n','method'])[['se','ae','bias','width','hit']].mean().to_csv(P/'results'/f'original_forest_by_budget_{part}.csv')
 print(out.groupby(['alpha','method'])[['se','ae','bias','width','hit']].mean().to_string())
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args();run(a.part,a.parts)
