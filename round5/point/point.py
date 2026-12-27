import numpy as np,pandas as pd,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent; D=P.parents[1]/'round4'/'original_data'
def design(p,nonlinear):
 a=p[:,None] if not nonlinear else np.column_stack([p]+[np.maximum(p-q,0.) for q in np.quantile(p,[.25,.5,.75])]);a=a-a.mean(0);e,U=np.linalg.eigh(a.T@a/len(p));use=e>max(1e-12,e.max()*1e-9);return np.column_stack([np.ones(len(p)),a@(U[:,use]/np.sqrt(e[use]))])
def estimates(y,p,s,X):
 a=X[s];t=y[s]-p[s];pen=np.diag([1.]+[20.]*(a.shape[1]-1));inv=np.linalg.inv(a.T@a+pen);beta=inv@(a.T@t);v=a@inv;h=np.einsum('ij,ij->i',v,a);loo=beta[None,:]-v*((t-a@beta)/(1-h))[:,None];N=len(p);n=len(s);Umean=(X.sum(0)-a.sum(0))/(N-n);pm=(p.sum()-p[s].sum())/(N-n);return y[s].mean()+(N-n)/N*np.mean(pm-p[s]+np.einsum('ij,ij->i',loo,Umean[None,:]-a)),loo
def run():
 out=[]
 for nm,seed,sha in [('forest',20261227,'9708f3be14850a55d03f88dad235c87b4a3b6c6e8cb81173cc580de8f7386ade'),('galaxies',20261228,'7be1d40a049f524fc51e150281541359a47c5eca80343dfac5b1c457fd7eae99')]:
  path=D/(nm+'.npz');assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
  ds=np.load(path);y,p=ds['Y'],ds['Yhat'];N=len(y);assert np.isin(y,[0,1]).all() and np.all((p>=0)&(p<=1));X=design(p,True);L=design(p,False);pv=p.var(ddof=1);rng=np.random.default_rng(seed);truth=y.mean()
  for n in range(100,1001,100):
   for t in range(100):
    s=rng.permutation(N)[:n];ys=y[s];ps=p[s];mu=(p.sum()-ps.sum())/(N-n);cov=((ys-ys.mean())*(ps-ps.mean())).mean();lam=np.clip(cov/((1+n/(N-n))*pv),0.,1.);k=n-1;covloo=((ys*ps).sum()-ys*ps-(ys.sum()-ys)*(ps.sum()-ps)/k)/(k-1);l=np.clip(covloo/pv,0,2);f,loo=estimates(y,p,s,X);g,_=estimates(y,p,s,L)
    if t==0:
     for i in np.linspace(0,n-1,5,dtype=int):
      a=np.delete(s,i);A=X[a];b=np.linalg.solve(A.T@A+np.diag([1.]+[20.]*(X.shape[1]-1)),A.T@(y[a]-p[a]));assert np.allclose(b,loo[i],rtol=1e-8,atol=1e-9)
    for name,v in [('Classical',ys.mean()),('PPI',ys.mean()+mu-ps.mean()),('PPI++',ys.mean()+lam*(mu-ps.mean())),('LOO-power',ys.mean()+(N-n)/N*np.mean(l*(mu-ps))),('LOO-linear',g),('LOO-spline',f)]:out.append((nm,N,n,t,name,v,truth,(v-truth)**2,abs(v-truth),v-truth,hashlib.sha256(s.tobytes()).hexdigest()))
   print(nm,n,flush=True)
 df=pd.DataFrame(out,columns='source N n trial method estimate truth se ae bias audit_hash'.split());df.to_csv(P/'point_records.csv.gz',index=False,compression={'method':'gzip','mtime':0});df.groupby(['source','method'])[['se','ae','bias']].mean().to_csv(P/'point_summary.csv');df.groupby(['source','n','method'])[['se','ae','bias']].mean().to_csv(P/'point_by_budget.csv');print(df.groupby(['source','method'])[['se','ae','bias']].mean())
if __name__=='__main__':run()
