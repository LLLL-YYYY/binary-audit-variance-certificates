"""Enumerate complete joint stage-two observation laws at fixed count vectors."""
import numpy as np
from scipy.stats import hypergeom,chi2,binom
rng=np.random.default_rng(2644);out=[0.,0.,0.];sizes=0;frames=0
for _ in range(350):
 M=rng.integers(8,31,size=4);m=np.array([rng.integers(2,min(N,14)+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);q=rng.uniform(.02,.98,4)
 ps=[];lp=[];le=[]
 for N,n,k,z in zip(M,m,K,q):
  x=np.arange(max(0,n+k-N),min(n,k)+1);p=hypergeom.pmf(x,N,k,n);pval=np.minimum(1,2*np.minimum(hypergeom.cdf(x,N,k,n),hypergeom.sf(x-1,N,k,n)))
  ps.append(p);lp.append(np.log(pval));Q=.5*binom.pmf(x,n,z)+.5/(n+1);le.append(np.log(Q/p))
 pr=np.einsum('i,j,k,l->ijkl',*ps);a,b,c,d=np.ix_(*lp);f=a+b+c+d;reject_f=f<-chi2.ppf(.95,8)/2-1e-12
 a,b,c,d=np.ix_(*le);e=a+b+c+d;reject_e=e>np.log(20)+1e-12
 a,b,c,d=np.ix_(*lp);reject_b=(a<np.log(.05/4))|(b<np.log(.05/4))|(c<np.log(.05/4))|(d<np.log(.05/4))
 for j,R in enumerate([reject_f,reject_b,reject_e]):out[j]=max(out[j],float(pr[R].sum()))
 assert abs(pr.sum()-1)<1e-10
 sizes+=pr.size;frames+=1
assert max(out)<=.05+1e-10
print(dict(frames=frames,enumerated_joint_outcomes=sizes,max_noncoverage=dict(zip(['Fisher','Bonferroni','Predictive_e'],out))))
