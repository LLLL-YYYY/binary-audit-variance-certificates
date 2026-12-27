"""Conditional finite-population joint confidence sets; not asymptotic Wald intervals."""
import numpy as np
from scipy.stats import hypergeom,chi2,binom
from scipy.special import logsumexp

def hlogp(M,m,x):
 K=np.arange(M+1)
 if m==0:return np.zeros(M+1)
 lo=hypergeom.logcdf(x,M,K,m);hi=hypergeom.logsf(x-1,M,K,m)
 return np.minimum(0,np.log(2)+np.minimum(lo,hi))
def maxplus(a,b):
 out=np.full(len(a)+len(b)-1,-np.inf)
 for i,v in enumerate(a):
  if np.isfinite(v):out[i:i+len(b)]=np.maximum(out[i:i+len(b)],v+b)
 return out
def project(scores,th,ns,pilot_counts):
 # Four strata, first two in negative group, last two positive. Invert joint test then project.
 a=maxplus(scores[0],scores[1]);b=maxplus(scores[2],scores[3])
 good=a[:,None]+b[None,:]>=th-1e-12
 if not np.any(good):return -1.,1.
 i,j=np.nonzero(good);v=(j+sum(pilot_counts[2:]))/ns[1]-(i+sum(pilot_counts[:2]))/ns[0]
 return float(v.min()),float(v.max())
def intervals(M,m,x,ns,pc,qbar,alpha=.05):
 logp=[hlogp(N,n,s) for N,n,s in zip(M,m,x)]
 # independent conditional SRSWOR; nonrandomized two-sided hypergeometric p values superuniform
 fisher=project(logp,-chi2.ppf(1-alpha,df=2*len(M))/2,ns,pc)
 # Standard marginal Bonferroni projection; exact but conservative.
 bounds=[]
 for a,N,n,s in zip(logp,M,m,x):
  valid=np.flatnonzero(a>=np.log(alpha/len(M))-1e-12)
  bounds.append((int(valid.min()),int(valid.max())) if len(valid) else (0,N))
 L=np.array([i[0] for i in bounds])+pc;U=np.array([i[1] for i in bounds])+pc
 bonf=(sum(L[2:])/ns[1]-sum(U[:2])/ns[0],sum(U[2:])/ns[1]-sum(L[:2])/ns[0])
 # Predictive likelihood e-value, Q known conditional on pilot; any normalized Q works.
 scores=[hypergeom.logpmf(s,N,np.arange(N+1),n) for N,n,s in zip(M,m,x)]
 Q=[np.logaddexp(np.log(.5)+binom.logpmf(s,n,np.clip(q,.001,.999)),np.log(.5)-np.log(n+1)) for n,s,q in zip(m,x,qbar)]
 e=project(scores,np.log(alpha)+sum(Q),ns,pc)
 return {'fisher':fisher,'bonferroni':bonf,'predictive_e':e}
