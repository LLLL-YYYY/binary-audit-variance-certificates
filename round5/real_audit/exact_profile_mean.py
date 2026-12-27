"""Fixed two-stratum finite-frame mean: exact nuisance-profiled hypergeometric tails."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom,chi2,binom
class Profile:
 def __init__(self,N,m,alpha=.05):
  self.N=np.asarray(N,int); self.m=np.asarray(m,int); self.alpha=alpha
  assert len(N)==len(m)==2 and np.all(self.m>0) and np.all(self.m<=self.N)
  self.pmf=[hypergeom.pmf(np.arange(n+1)[None,:],M,np.arange(M+1)[:,None],n) for M,n in zip(self.N,self.m)]
  for p in self.pmf: assert np.max(abs(p.sum(1)-1))<1e-9
  self.cdf=[np.minimum(1,np.cumsum(p,axis=1)) for p in self.pmf]
  self.sf=[np.minimum(1,np.cumsum(p[:,::-1],axis=1)[:,::-1]) for p in self.pmf]
  self.a=int(self.N[0]*self.m[1]); self.b=int(self.N[1]*self.m[0])
 @lru_cache(None)
 def bounds(self,x,beta=.005):
  L=[];U=[]
  for N,m,z,C,S in zip(self.N,self.m,x,self.cdf,self.sf):
   K=np.arange(N+1); a=np.flatnonzero((K>=z)&(K<=N-m+z)&(C[:,z]>=beta/4-1e-11)&(S[:,z]>=beta/4-1e-11))
   if not len(a):return tuple(x),tuple(np.array(x)+self.N-self.m)
   L.append(int(a[0]));U.append(int(a[-1]))
  return tuple(L),tuple(U)
 def profile(self,K,x,upper,restricted=False):
  N1,N2=map(int,self.N);m1,m2=map(int,self.m)
  T=self.a*int(x[0])+self.b*int(x[1]);r=T-self.a*np.arange(m1+1)
  L,U=self.bounds(x) if restricted else ((0,0),(N1,N2))
  ks1=np.arange(max(L[0],K-U[1]),min(U[0],K-L[1])+1);ks2=K-ks1
  if not len(ks1):return 0.
  if upper:
   j=-np.floor_divide(-r,self.b);pr=self.sf[1][ks2[:,None],np.clip(j,0,m2)]
   pr[:,j<=0]=1.;pr[:,j>m2]=0.
  else:
   j=np.floor_divide(r,self.b);pr=self.cdf[1][ks2[:,None],np.clip(j,0,m2)]
   pr[:,j<0]=0.;pr[:,j>=m2]=1.
  return min(1.,float(np.max(np.einsum('ij,ij->i',self.pmf[0][ks1],pr))))
 @lru_cache(None)
 def profile_interval(self,x,restricted=False):
  a=(self.alpha-(.005 if restricted else 0))/2;N=int(self.N.sum())
  L,U=self.bounds(x) if restricted else (tuple(x),tuple(np.array(x)+self.N-self.m))
  lo=sum(L);hi=sum(U)
  if self.profile(hi,x,True,restricted)<a-1e-11 or self.profile(lo,x,False,restricted)<a-1e-11:return 0.,1.
  l,r=lo,hi
  while l<r:
   k=(l+r)//2
   if self.profile(k,x,True,restricted)>=a-1e-11:r=k
   else:l=k+1
  lower=l;l,r=lo,hi
  while l<r:
   k=(l+r+1)//2
   if self.profile(k,x,False,restricted)>=a-1e-11:l=k
   else:r=k-1
  upper=l
  return (lower/N,upper/N) if lower<=upper else (0.,1.)
 def _project(self,scores,threshold):
  a,b=scores;order=np.argsort(-b,kind='stable');min_idx=np.minimum.accumulate(order);max_idx=np.maximum.accumulate(order)
  ia=np.flatnonzero(np.isfinite(a));cut=np.searchsorted(-b[order],a[ia]-threshold+1e-11,side='right')-1;good=cut>=0
  if not np.any(good):return 0.,1.
  return int(np.min(ia[good]+min_idx[cut[good]]))/self.N.sum(),int(np.max(ia[good]+max_idx[cut[good]]))/self.N.sum()
 @lru_cache(None)
 def intervals(self,x,q,restricted=False):
  supports=[(np.arange(M+1)>=s)&(np.arange(M+1)<=M-n+s) for M,n,s in zip(self.N,self.m,x)]
  pvals=[np.where(support,np.clip(2*np.minimum(c[:,s],sf[:,s]),1e-300,1.),0) for c,sf,s,support in zip(self.cdf,self.sf,x,supports)]
  logs=[np.log(np.maximum(p,1e-300)) for p in pvals]
  for v,support in zip(logs,supports):v[~support]=-np.inf
  bb=[np.flatnonzero(v>=np.log(self.alpha/2)-1e-11) for v in logs]
  bonf=(sum(int(v[0]) for v in bb)/self.N.sum(),sum(int(v[-1]) for v in bb)/self.N.sum()) if all(len(v) for v in bb) else (0.,1.)
  fisher=self._project(logs,-chi2.ppf(1-self.alpha,4)/2)
  elog=[np.log(np.maximum(p[:,s],1e-300)) for p,s in zip(self.pmf,x)]
  for v,support in zip(elog,supports):v[~support]=-np.inf
  Q=[np.logaddexp(np.log(.5)+binom.logpmf(s,n,np.clip(v,.001,.999)),np.log(.5)-np.log(n+1)) for s,n,v in zip(x,self.m,q)]
  e=self._project(elog,np.log(self.alpha)+sum(Q))
  out={'profile_exact':self.profile_interval(x),'bonferroni':bonf,'fisher_joint':fisher,'predictive_e':e}
  if restricted:out['restricted_profile']=self.profile_interval(x,True)
  return out
def exact_srs_interval(N,n,x,alpha=.05):
 K=np.arange(x,N-n+x+1);valid=(hypergeom.cdf(x,N,K,n)>=alpha/2-1e-11)&(hypergeom.sf(x-1,N,K,n)>=alpha/2-1e-11)
 K=K[valid];return (K[0]/N,K[-1]/N) if len(K) else (0.,1.)
