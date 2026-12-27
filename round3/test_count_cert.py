import itertools,numpy as np
from scipy.stats import hypergeom
from count_cert import support_table,count_bounds,optimize
rng=np.random.default_rng(913);n=0;err=0
for _ in range(300):
 M=int(rng.integers(3,9));G=rng.normal(size=(M,4));b=int(rng.integers(2,M+1));j0=int(rng.integers(4));L=int(rng.integers(M+1));U=int(rng.integers(L,M+1))
 C=support_table(G,j0,b,1.,L,U,M);ys=np.array([x for x in itertools.product([0,1],repeat=M) if L<=sum(x)<=U]);rv=np.var(ys[:,:,None]-G[None,:,:],axis=1,ddof=1)
 for m in range(2,M+1):
  expected=np.max((1/m-1/M)*rv-(1/b-1/M)*rv[:,[j0]],axis=0)
  err=max(err,np.max(abs(C[m]-expected)));n+=len(ys)*4
assert err<1e-10
worst=0
for N in range(3,18):
 for k in range(1,N):
  for K in range(N+1):
   p=0
   for x in range(max(0,k+K-N),min(k,K)+1):
    L,U=count_bounds(N,k,x,.0125)
    if not L<=K-x<=U:p+=hypergeom.pmf(x,N,K,k)
   worst=max(worst,p)
assert worst<=.0125+1e-10
print(dict(exhaustive_scores=n,max_error=err,max_count_noncoverage=worst))
from count_cert import projection_candidate
for _ in range(200):
 M=int(rng.integers(4,10));G=rng.normal(size=(M,4));b=int(rng.integers(2,M+1));j0=int(rng.integers(4))
 bins=[];per=rng.permutation(M)
 for i in np.array_split(per,2):
  l=int(rng.integers(len(i)+1));u=int(rng.integers(l,len(i)+1));bins.append((i,l,u))
 L=sum(l for i,l,u in bins);U=sum(u for i,l,u in bins)
 ys=np.array([x for x in itertools.product([0,1],repeat=M) if all(l<=sum(x[k] for k in i)<=u for i,l,u in bins)])
 C=support_table(G,j0,b,1.,L,U,M,bins=bins);rv=np.var(ys[:,:,None]-G[None,:,:],axis=1,ddof=1)
 for m in range(2,M+1):
  exact=np.max((1/m-1/M)*rv-(1/b-1/M)*rv[:,[j0]],axis=0)
  err=max(err,np.max(abs(C[m]-exact)));n+=len(ys)*4
 pred=projection_candidate(G,j0,L,U,bins);delta=np.var(ys-pred,axis=1,ddof=1)-rv[:,j0]
 assert delta.max()<1e-10
assert err<1e-10
print(dict(exhaustive_scores_with_bin_checks=n,max_error=err))
