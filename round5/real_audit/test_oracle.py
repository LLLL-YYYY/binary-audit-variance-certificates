"""Exact combinatorial oracle for ordinary and count-restricted profiles."""
from fractions import Fraction as F
from math import comb
from itertools import product
from exact_profile_mean import Profile
def hg(N,K,m,x):
 if not (0<=x<=K and 0<=m-x<=N-K):return F(0)
 return F(comb(K,x)*comb(N-K,m-x),comb(N,m))
def run(restricted=False):
 sizes=[(3,4),(4,5),(5,7),(7,4),(8,9),(9,6)]+([(16,10)] if restricted else [])
 nc=0;obschecks=0;tailchecks=0;maxerr=0.;worst=F(0);designs=0
 for N1,N2 in sizes:
  for m1,m2 in [(1,1),(2,2),(N1//2,N2//2),(N1-1,1),(1,N2-1),(N1,N2-1),(N1,N2)]:
   e=Profile([N1,N2],[m1,m2]);N=N1+N2
   obs=list(product(range(m1+1),range(m2+1)))
   probs={(k1,k2):{x:hg(N1,k1,m1,x[0])*hg(N2,k2,m2,x[1]) for x in obs} for k1,k2 in product(range(N1+1),range(N2+1))}
   T={x:N1*m2*x[0]+N2*m1*x[1] for x in obs};intervals={}
   for x in obs:
    if restricted:
     bounds=[]
     for n,Nj,z in zip((m1,m2),(N1,N2),x):
      valid=[]
      for k in range(z,Nj-n+z+1):
       p=[hg(Nj,k,n,j) for j in range(n+1)]
       if sum(p[:z+1])>=F(1,800) and sum(p[z:])>=F(1,800):valid.append(k)
      bounds.append((min(valid),max(valid)))
     L,U=tuple(z[0] for z in bounds),tuple(z[1] for z in bounds);assert e.bounds(x)==(L,U)
    else:L,U=(0,0),(N1,N2)
    good=[]
    for K in range(sum(L),sum(U)+1):
     pv=[d for (k1,k2),d in probs.items() if k1+k2==K and L[0]<=k1<=U[0] and L[1]<=k2<=U[1]]
     plo=max(sum((v for j,v in d.items() if T[j]<=T[x]),F(0)) for d in pv);phi=max(sum((v for j,v in d.items() if T[j]>=T[x]),F(0)) for d in pv)
     maxerr=max(maxerr,abs(float(plo)-e.profile(K,x,False,restricted)),abs(float(phi)-e.profile(K,x,True,restricted)));tailchecks+=2
     if min(plo,phi)>=(F(9,400) if restricted else F(1,40)) and sum(x)<=K<=sum(x)+N-m1-m2:good.append(K)
    truth=(min(good)/N,max(good)/N) if good else (0.,1.);lo,hi=e.profile_interval(x,restricted)
    assert abs(lo-truth[0])<1e-12 and abs(hi-truth[1])<1e-12,(x,(lo,hi),truth)
    intervals[x]=round(lo*N),round(hi*N);obschecks+=1
   for (k1,k2),d in probs.items():
    K=k1+k2;miss=sum((v for x,v in d.items() if not intervals[x][0]<=K<=intervals[x][1]),F(0))
    assert miss<=F(1,20);worst=max(worst,miss);nc+=1
   e.bounds.cache_clear();e.profile_interval.cache_clear();designs+=1
 print('restricted',restricted,'designs',designs,'tail_checks',tailchecks,'observations',obschecks,'count_configs',nc,'max_abs_error',maxerr,'max_noncoverage',str(worst),float(worst),flush=True)
if __name__=='__main__':run(False);run(True)
