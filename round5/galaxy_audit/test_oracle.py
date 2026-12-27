import itertools
from fractions import Fraction as F
from math import comb
from profile import Profile
def hg(N,K,m,x):
 if x<0 or x>m or x>K or m-x>N-K:return F(0)
 return F(comb(K,x)*comb(N-K,m-x),comb(N,m))
count=0;err=0.;worst=F(0)
for N1,N2 in [(4,5),(5,6),(8,7),(9,10)]:
 for m1,m2 in itertools.product(range(1,N1+1,2),range(1,N2+1,2)):
  P=Profile([N1,N2],[m1,m2]);obs=list(itertools.product(range(m1+1),range(m2+1)));cache={}
  for x in obs:
   L,U=P.bounds(x);T=P.a*x[0]+P.b*x[1]
   for K in range(sum(L),sum(U)+1):
    for up in [False,True]:
     v=[]
     for k in range(max(L[0],K-U[1]),min(U[0],K-L[1])+1):
      v.append(sum(hg(N1,k,m1,i)*hg(N2,K-k,m2,j) for i,j in obs if ((P.a*i+P.b*j>=T) if up else (P.a*i+P.b*j<=T))))
     err=max(err,abs(float(max(v,default=F(0)))-P.tail(K,x,up,True)));count+=1
   cache[x]=P.interval(x,True)
  for k1,k2 in itertools.product(range(N1+1),range(N2+1)):
   true=float(F(k1+k2,N1+N2));miss=F(0)
   for x in obs:
    lo,hi=cache[x]
    if true<lo-1e-12 or true>hi+1e-12:miss+=hg(N1,k1,m1,x[0])*hg(N2,k2,m2,x[1])
   worst=max(worst,miss)
  P.bounds.cache_clear();P.interval.cache_clear()
assert err<1e-10 and worst<=F(1,20)
print('Rational tail checks',count,'maximum numerical error',err,'maximum exact noncoverage',worst,float(worst))
