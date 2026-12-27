from fractions import Fraction as F
from itertools import combinations
import numpy as np
def avg(x): return sum(x,F(0))/len(x)
def var(x): return sum((a-avg(x))**2 for a in x)/(len(x)-1)
def covariance(x,y):return sum((a-avg(x))*(b-avg(y)) for a,b in zip(x,y))/(len(x)-1)
def test(y,p,n):
 M=len(y);pv=var(p);lo=[];raw=[]
 for sample in combinations(range(M),n):
  v=[]
  for i in sample:
   pilot=[j for j in sample if j!=i]; rest=[j for j in range(M) if j not in pilot]
   lam=min(F(2),max(F(0),covariance([y[j] for j in pilot],[p[j] for j in pilot])/pv))
   est=(sum(y[j] for j in pilot)+lam*sum(p[j] for j in rest)+len(rest)*(y[i]-lam*p[i]))/M
   v.append(est);raw.append(est)
  lo.append(avg(v))
 truth=avg(y); assert avg(lo)==avg(raw)==truth
 v1=avg([(x-truth)**2 for x in lo]);v2=avg([(x-truth)**2 for x in raw])
 assert v1<=v2
 return len(raw),float(v1),float(v2)
rng=np.random.default_rng(20261227);count=0;strict=0
for case in range(100):
 M=5+case%4;n=3+case%2
 y=list(map(lambda v:F(int(v),5),rng.integers(-10,30,size=M)))
 p=list(map(lambda v:F(int(v),7),rng.integers(-10,30,size=M)))
 if var(p)==0:continue
 m,a,b=test(y,p,n);count+=m;strict+=a<b
print('100 rational continuous finite-frame cases; conditional SRS paths',count,'strict variance reductions',strict,'; all exactly unbiased and no variance increases')
