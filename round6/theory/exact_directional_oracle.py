from math import comb,prod
from fractions import Fraction as F
from random import Random
from itertools import product
rng=Random(20261227)
def C(n,k):return comb(n,k) if n>=0 and 0<=k<=n else 0
def tail_brute(N,n,x,upper):
 D=C(N,n)
 return [F(sum(C(K,y)*C(N-K,n-y) for y in (range(x,n+1) if upper else range(x+1))),D)for K in range(N+1)]
def order_mass(N,n,r):
 assert 1<=r<=n<=N
 a=[0]*(N+1);a[r]=C(N-r,n-r)
 for k in range(r,N-n+r):
  num=a[k]*k*(N-k-n+r);den=(k-r+1)*(N-k);assert num%den==0;a[k+1]=num//den
 assert sum(a)==C(N,n);return a
def tail_rec(N,n,x,upper):
 if upper and x==0 or (not upper and x==n):return [F(1)]*(N+1)
 a=order_mass(N,n,x if upper else x+1);D=C(N,n);s=0;out=[]
 for v in a:
  s+=v;out.append(F(s if upper else D-s,D))
 return out
def merge(a,b):
 assert min(a+b)>0
 i=j=0;f=[a[0]*b[0]];wit=[(0,0)]
 while i+1<len(a) or j+1<len(b):
  if j+1==len(b) or (i+1<len(a) and a[i+1]*b[j]>=b[j+1]*a[i]):i+=1
  else:j+=1
  f.append(a[i]*b[j]);wit.append((i,j))
 return f,wit
def group_brute(a,b):
 q=[]
 for t in range(len(a)+len(b)-1):q.append(max(a[i]*b[t-i] for i in range(max(0,t-len(b)+1),min(t,len(a)-1)+1)))
 return q
cases=tailcells=masscells=lc=mon=0
for N in range(26):
 for n in range(N+1):
  for r in range(1,n+1):
   a=order_mass(N,n,r);assert a==[C(k-1,r-1)*C(N-k,n-r) for k in range(N+1)];masscells+=N+1
   for i in range(1,N):assert a[i]**2>=a[i-1]*a[i+1];lc+=1
  for x in range(n+1):
   for up in [True,False]:
    a=tail_rec(N,n,x,up);b=tail_brute(N,n,x,up);assert a==b;cases+=1;tailcells+=N+1
    for i in range(1,N):assert a[i]**2>=a[i-1]*a[i+1];lc+=1
    for p,q in zip(a[:-1],a[1:]):assert (p<=q if up else p>=q);mon+=1
    assert all(a[K]>0 for K in range(x,N-n+x+1))
print('tail arrays',cases,'tail values',tailcells,'mass recurrences values',masscells,'log-concavity comparisons',lc,'monotonic comparisons',mon)
frames=1000;groupcells=projectcases=allocationcells=pointerchecks=thresholdties=0
for trial in range(frames):
 N=[rng.randrange(1,13) for _ in range(4)];n=[rng.randrange(k+1) for k in N];x=[rng.randrange(k+1)for k in n];w=[rng.randrange(5)for _ in range(4)]
 lo=x;hi=[a-b+c for a,b,c in zip(N,n,x)];gN=[N[0]+N[1]+rng.randrange(5),N[2]+N[3]+rng.randrange(5)];off=F(rng.randrange(5),gN[1])-F(rng.randrange(5),gN[0])
 for lower in [True,False]:
  upper=[not lower,not lower,lower,lower];A=[]
  for h in range(4):
   v=tail_rec(N[h],n[h],x[h],upper[h]);a=[v[K]**w[h] for K in range(lo[h],hi[h]+1)]
   if upper[h]:a=a[::-1]
   assert all(a[i]>=a[i+1] for i in range(len(a)-1));A.append(a)
  g0,w0=merge(A[0],A[1]);g1,w1=merge(A[2],A[3]);assert g0==group_brute(A[0],A[1]) and g1==group_brute(A[2],A[3]);groupcells+=len(g0)+len(g1)
  assert all(z==A[0][i]*A[1][j] and t==i+j for t,(z,(i,j)) in enumerate(zip(g0,w0)));assert all(z==A[2][i]*A[3][j] and t==i+j for t,(z,(i,j))in enumerate(zip(g1,w1)));assert all(g0[i]**2>=g0[i-1]*g0[i+1] for i in range(1,len(g0)-1));assert all(g1[i]**2>=g1[i-1]*g1[i+1] for i in range(1,len(g1)-1))
  th=g0[rng.randrange(len(g0))]*g1[rng.randrange(len(g1))] if trial%2==0 else F(rng.randrange(1,41),40);thresholdties+=int(trial%2==0)
  p=len(g1)-1;best=None
  for i,z in enumerate(g0):
   while p>=0 and z*g1[p]<th:p-=1;pointerchecks+=1
   if p<0:break
   pointerchecks+=1;v=F(i,gN[0])+F(p,gN[1]);best=v if best is None or v>best else best
  vals=[]
  for K in product(*[range(len(a))for a in A]):
   allocationcells+=1
   if prod(a[k]for a,k in zip(A,K))>=th:vals.append(F(K[0]+K[1],gN[0])+F(K[2]+K[3],gN[1]))
  direct=max(vals)if vals else None;assert best==direct
  anchor=off+F(hi[2]+hi[3],gN[1])-F(lo[0]+lo[1],gN[0]) if lower else off+F(lo[2]+lo[3],gN[1])-F(hi[0]+hi[1],gN[0])
  if best is not None:
   ep=anchor-best if lower else anchor+best;d2=[]
   for K in product(*[range(len(a))for a in A]):
    if prod(a[k]for a,k in zip(A,K))>=th:
     ks=[hi[h]-K[h] if upper[h] else lo[h]+K[h] for h in range(4)];d2.append(off+F(ks[2]+ks[3],gN[1])-F(ks[0]+ks[1],gN[0]))
   assert ep==(min(d2)if lower else max(d2))
  projectcases+=1
print('frames',frames,'directional projections',projectcases,'merged frontier cells',groupcells,'direct allocations',allocationcells,'pointer comparisons upper count',pointerchecks,'exact threshold ties',thresholdties)
print('ALL EXACT RATIONAL CHECKS PASSED')
