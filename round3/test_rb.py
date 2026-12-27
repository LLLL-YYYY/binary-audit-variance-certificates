from fractions import Fraction as F
from itertools import combinations,product
from math import comb
from collections import defaultdict
Y=[[0,1,1,0,1],[1,0,0,1,0]]
G=[[F(1,9),F(3,5),F(2,5),F(1,7),F(2,3)],[F(2,3),F(1,4),F(1,7),F(4,5),F(1,3)]]
# Two strata fixed finite labels; m depends on the pilot labels, total budget fixed.
def decision(A):return (3,2) if Y[0][A[0][0]]>Y[1][A[1][0]] else (2,3)
def e(A,S):
 out=F(0)
 for h in range(2):
  U=[i for i in range(5) if i not in A[h]];B=[i for i in S[h] if i not in A[h]]
  v=sum(Y[h][i] for i in A[h])+sum(G[h][i] for i in U)+F(len(U),len(B))*sum(Y[h][i]-G[h][i] for i in B)
  out+=(1 if h else -1)*v/5
 return out
fiber=defaultdict(list);rows=[];truth=F(sum(Y[1])-sum(Y[0]),5)
for p0,p1 in product(range(5),repeat=2):
 A=((p0,),(p1,));m=decision(A);r=[tuple(i for i in range(5) if i not in a) for a in A]
 for b0,b1 in product(combinations(r[0],m[0]),combinations(r[1],m[1])):
  S=(tuple(sorted(A[0]+b0)),tuple(sorted(A[1]+b1)))
  w=F(1,25*comb(4,m[0])*comb(4,m[1]));f=e(A,S);rows.append((A,S,w,f))
  for h in range(2):fiber[(h,S,A[1-h])].append((w,f))
assert sum(w for A,S,w,f in rows)==1
V0=sum(w*(f-truth)**2 for A,S,w,f in rows);V1=F(0);lb=F(0);means=F(0);alternative=[F(0),F(0)]
for A,S,w,f in rows:
 means_h=[];v_h=[]
 for h in range(2):
  z=fiber[(h,S,A[1-h])];assert len(set(w0 for w0,f0 in z))==1
  t=sum(f0 for w0,f0 in z)/len(z);s=sum((f0-t)**2 for w0,f0 in z)/len(z);means_h.append(t);v_h.append(s)
  alternative[h]+=w*(t-truth)**2
 t=sum(means_h)/2;means+=w*t;V1+=w*(t-truth)**2;lb+=w*sum(v_h)/2
assert sum(w*f for A,S,w,f in rows)==truth and means==truth
assert V0-sum(alternative)/2==lb and V0-V1>=lb>0
print(dict(paths=len(rows),truth=float(truth),baseline_variance=float(V0),RB_variance=float(V1),variance_gain=float(V0-V1),lower_bound=float(lb),rational_identity=True))
