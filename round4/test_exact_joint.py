import itertools
import numpy as np
from scipy.stats import hypergeom
from exact_joint_ci import intervals,project,maxplus
rng=np.random.default_rng(3219);worst={k:0. for k in ('fisher','bonferroni','predictive_e')};cnt=0
for _ in range(80):
 M=rng.integers(3,8,size=4);m=np.array([rng.integers(1,N+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);pc=np.array([1,0,0,1]);ns=np.array([M[:2].sum()+2,M[2:].sum()+2]);q=rng.uniform(.01,.99,4);t=(K[2:].sum()+1)/ns[1]-(K[:2].sum()+1)/ns[0]
 fail=dict.fromkeys(worst,0.)
 for x in itertools.product(*[range(max(0,n+k-N),min(n,k)+1) for N,n,k in zip(M,m,K)]):
  p=np.prod([hypergeom.pmf(s,N,k,n) for N,k,n,s in zip(M,K,m,x)]);ci=intervals(M,m,x,ns,pc,q)
  for lab,(l,u) in ci.items():
   if not l-1e-12<=t<=u+1e-12:fail[lab]+=p
  cnt+=1
 for lab,v in fail.items():worst[lab]=max(worst[lab],v)
# exact projection vs exhaustive arbitrary log-score arrays
err=0.
for _ in range(150):
 scores=[rng.normal(size=int(rng.integers(2,7))) for h in range(4)];th=rng.normal();ns=np.array([sum(len(a)-1 for a in scores[:2])+2,sum(len(a)-1 for a in scores[2:])+2]);pc=[1,0,0,1]
 vals=[(k[2]+k[3]+1)/ns[1]-(k[0]+k[1]+1)/ns[0] for k in itertools.product(*[range(len(a)) for a in scores]) if sum(a[j] for a,j in zip(scores,k))>=th]
 exact=(min(vals),max(vals)) if vals else (-1.,1.);err=max(err,max(abs(np.array(project(scores,th,ns,pc))-exact)))
assert err<1e-12 and all(v<=.05+1e-10 for v in worst.values())
print(dict(enumerated_outcomes=cnt,worst_noncoverage=worst,max_projection_error=err))
