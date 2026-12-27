import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'round4'))
from exact_joint_ci import intervals
from fast_controls import strict_intervals
import numpy as np
rng=np.random.default_rng(2627)
# Reproduce prior oracle's RNG stream for numerical parity trial inputs.
for i in range(400):
 M=rng.integers(4,32,4); m=np.array([rng.integers(1,min(N,12)+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);q=rng.uniform(.01,.99,4)
for i in range(300):
 s=[rng.normal(size=int(rng.integers(2,8))) for h in range(4)];th=rng.normal()
par=0.
for _ in range(100):
 M=rng.integers(3,45,4);m=np.array([rng.integers(1,N+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);x=rng.hypergeometric(K,M-K,m);q=rng.uniform(.01,.99,4)
 ns=np.array([M[:2].sum()+2,M[2:].sum()+2]);pc=np.array([1,0,1,0])
 a=intervals(M,m,x,ns,pc,q);b=strict_intervals(M,m,x,ns,pc,q)
 par=max(par,max(max(abs(np.array(v)-b[k])) for k,v in a.items()))
assert par<1e-12
print('baseline parity 100 max abs error',par)
