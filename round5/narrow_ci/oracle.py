import numpy as np,itertools
from scipy.stats import hypergeom,gamma
from directional import score_weights,exp_weights_critical,endpoint
from fast_controls import strict_intervals
rng=np.random.default_rng(2627);out=[];total=0
for i in range(400):
 M=rng.integers(4,32,4);m=np.array([rng.integers(1,min(N,12)+1) for N in M]);K=np.array([rng.integers(N+1) for N in M]);q=rng.uniform(.01,.99,4)
 ns=np.array([M[:2].sum()+2,M[2:].sum()+2]);a=np.sqrt(score_weights(M,m,ns,q))
 th=exp_weights_critical(a,.025)
 p=[];lo=[];hi=[]
 for h,(N,n,k,w) in enumerate(zip(M,m,K,a)):
  x=np.arange(max(0,n+k-N),min(n,k)+1)
  p.append(hypergeom.pmf(x,N,k,n))
  c=hypergeom.logcdf(x,N,k,n);s=hypergeom.logsf(x-1,N,k,n)
  l,r=(c,s) if h<2 else (s,c)
  lo.append(-w*l);hi.append(-w*r)
 P=np.einsum('i,j,k,l->ijkl',*p);assert abs(P.sum()-1)<1e-9
 L=np.ix_(*lo);U=np.ix_(*hi);l=sum(L);u=sum(U)
 p_l=float(P[l>th+1e-10].sum());p_u=float(P[u>th+1e-10].sum())
 out.append((p_l,p_u,float(P[(l>th+1e-10)|(u>th+1e-10)].sum())))
 total+=P.size
assert np.max(np.array(out)[:,:2])<=.025+1e-10 and np.max(np.array(out)[:,2])<=.05+1e-10
print('oracle frames=400 total outcomes=',total,'worst lower upper joint=',np.max(out,axis=0))
ep=0.
for _ in range(300):
 s=[rng.normal(size=int(rng.integers(2,8))) for h in range(4)];M=[len(z)-1 for z in s]
 ns=np.array([sum(M[:2])+2,sum(M[2:])+2]);pc=[1,0,1,0];th=rng.normal()
 v=[(k[2]+k[3]+1)/ns[1]-(k[0]+k[1]+1)/ns[0] for k in itertools.product(*[range(len(z)) for z in s]) if sum(z[j] for z,j in zip(s,k))>=th]
 a=(min(v),max(v)) if v else (-1.,1.);b=(endpoint(s,th,ns,pc,'lo'),endpoint(s,th,ns,pc,'hi'))
 ep=max(ep,max(abs(np.array(a)-b)))
assert ep<1e-12
print('projection checks 300 max abs error',ep)
print('equal weight critical error',max(abs(exp_weights_critical(np.ones(i),.025)-gamma.ppf(.975,i)) for i in (1,2,3,4)))
