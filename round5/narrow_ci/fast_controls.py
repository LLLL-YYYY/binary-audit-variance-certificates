import numpy as np
from scipy.stats import hypergeom,chi2,binom
from directional import safe_logcdf,safe_logsf,endpoint,weighted_directional,directional
def strict_intervals(M,m,x,ns,pc,qbar,alpha=.05):
    lp=[];scores=[];Q=[];bounds=[]
    for N,n,s,q in zip(M,m,x,qbar):
        K=np.arange(N+1)
        a=np.minimum(0,np.log(2)+np.minimum(safe_logcdf(s,N,K,n),safe_logsf(s-1,N,K,n)))
        lp.append(a)
        scores.append(hypergeom.logpmf(s,N,K,n))
        Q.append(np.logaddexp(np.log(.5)+binom.logpmf(s,n,np.clip(q,.001,.999)),np.log(.5)-np.log(n+1)))
        valid=np.flatnonzero(a>=np.log(alpha/len(M))-1e-12)
        bounds.append((int(valid.min()),int(valid.max())) if len(valid) else (0,N))
    L=np.array([i[0] for i in bounds])+pc;U=np.array([i[1] for i in bounds])+pc
    bonf=(sum(L[2:])/ns[1]-sum(U[:2])/ns[0],sum(U[2:])/ns[1]-sum(L[:2])/ns[0])
    th_f=-chi2.ppf(1-alpha,df=2*len(M))/2;th_e=np.log(alpha)+sum(Q)
    f=(endpoint(lp,th_f,ns,pc,'lo'),endpoint(lp,th_f,ns,pc,'hi'))
    e=(endpoint(scores,th_e,ns,pc,'lo'),endpoint(scores,th_e,ns,pc,'hi'))
    return {'fisher':f,'bonferroni':bonf,'predictive_e':e,'directional':directional(M,m,x,ns,pc,alpha),'weighted_directional':weighted_directional(M,m,x,ns,pc,qbar,alpha,power=.5)}
