"""Deterministic confidence projection for four binary strata."""
import numpy as np
from scipy.stats import hypergeom, chi2
from scipy.linalg import expm
from scipy.optimize import brentq

def safe_logcdf(x,N,K,n):
    p=hypergeom.cdf(x,N,K,n)
    with np.errstate(divide='ignore'): out=np.log(p)
    tiny=(p<1e-280)
    if np.any(tiny):out[tiny]=hypergeom.logcdf(x,N,K[tiny],n)
    return out

def safe_logsf(x,N,K,n):
    p=hypergeom.sf(x,N,K,n)
    with np.errstate(divide='ignore'): out=np.log(p)
    tiny=(p<1e-280)
    if np.any(tiny):out[tiny]=hypergeom.logsf(x,N,K[tiny],n)
    return out

def maxplus(a,b):
    out=np.full(len(a)+len(b)-1,-np.inf)
    for i,v in enumerate(a):
        if np.isfinite(v):out[i:i+len(b)]=np.maximum(out[i:i+len(b)],v+b)
    return out

def endpoint(scores,th,ns,pc,side):
    a=maxplus(scores[0],scores[1]);b=maxplus(scores[2],scores[3])
    order=np.argsort(-b,kind="stable")
    vals=b[order]; ids=np.minimum.accumulate(order) if side=='lo' else np.maximum.accumulate(order)
    j=np.searchsorted(-vals,a-th+2e-12,side='right')-1
    ok=(j>=0)&np.isfinite(a)
    if not np.any(ok):return -1. if side=='lo' else 1.
    i=np.flatnonzero(ok); jj=ids[j[ok]]
    contrasts=(jj+sum(pc[2:]))/ns[1]-(i+sum(pc[:2]))/ns[0]
    return float(contrasts.min() if side=='lo' else contrasts.max())

def score_weights(M,m,ns,qbar):
    M=np.asarray(M,float);m=np.asarray(m,float);ns=np.asarray(ns,float)
    q=np.clip(np.asarray(qbar,float),.1,.9)
    a=M/ns[np.arange(4)//2]*np.sqrt(np.maximum(0,1/m-1/M)*q*(1-q)*M/np.maximum(1,M-1))
    if np.linalg.norm(a)==0:return np.ones(4)/2
    return a/np.linalg.norm(a)

def exp_weights_critical(a,alpha):
    a=np.asarray(a,float);a=a[a>0];d=len(a)
    T=np.diag(-1/a)+np.diag(1/a[:-1],1)
    def f(x):return expm(T*x)[0].sum()-alpha
    hi=np.sum(a)*(-np.log(alpha)+2)
    return brentq(f,0,hi,xtol=1e-10)+1e-9

def directional(M,m,x,ns,pc,alpha=.05):
    lo=[];hi=[]
    for h,(N,n,s) in enumerate(zip(M,m,x)):
        K=np.arange(N+1)
        lc=safe_logcdf(s,N,K,n);ls=safe_logsf(s-1,N,K,n)
        possible=(K>=s)&(K<=N-n+s)
        a,b=(lc,ls) if h<2 else (ls,lc)
        lo.append(np.where(possible,a,-np.inf));hi.append(np.where(possible,b,-np.inf))
    threshold=-chi2.ppf(1-alpha/2,2*len(M))/2
    return endpoint(lo,threshold,ns,pc,"lo"),endpoint(hi,threshold,ns,pc,"hi")

def weighted_directional(M,m,x,ns,pc,qbar,alpha=.05,power=.5):
    a=score_weights(M,m,ns,qbar)**power
    threshold=-exp_weights_critical(a,alpha/2)
    lo=[];hi=[]
    for h,(N,n,s) in enumerate(zip(M,m,x)):
        K=np.arange(N+1)
        lc=safe_logcdf(s,N,K,n);ls=safe_logsf(s-1,N,K,n)
        possible=(K>=s)&(K<=N-n+s)
        l,r=(lc,ls) if h<2 else (ls,lc)
        lo.append(np.where(possible,a[h]*l if a[h]>0 else 0.,-np.inf));hi.append(np.where(possible,a[h]*r if a[h]>0 else 0.,-np.inf))
    return endpoint(lo,threshold,ns,pc,"lo"), endpoint(hi,threshold,ns,pc,"hi")
