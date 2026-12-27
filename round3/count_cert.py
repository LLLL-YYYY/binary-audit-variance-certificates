"""Exact binary count confidence region and joint variance contrast support."""
import numpy as np
from scipy.stats import hypergeom
def count_bounds(N,n,x,alpha):
    if n==0:return 0,N
    K=np.arange(x,N-n+x+1)
    ok=(hypergeom.sf(x-1,N,K,n)>alpha/2)&(hypergeom.cdf(x,N,K,n)>alpha/2)
    a=K[ok]
    return (int(a.min()-x),int(a.max()-x)) if len(a) else (0,N-n)
def prefix_support(w, bins=None):
    if bins is None:
        return np.vstack([np.zeros(w.shape[1]),np.cumsum(np.sort(w,axis=0)[::-1],axis=0)]),0
    base=np.zeros(w.shape[1]);free=[];lo=0
    for idx,L,U in bins:
        sorted_w=np.sort(w[idx],axis=0)[::-1]
        base+=sorted_w[:L].sum(0);lo+=L
        free.append(sorted_w[L:U])
    free=np.concatenate(free,axis=0)
    return np.vstack([base,base+np.cumsum(np.sort(free,axis=0)[::-1],axis=0)]),lo

def support_table(G,g0,b,weight,L,U,B,lower=2,bins=None):
    """cost[m,j] exact max of variance difference, among binary labelings with count in [L,U].
    For fixed count, linear term maximized by largest K coefficients. All models may be pilot-dependent.
    """
    M,J=G.shape;ref=G[:,g0];r=1/b-1/M
    K=np.arange(L,U+1)
    C=np.full((min(M,B)+1,J),np.inf)
    sums=G.sum(0);sq=(G*G).sum(0);s0=sums[g0];q0=sq[g0]
    for m in range(lower,min(M,B)+1):
        a=1/m-1/M
        # Shape M x J, each column ordered independently for worst binary labeling
        w=-2*(a*G-r*ref[:,None])
        pref,offset=prefix_support(w,bins)
        base=(a-r)*K[:,None]+a*sq-r*q0-(a*(K[:,None]-sums)**2-r*(K[:,None]-s0)**2)/M
        C[m]=weight**2*np.max(base+pref[K-offset],axis=0)/(M-1)
    C[b,g0]=0.
    return C
def optimize(costs,B,basealloc,basechoice):
    H=len(costs);v=np.full(B+1,np.inf);v[0]=0.;back=[]
    for C in costs:
        jbest=np.argmin(C,axis=1);c=C[np.arange(len(C)),jbest]
        u=np.full(B+1,np.inf);bk=np.full((B+1,2),-1,int)
        for m in range(2,min(len(c)-1,B)+1):
            z=v[:B+1-m]+c[m];ix=np.flatnonzero(z<u[m:])
            u[ix+m]=z[ix];bk[ix+m]=[m,jbest[m]]
        v=u;back.append(bk)
    if not np.isfinite(v[B]) or v[B]>=-1e-12:return np.array(basealloc),np.array(basechoice),0.
    m=[];j=[];k=B
    for h in reversed(range(H)):
        a,b=back[h][k];m.append(a);j.append(b);k-=a
    return np.array(m[::-1]),np.array(j[::-1]),float(v[B])
def count_region(idx,i,z,yp,pre_score,alpha):
    # SRS inside each fixed source-score bin conditional on its observed pilot count.
    # Global and bin intervals share alpha; the joint region admits any pilot-adaptive predictor.
    L,U=count_bounds(len(idx),len(i),int(yp[i].sum()),alpha/2)
    order=idx[np.argsort(pre_score[idx],kind="stable")]
    bins=[]
    for band in np.array_split(order,2):
        ip=i[np.isin(i,band)];iz=np.flatnonzero(np.isin(z,band))
        a,b=count_bounds(len(band),len(ip),int(yp[ip].sum()),alpha/4)
        bins.append((iz,a,b))
    L=max(L,sum(a for _,a,b in bins));U=min(U,sum(b for _,a,b in bins))
    if L>U:
        # Empty confidence set: conservative deterministic fallback.
        return 0,len(z),None
    return L,U,bins

def projection_candidate(G,g0,L,U,bins):
    # Robust line search along every candidate minus baseline. Uniform count region
    # supports continuous coefficients; this is not one of a fixed finite list of gains.
    ref=G[:,g0];D=G-ref[:,None];D-=D.mean(0)
    K=np.arange(L,U+1)
    hi,o=prefix_support(D,bins);lo,o2=prefix_support(-D,bins)
    d=(D*ref[:,None]).sum(0)
    cvhi=(hi[K-o].max(0)-d)/(len(G)-1)
    cvlo=(-lo[K-o2].max(0)-d)/(len(G)-1)
    vv=(D*D).sum(0)/(len(G)-1)
    cv=np.where(cvlo>0,cvlo,np.where(cvhi<0,cvhi,0))
    theta=np.clip(cv/np.maximum(vv,1e-15),-1,1)
    obj=theta*theta*vv-2*theta*cv
    j=int(np.argmin(obj))
    return ref+theta[j]*(G[:,j]-ref)

def exact_certificate(G,groups,pilot,orders,yp,weights,B,basealloc,basechoice,pre_score,alpha=.05):
    bounds=[count_region(idx,i,z,yp,pre_score,alpha/len(groups)) for idx,i,z in zip(groups,pilot,orders)]
    # Improve guard with continuous minimax line search along candidate directions.
    new=np.zeros(len(G))
    for h,z in enumerate(orders):
        new[z]=projection_candidate(G[z],basechoice[h],*bounds[h])
    # Only remaining units enter the predictor total and sample residual. Pilot values irrelevant for guard.
    G=np.column_stack([G,new])
    costs=[support_table(G[z],basechoice[h],basealloc[h],weights[h],bounds[h][0],bounds[h][1],B-2*(len(groups)-1),bins=bounds[h][2]) for h,z in enumerate(orders)]
    a,j,ub=optimize(costs,B,basealloc,basechoice)
    return G,a,j,ub,bounds
