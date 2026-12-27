import numpy as np,pandas as pd,hashlib,json,sys
from pathlib import Path
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
ROOT=Path(__file__).resolve().parent
def cov(x): return np.cov(x.T).reshape(x.shape[1],x.shape[1])
def stats(theta,X,y,p,U,pU,use=True):
    n,N=len(y),len(pU)
    H=(X.T@X+U.T@U)/(n+N) if use else X.T@X/n
    G=X*(X@theta-y)[:,None]
    P=X*(X@theta-p)[:,None]
    Q=U*(U@theta-pU)[:,None] if use else np.zeros(U.shape)
    return G,P,Q,np.linalg.inv(H)
def tune(G,P,Q,H):
    n,N=len(G),len(Q)
    a=G-G.mean(0); b=P-P.mean(0)
    C=(a.T@b+b.T@a)/n
    V=cov(np.vstack([P,Q]))
    l=np.trace(H@C@H)/(2*(1+n/N)*np.trace(H@V@H))
    return float(np.clip(l,0,1))
def ppi_point(X,y,p,U,pU,l):
    n,N=len(y),len(pU)
    H=(1-l)*(X.T@X)/n+l*(U.T@U)/N
    return np.linalg.solve(H,X.T@y/n+l*(U.T@pU/N-X.T@p/n))
def ppi(X,y,p,U,pU,l=None):
    if l is None:
        theta=np.linalg.solve(X.T@X/len(y),X.T@y/len(y)+U.T@pU/len(pU)-X.T@p/len(y))
        l=tune(*stats(theta,X,y,p,U,pU))
        l=tune(*stats(ppi_point(X,y,p,U,pU,l),X,y,p,U,pU))
    theta=ppi_point(X,y,p,U,pU,l)
    G,P,Q,H=stats(theta,X,y,p,U,pU,l!=0)
    var=H@(cov(G-l*P)+len(y)/len(pU)*cov(l*Q))@H
    return theta[0],np.sqrt(var[0,0]/len(y))
def xy(X,y):
    theta=np.linalg.lstsq(X,y,rcond=None)[0]
    G=X*(X@theta-y)[:,None];H=np.linalg.inv(X.T@X)
    var=H@G.T@G@H
    return theta[0],np.sqrt(var[0,0])
def reppi(X,y,p,U,pU,split):
    n,N=len(y),len(pU);r=n/N
    # Author sample_split; OLS, linear recalibration, three crossfit folds.
    a,b,c=split
    estimates=[]; L=[]; UL=[]; idx=[]
    for i,j,k in [(a,b,c),(b,c,a),(c,a,b)]:
        theta=np.linalg.lstsq(X[i],y[i],rcond=None)[0]
        lr=LinearRegression().fit(np.column_stack([X[j],p[j]]),y[j])
        def grad(A,z):
            pred=lr.predict(np.column_stack([A,z]))
            return A*(A@theta-pred)[:,None]/(1+r)
        g=grad(X[k],p[k]);u=grad(U,pU)
        score=X[k]*(X[k]@theta-y[k])[:,None]
        C=cov(np.column_stack([score,g]))
        M=C[:2,2:]@np.linalg.inv(C[2:,2:])/(1+len(k)/N)
        E=np.linalg.solve(X[k].T@X[k]/len(k),X[k].T@y[k]/len(k)+M@(g.mean(0)-u.mean(0)))
        estimates.append(E);L.append(g@M.T);UL.append(u@M.T);idx.append(k)
    est=np.mean(estimates,axis=0)
    G,_,_,H=stats(est,X,y,p,U,pU)
    V=H@(cov(G[np.concatenate(idx)]-np.concatenate(L))+r*cov(np.mean(UL,axis=0)))@H
    return est[0],np.sqrt(V[0,0]/n)
def finite(y,p,g,s,u):
    out=[]
    for h in (0,1):
        sh=s[g[s]==h]; uh=u[g[u]==h]; N=len(sh)+len(uh);n=len(sh);k=n-1
        assert k>=2
        a=y[sh];b=p[sh];c=p[uh]; v=np.var(p[g==h],ddof=1)
        l=np.clip(np.cov(a,b)[0,1]/v,0,2)
        ll=np.clip(((a*b).sum()-a*b-(a.sum()-a)*(b.sum()-b)/k)/(k-1)/v,0,2)
        ss=(N-n)/N
        est=a.mean()+ss*np.mean(ll*(c.mean()-b))
        plugin=a.mean()+ss*l*(c.mean()-b.mean())
        se0=np.var(a,ddof=1)*ss/n
        se=np.var(a-l*b,ddof=1)*ss/n
        out.append((a.mean(),plugin,est,se0,se))
    A,B=out
    return {'Finite-XY':(B[0]-A[0],np.sqrt(A[3]+B[3])),'Finite-plugin':(B[1]-A[1],np.sqrt(A[4]+B[4])),'Finite-LOO':(B[2]-A[2],np.sqrt(A[4]+B[4]))}
def run():
    np.random.seed(1)
    data=pd.read_csv(ROOT/'official/text_data/Polite_data.csv').sample(frac=1).reset_index(drop=True).dropna()
    g=data.to_numpy()[:,4].astype(int); assert set(g)=={0,1}
    X=np.column_stack([g,np.ones(len(g))]);N=len(g)
    y0=data['Normalized Score'].to_numpy(float);p0=data['gpt_score'].to_numpy(float)
    y1=data['Politeness'].to_numpy(float);p1=(p0-1)/24
    assert N==5512 and set(np.unique(y1))=={0.,1.}
    rows=[]
    for bi,f in enumerate(np.linspace(.10,.30,30)):
      n=int(f*N)
      for j in range(50):
        s=np.random.choice(N,n,replace=False);u=np.setdiff1d(np.arange(N),s)
        rng=np.random.RandomState(830001+bi*50+j)
        ix=rng.permutation(n);split=(ix[:n//3],ix[n//3:2*n//3],ix[2*n//3:])
        for outcome,y,p in [('original-continuous',y0,p0),('binary-adaptation',y1,p1)]:
          Xs=X[s];Xu=X[u];ys=y[s];ps=p[s];pu=p[u]
          truth=y[g==1].mean()-y[g==0].mean()
          methods={'XY-only':xy(Xs,ys),'PPI':ppi(Xs,ys,ps,Xu,pu,1),'PPI++':ppi(Xs,ys,ps,Xu,pu),'RePPI-linear':reppi(Xs,ys,ps,Xu,pu,split),**finite(y,p,g,s,u)}
          ah=hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()
          for m,(v,se) in methods.items():
            for alpha in (.1,.05):
                half=norm.ppf(1-alpha/2)*se;lo=v-half;hi=v+half
                rows.append(dict(outcome=outcome,method=m,budget_index=bi,n=n,trial=j,alpha=alpha,estimate=v,truth=truth,se=(v-truth)**2,ae=abs(v-truth),error=v-truth,width=2*half,hit=int(lo<=truth<=hi),lo=lo,hi=hi,group1_n=int(g[s].sum()),audit_hash=ah))
      print(bi,n,flush=True)
    D=pd.DataFrame(rows);D.to_csv(ROOT/'results/politeness_records.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    S=D.groupby(['outcome','alpha','n','method'])[['se','ae','error','width','hit']].mean().reset_index();S.to_csv(ROOT/'results/politeness_budget.csv',index=False)
    A=S.groupby(['outcome','alpha','method'])[['se','ae','error','width','hit']].mean().reset_index();A.to_csv(ROOT/'results/politeness_summary.csv',index=False);print(A.to_string(index=False))
if __name__=='__main__':run()
