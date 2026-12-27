"""Allocation-preserving local Rao-Blackwellization of the locked transport design.
Supplementary, post-lock: never changes the primary finite-frame comparison.
"""
import itertools,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from run_round3 import source_candidates,allocation,gpredict,var,EPS
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.model_selection import KFold
from risk import source_probability,calibrate
from new_data import new
from run_design import estimate

def fast_alloc(a,caps,B):
    m=np.full(len(caps),2,dtype=int);v=[];hh=[]
    for h,c in enumerate(caps):
        k=np.arange(2,c);v.extend(a[h]/(k*(k+1)));hh.extend([h]*len(k))
    ix=np.argsort(-np.asarray(v),kind='stable')[:B-m.sum()]
    return m+np.bincount(np.asarray(hh,dtype=int)[ix],minlength=len(m))

def decision(qt,groups,pilot,yp,B,weights):
    orders=[z[~np.isin(z,i)] for z,i in zip(groups,pilot)]
    q,_=calibrate(qt,qt,groups,pilot,yp)
    r=np.array([(12*np.mean(q[z]*(1-q[z]))+np.sum((yp[i]-q[i])**2))/(12+len(i)) for z,i in zip(orders,pilot)])
    m=fast_alloc(weights**2*r,np.array(list(map(len,orders))),B)
    return q,m,orders

def value(q,m,groups,pilot,orders,obs,S):
    est=0.
    for h,(z,i,remaining,s,k) in enumerate(zip(groups,pilot,orders,S,m)):
        a=s[~np.isin(s,i)]
        assert len(a)==k
        w=(1 if h>=2 else -1)/sum(len(v) for v in groups[2*(h//2):2*(h//2)+2])
        est+=w*(obs[i].sum()+q[remaining].sum()+len(remaining)*(obs[a]-q[a]).mean())
    return est

def local_average(qt,groups,pilot,obs,S,B,weights,m,base,blocksize=6):
    # Choose each block using only audited union and its outcomes, not pilot membership.
    means=[];vars=[];sizes=[];checks=0
    for h,s in enumerate(S):
        # deterministic label-balanced alternating order, ties by fixed ID.
        p0=np.sort(s[obs[s]==0]);p1=np.sort(s[obs[s]==1])
        block=[]
        for a,b in itertools.zip_longest(p0,p1):
            if a is not None:block.append(a)
            if b is not None:block.append(b)
            if len(block)>=blocksize:break
        block=np.array(block[:blocksize],int)
        outside=pilot[h][~np.isin(pilot[h],block)];k=len(pilot[h])-len(outside)
        results=[]
        for c in itertools.combinations(block,k):
            ap=list(pilot);ap[h]=np.sort(np.r_[outside,np.asarray(c,int)])
            qp,mp,zp=decision(qt,groups,ap,obs,B,weights)
            if not np.array_equal(mp,m):continue
            results.append(value(qp,mp,groups,ap,zp,obs,S))
        assert results and np.min(np.abs(np.array(results)-base))<1e-8
        means.append(np.mean(results));vars.append(np.var(results));sizes.append(len(results));checks+=len(results)
    return np.mean(means),np.mean(vars),np.mean(sizes),checks

def run():
    # Same frozen new datasets; 10 fixed RF cases per scenario, replay actual audit IDs.
    P=Path(__file__).parent/'results'
    files=sorted(P.glob('confirm_[0-9].csv'))
    x=pd.concat([pd.read_csv(f) for f in files])
    x=x[(x.method=='Adaptive-Transport-risk')&(x.model=='RF')]
    out=[]
    for name,X,y,xgroup in new():
        xx=x[x.dataset==name]
        if not len(xx):continue
        for seed,rs in xx.groupby('seed'):
            rg=np.random.default_rng(seed);ix=rg.permutation(len(y));n=len(ix)
            tr,cal,te=np.split(ix,[int(.43*n),int(.65*n)])
            ttall=(xgroup>np.median(xgroup[tr])).astype(int)
            sc=StandardScaler().fit(X[tr]);xt,xc,xe=[sc.transform(X[i]) for i in (tr,cal,te)]
            mdl=RandomForestRegressor(n_estimators=40,max_depth=6,random_state=seed,n_jobs=1).fit(xt,y[tr])
            pc,pt=mdl.predict(xc),mdl.predict(xe)
            C,T=source_candidates(xt,y[tr],xc,y[cal],xe,pc,pt,seed,(name,seed))
            gc=np.empty_like(pc)
            for a,b in KFold(5,shuffle=True,random_state=seed).split(pc):gc[b]=gpredict(pc[a],y[cal][a],pc[b])
            C[:,0]=gc;qs,qt=source_probability(C,T,y[cal],seed)
            err=y[cal]-C[:,6]
            for arm in (0,1):
                mask=ttall[cal]==arm
                if mask.any():err[mask]-=err[mask].mean()
            from sklearn.ensemble import ExtraTreesRegressor
            rt=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=8,max_features=.8,random_state=seed,n_jobs=1).fit(xc,err**2).predict(xe)
            for row in rs.itertuples():
                keep=np.ones(len(te),bool) if row.scenario=='IID' else (ttall[te]==0)|((ttall[te]==1)&(pt>=np.quantile(pc[ttall[cal]==1],.35)))
                ids=te[keep];assert hashlib.sha256(ids.tobytes()).hexdigest()==row.target_hash
                tt=ttall[ids];p=pt[keep];score=p if row.scheme=='score' else rt[keep];qt2=qt[keep]
                groups=[]
                for arm in (0,1):
                    z=np.flatnonzero(tt==arm);groups.extend(np.array_split(z[np.argsort(score[z],kind='stable')],2))
                m=np.array(list(map(int,row.allocation.split(';'))));B=row.budget
                k=np.array([min(len(z)-2,max(3,int(round(.30*B*len(z)/len(ids))))) for z in groups])
                idmap={a:i for i,a in enumerate(ids)};audit=np.array([idmap[int(a)] for a in row.audit_ids.split(';')])
                pilot=np.split(audit[:row.pilot],np.cumsum(k)[:-1]);second=np.split(audit[row.pilot:],np.cumsum(m)[:-1])
                S=[np.sort(np.r_[i,j]) for i,j in zip(pilot,second)]
                assert all(np.isin(s,z).all() for s,z in zip(S,groups))
                obs=np.full(len(ids),np.nan);obs[audit]=y[ids[audit]]
                w=np.array([(len(z)-len(i))/np.sum(tt==h//2) for h,(z,i) in enumerate(zip(groups,pilot))])
                q,mm,orders=decision(qt2,groups,pilot,obs,B-row.pilot,w)
                assert np.array_equal(m,mm),(name,seed,row.scenario,m,mm)
                base=value(q,m,groups,pilot,orders,obs,S);assert abs(base-row.estimate)<1e-9
                est,benefit,fib,nchecks=local_average(qt2,groups,pilot,obs,S,B-row.pilot,w,m,base)
                scale=max(y[ids].std(),1e-8)
                out.append(dict(dataset=name,seed=seed,scenario=row.scenario,baseline=base,rb=est,truth=row.target,nSE_base=((base-row.target)/scale)**2,nSE_rb=((est-row.target)/scale)**2,variance_gain_lower_observation=benefit/scale**2,mean_fiber=fib,fiber_checks=nchecks,audit_budget=B,strict=int(benefit>1e-16),target_hash=row.target_hash,audit_ids=row.audit_ids))
        pd.DataFrame(out).to_csv(P/'symmetrization.csv',index=False);print(name,len(out),flush=True)

if __name__=='__main__':run()
