"""Frozen round-3 source-probability design and compatible-fiber averaging, on untouched frames."""
import sys,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'round3'));sys.path.insert(0,str(P.parent))
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,ExtraTreesRegressor
from run_round3 import source_candidates,gpredict,var,allocation,EPS
from risk import source_probability
from swap_rb_source import decision,value,local_average
from run_design import estimate
from fresh4 import new4
from exact_joint_ci import intervals
from concurrent.futures import ThreadPoolExecutor
CACHE={}
def run(task):
 name,X,y,xgroup,model,seed=task
 ix=np.random.default_rng(seed).permutation(len(y));tr,cal,te=np.split(ix,[int(.43*len(ix)),int(.65*len(ix))])
 ttall=(xgroup>np.median(xgroup[tr])).astype(int)
 scaler=StandardScaler().fit(X[tr]);xt,xc,xe=[scaler.transform(X[i]) for i in (tr,cal,te)]
 mdl={'Ridge':lambda:Ridge(alpha=50.),'RF':lambda:RandomForestRegressor(n_estimators=40,max_depth=6,random_state=seed,n_jobs=1),'GBR':lambda:GradientBoostingRegressor(n_estimators=50,max_depth=3,random_state=seed,learning_rate=.05)}[model]().fit(xt,y[tr])
 pc,pt=mdl.predict(xc),mdl.predict(xe);C,T=source_candidates(xt,y[tr],xc,y[cal],xe,pc,pt,seed,(name,seed))
 gc=np.empty_like(pc)
 for a,b in KFold(5,shuffle=True,random_state=seed).split(pc):gc[b]=gpredict(pc[a],y[cal][a],pc[b])
 C[:,0]=gc;qs,qt=source_probability(C,T,y[cal],seed)
 key=(name,seed)
 if key not in CACHE:
  err=y[cal]-C[:,6]
  for arm in (0,1):
   mask=ttall[cal]==arm
   if mask.any():err[mask]-=err[mask].mean()
  sq=err**2;rc=np.zeros(len(pc))
  for fit,val in KFold(3,shuffle=True,random_state=seed+37).split(pc):
   rr=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=8,max_features=.8,random_state=seed,n_jobs=1).fit(xc[fit],sq[fit])
   rc[val]=rr.predict(xc[val])
  rt=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=8,max_features=.8,random_state=seed,n_jobs=1).fit(xc,sq).predict(xe)
  CACHE[key]=(rc,rt)
 rc,rt=CACHE[key];out=[]
 for scenario in ('IID','Selected'):
  keep=np.ones(len(te),bool) if scenario=='IID' else (ttall[te]==0)|((ttall[te]==1)&(pt>=np.quantile(pc[ttall[cal]==1],.35))) if np.any(ttall[cal]==1) else np.ones(len(te),bool)
  ids=te[keep];tt=ttall[ids];yy=y[ids];p=pt[keep];q=qt[keep];ns=np.array([(tt==t).sum() for t in (0,1)])
  if min(ns)<12:continue
  B=min(len(p),max(24,int(np.ceil(.2*len(p)))))
  def scheme(s0,s):
   groups=[];vv=[];weights=[]
   for arm in (0,1):
    ii=np.flatnonzero(tt==arm);ii=ii[np.argsort(s[ii],kind='stable')]
    for z in np.array_split(ii,2):
     mask=(ttall[cal]==arm)&(s0>=s[z].min())&(s0<=s[z].max())
     if mask.sum()<5:mask=ttall[cal]==arm
     if mask.sum()<2:mask=np.ones(len(s0),bool)
     groups.append(z);vv.append(max(var(y[cal][mask]-C[mask,6]),EPS));weights.append(len(z)/len(ii))
   caps=np.array(list(map(len,groups)));v=np.array(vv)*np.array(weights)**2
   m=allocation(v,caps,B)
   return np.sum(v*(1/m-1/caps)),groups
  score,gs=scheme(pc,p);risk,gr=scheme(rc,rt[keep]);groups=gr if risk<score else gs;scheme_name='risk' if risk<score else 'score'
  pilot=[];orders=[]
  for h,z in enumerate(groups):
   z=np.random.default_rng(np.random.SeedSequence([seed,h,193])).permutation(z);k=min(len(z)-2,max(3,int(round(.30*B*len(z)/len(p)))));pilot.append(z[:k]);orders.append(z[k:])
  M=np.array(list(map(len,orders)));B2=B-sum(map(len,pilot))
  if B2<8:continue
  weights=M/ns[np.arange(4)//2];pi=np.concatenate(pilot);obs=np.full(len(p),np.nan);obs[pi]=yy[pi]
  gp,m,rem=decision(q,groups,pilot,obs,B2,weights)
  sec=[z[:n] for z,n in zip(orders,m)];aq=np.concatenate(sec);obs[aq]=yy[aq]
  S=[np.sort(np.r_[a,b]) for a,b in zip(pilot,sec)]
  base=value(gp,m,groups,pilot,rem,obs,S);orig,half,ev=estimate(obs,p,gp,groups,pilot,orders,m,'Cal');assert abs(base-orig)<1e-10
  rb,lb,fiber,num=local_average(q,groups,pilot,obs,S,B2,weights,m,base)
  scale=max(yy.std(),1e-8);truth=yy[tt==1].mean()-yy[tt==0].mean()
  tv=sum(weights[h]**2*(1/m[h]-1/M[h])*var(yy[z]-gp[z]) for h,z in enumerate(orders))
  ci=intervals(M,m,[int(obs[a].sum()) for a in sec],ns,np.array([int(obs[a].sum()) for a in pilot]),[q[z].mean() for z in rem])
  row=dict(dataset=name,model=model,seed=seed,scenario=scenario,scheme=scheme_name,N=len(p),budget=B,pilot=len(pi),allocation=';'.join(map(str,m)),truth=truth,base=base,rb=rb,nSE_base=((base-truth)/scale)**2,nSE_rb=((rb-truth)/scale)**2,nMAE_base=abs(base-truth)/scale,nMAE_rb=abs(rb-truth)/scale,cond_var=tv/scale**2,gain_lower=lb/scale**2,fiber=fiber,fiber_checks=num,strict=int(lb>1e-16),welch_hit=int(abs(base-truth)<=half),welch_width=2*half/scale,target_hash=hashlib.sha256(ids.tobytes()).hexdigest(),audit_ids=';'.join(map(str,ids[np.r_[pi,aq]])))
  for lab,(l,u) in ci.items():row.update({lab+'_lo':l,lab+'_hi':u,lab+'_hit':int(l-1e-12<=truth<=u+1e-12),lab+'_width':(u-l)/scale})
  out.append(row)
 return out
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--part',type=int,default=0);ap.add_argument('--parts',type=int,default=1);a=ap.parse_args()
 out=[]
 for n,X,y,g in list(new4())[a.part::a.parts]:
  jobs=[(n,X,y,g,m,s) for m in ('Ridge','RF','GBR') for s in range(1010,1020)]
  with ThreadPoolExecutor(3) as p:
   for r in p.map(run,jobs):out.extend(r)
  print(n,len(out),flush=True);pd.DataFrame(out).to_csv(P/'results'/f'confirm_{a.part}.csv',index=False)
