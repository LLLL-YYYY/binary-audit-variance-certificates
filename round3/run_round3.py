"""Fixed-budget joint risk selection and allocation, second-round development.
Source OOF calibration and target pilot are the only outcome inputs to selection.
Controls adapted to identical conditional finite-population design, not literal original experiments.
"""
import sys,os,hashlib,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from run_design import datasets,allocation,gpredict,estimate
from additional import ds
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"round2"))
from bounded import covariance_bounds,solve_projection
from risk import source_probability, calibrate, transported_risks
from count_cert import exact_certificate
from sklearn.ensemble import GradientBoostingRegressor
from concurrent.futures import ThreadPoolExecutor
EPS=1e-12
def make_models(seed):
 return [Ridge(alpha=3),ExtraTreesRegressor(n_estimators=40,min_samples_leaf=4,max_features=.8,random_state=seed,n_jobs=1),HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,l2_regularization=1,random_state=seed)]
def var(x):return np.var(x,ddof=1)
def cov(x,y):return np.cov(x,y,ddof=1)[0,1]
CACHE={}
RISK_CACHE={}
def source_candidates(Xtr,ytr,Xcal,ycal,Xte,pcal,pte,seed,key):
 # Source fits use upstream train plus source folds; target features only for prediction.
 # Cross-fit all source candidate predictions, even calibration.
 n=len(ycal);C=np.zeros((n,7));T=np.zeros((len(Xte),7))
 C[:,1]=pcal;T[:,1]=pte
 C[:,2]=0;T[:,2]=0
 cached=CACHE.get(key)
 for train,val in KFold(3,shuffle=True,random_state=seed).split(ycal):
  C[val,0]=gpredict(pcal[train],ycal[train],pcal[val])
  if cached is None:
   xx=np.vstack([Xtr,Xcal[train]]);yy=np.r_[ytr,ycal[train]]
   for j,m in enumerate(make_models(seed)):
    m.fit(xx,yy);C[val,3+j]=m.predict(Xcal[val])
 T[:,0]=gpredict(pcal,ycal,pte)
 if cached is None:
  xx=np.vstack([Xtr,Xcal]);yy=np.r_[ytr,ycal]
  for j,m in enumerate(make_models(seed)):
   m.fit(xx,yy);T[:,3+j]=m.predict(Xte)
  CACHE[key]=(C[:,3:6].copy(),T[:,3:6].copy())
 else:C[:,3:6],T[:,3:6]=cached
 # fixed ensemble, no target labels
 C[:,6]=C[:,3:6].mean(axis=1);T[:,6]=T[:,3:6].mean(axis=1)
 return C,T

def joint_alloc(c_lo,c_hi,d_hi,weights,caps,B,b):
 # Exact discrete DP for rectangular uncertainty set on baseline variance c and paired
 # variance differences d. No continuity or non-negative marginal requirement.
 H=len(caps);J=d_hi.shape[1]
 best=np.full(B+1,np.inf);best[0]=0;back=[]
 for h in range(H):
  nxt=np.full(B+1,np.inf);bk=np.full((B+1,2),-1,int)
  for m in range(2,min(caps[h],B-2*(H-1))+1):
   a=1/m-1/b[h];u=1/m-1/caps[h]
   cost=weights[h]**2*(a*(c_hi[h] if a>=0 else c_lo[h])+u*d_hi[h])
   j=int(np.argmin(cost));z=best[:B+1-m]+cost[j]
   ix=np.flatnonzero(z<nxt[m:]);nxt[ix+m]=z[ix];bk[ix+m]=[m,j]
  back.append(bk);best=nxt
 if not np.isfinite(best[B]):raise ValueError("infeasible")
 alloc=[];choices=[];k=B
 for h in range(H-1,-1,-1):
  m,j=back[h][k];alloc.append(m);choices.append(j);k-=m
 return np.array(alloc[::-1]),np.array(choices[::-1]),best[B]

def projection(G,C,yp,ycal,pc,p,tt,ttc,groups,pilot,orders):
 # Anchor source ensemble. Directions are prediction contrasts; all target
 # Gram entries known without outcomes. Covariance uncertainty is paired.
 # Coordinate descent minimizes convex envelope for covariance uncertainty.
 target=np.zeros(len(p));src=np.zeros((len(pc),4));coeff=[]
 for h,idx in enumerate(groups):
  i=pilot[h];z=orders[h];arm=h//2
  mask=(ttc==arm)&(pc>=p[idx].min())&(pc<=p[idx].max())
  if mask.sum()<8:mask=ttc==arm
  if mask.sum()<3:mask=np.ones(len(pc),bool)
  # three independent contrasts: ensemble level, ridge-v-tree and boosting-v-tree.
  D=np.column_stack([G[:,6],G[:,3]-G[:,4],G[:,5]-G[:,4],G[:,0]-G[:,6]])
  E=np.column_stack([C[:,6],C[:,3]-C[:,4],C[:,5]-C[:,4],C[:,0]-C[:,6]])
  sd=np.maximum(D[z].std(axis=0,ddof=1),1e-8)
  D=D/sd;E=E/sd
  R=yp[i]-G[i,6];S=ycal[mask]-C[mask,6]
  covp=((D[i]-D[i].mean(0))*(R-R.mean())[:,None]).sum(0)/(len(i)-1)
  covs=((E[mask]-E[mask].mean(0))*(S-S.mean())[:,None]).sum(0)/(len(S)-1)
  A=np.cov(D[z],rowvar=False,ddof=1)
  # independent source estimate dominates when pilots are small; exact target Gram.
  k=len(i)-1;prior=12
  center=(k*covp+prior*covs)/(k+prior)
  noise=.18*np.abs(covp-covs)+.08*np.sqrt(max(var(R),1e-12)/len(i))
  # Ridge term controls ill-conditioned known directional Gram.
  A=A+.20*np.eye(A.shape[0])
  theta=np.zeros(A.shape[0])
  for _ in range(60):
   prev=theta.copy()
   for j in range(len(theta)):
    v=center[j]-A[j]@theta+A[j,j]*theta[j]
    theta[j]=np.sign(v)*max(abs(v)-noise[j],0)/A[j,j]
   if np.linalg.norm(theta-prev)<1e-9:break
  # covariance box objective <= 0 versus theta=0; verify KKT residual.
  assert theta@A@theta-2*center@theta+2*noise@np.abs(theta)<=1e-8*max(1,center@center)
  target[idx]=G[idx,6]+D[idx]@theta
  src[:,h]=C[:,6]+E@theta
  coeff.append(theta.tolist())
 return target,src,coeff

def run_one(task):
 name,X,y,xgroup,panel,model,seed=task
 rg=np.random.default_rng(seed);ix=rg.permutation(len(y));n=len(ix)
 tr,cal,te=np.split(ix,[int(.43*n),int(.65*n)])
 ttall=(xgroup>np.median(xgroup[tr])).astype(int)
 sc=StandardScaler().fit(X[tr]);xt,xc,xe=[sc.transform(X[i]) for i in (tr,cal,te)]
 m={'Ridge':lambda:Ridge(alpha=50.),'RF':lambda:RandomForestRegressor(n_estimators=40,max_depth=6,random_state=seed,n_jobs=1),'GBR':lambda:GradientBoostingRegressor(n_estimators=50,max_depth=3,random_state=seed,learning_rate=.05)}[model]().fit(xt,y[tr])
 pc,pt=m.predict(xc),m.predict(xe)
 C,T=source_candidates(xt,y[tr],xc,y[cal],xe,pc,pt,seed,(name,seed))
 # Original g OOF uses 5 folds, reproduce Source-Neyman exactly
 gc=np.empty_like(pc)
 for a,b in KFold(5,shuffle=True,random_state=seed).split(pc):gc[b]=gpredict(pc[a],y[cal][a],pc[b])
 C[:,0]=gc
 qs,qt=source_probability(C,T,y[cal],seed)
 rows=[]
 key=(name,seed)
 if key not in RISK_CACHE:
  err=y[cal]-C[:,6]
  for arm in (0,1):
   mask=ttall[cal]==arm
   if mask.any():err[mask]-=err[mask].mean()
  sq=err**2
  rc=np.zeros(len(pc))
  for fit,val in KFold(3,shuffle=True,random_state=seed+37).split(pc):
   rr=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=8,max_features=.8,random_state=seed,n_jobs=1).fit(xc[fit],sq[fit])
   rc[val]=rr.predict(xc[val])
  rr=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=8,max_features=.8,random_state=seed,n_jobs=1).fit(xc,sq)
  rt=rr.predict(xe)
  RISK_CACHE[key]=(rc,rt)
 rc,rt=RISK_CACHE[key]
 for scenario in ('IID','Selected'):
  keep=np.ones(len(te),bool) if scenario=='IID' else (ttall[te]==0)|((ttall[te]==1)&(pt>=np.quantile(pc[ttall[cal]==1],.35))) if np.any(ttall[cal]==1) else np.ones(len(te),bool)
  p,tt,yy,ids=pt[keep],ttall[te][keep],y[te][keep],te[keep];G=T[keep].copy()
  if min(np.sum(tt==0),np.sum(tt==1))<12:continue
  # Select stratification using source labels and target features alone.
  def scheme_cost(sc,st):
   caps0=[];vars0=[];w0=[]
   for arm in (0,1):
    ii=np.flatnonzero(tt==arm);ii=ii[np.argsort(st[ii],kind='stable')]
    for z in np.array_split(ii,2):
     mask=(ttall[cal]==arm)&(sc>=st[z].min())&(sc<=st[z].max())
     if mask.sum()<5:mask=ttall[cal]==arm
     if mask.sum()<2:mask=np.ones(len(sc),bool)
     caps0.append(len(z));w0.append(len(z)/len(ii));vars0.append(max(var(y[cal][mask]-C[mask,6]),EPS))
   caps0=np.asarray(caps0);vv=np.asarray(vars0)*np.asarray(w0)**2
   budget=min(len(p),max(24,int(np.ceil(.20*len(p)))))
   mm=allocation(vv,caps0,budget)
   return float(np.sum(vv*(1/mm-1/caps0)))
  choice_scheme='risk' if scheme_cost(rc,rt[keep])<scheme_cost(pc,p) else 'score'
  for scheme in ('score','risk'):
   G=T[keep].copy()
   scorec,score=(pc,p) if scheme=='score' else (rc,rt[keep])
   groups=[]
   for arm in (0,1):
    z=np.flatnonzero(tt==arm);groups.extend(np.array_split(z[np.argsort(score[z],kind='stable')],2))
   B=min(len(p),max(24,int(np.ceil(.2*len(p)))));pilot=[];orders=[]
   for j,idx in enumerate(groups):
    z=np.random.default_rng(np.random.SeedSequence([seed,j,193])).permutation(idx);npilot=min(len(idx)-2,max(3,int(round(.30*B*len(idx)/len(p)))))
    pilot.append(z[:npilot]);orders.append(z[npilot:])
   caps=np.array(list(map(len,orders)));B2=B-sum(map(len,pilot))
   if B2<8:continue
   weights=np.array([len(orders[j])/np.sum(tt==j//2) for j in range(4)])
   pidx=np.concatenate(pilot)
   # Only explicitly allowed pilot outcomes are visible to estimation model
   yp=np.full(len(p),np.nan);yp[pidx]=yy[pidx]
   source_err=y[cal,None]-C
   # PPI++ finite-frame power tuning, use group pooled audit and matched source scores
   # candidate: slope tuned from pilot with source covariance regularization; 0-2 is a stability cap.
   g_power=np.empty(len(p));g_adapt=np.empty(len(p));power_coeff=[]
   for arm in (0,1):
    cp=pc[ttall[cal]==arm];cy=y[cal][ttall[cal]==arm];ii=np.concatenate(pilot[2*arm:2*arm+2]);px=p[ii]
    lam=np.clip((cov(px,yp[ii])*(len(ii)-1)+4*cov(cp,cy))/(var(px)*(len(ii)-1)+4*var(cp)+EPS),0,2) if len(cp)>1 else 1.
    g_power[tt==arm]=lam*p[tt==arm];power_coeff.append(lam)
   # Source-only power candidate for source risks, target tuned candidate evaluated separately
   Cpower=np.zeros(len(pc))
   for arm,lam in enumerate(power_coeff):Cpower[ttall[cal]==arm]=lam*pc[ttall[cal]==arm]
   G=np.column_stack([G,g_power]);C2=np.column_stack([C,Cpower]);R=y[cal,None]-C2
   pg,ps,coeff=projection(G,C2,yp,y[cal],scorec,score,tt,ttall[cal],groups,pilot,orders)
   G=np.column_stack([G,pg])
   pooled=max(var(yp[pidx]-G[pidx,0]),EPS)
   c=[];d=[];du=[];cl=[];ch=[];srcv=[];pilotv=[]
   # paired risk estimates: same pilot + source data for each alternative
   for h,idx in enumerate(groups):
    arm=h//2;i=pilot[h];mask=(ttall[cal]==arm)&(scorec>=score[idx].min())&(scorec<=score[idx].max())
    if mask.sum()<5:mask=ttall[cal]==arm
    if mask.sum()<2:mask=np.ones(len(pc),bool)
    r=yp[i,None]-G[i];rs=np.column_stack([R[mask],y[cal][mask]-ps[mask,h]])
    vp=np.var(r,axis=0,ddof=1);vs=np.var(rs,axis=0,ddof=1)
    # exact previous baseline risk for fair source-neyman
    s=(vp[0]*(len(i)-1)+2*pooled)/(len(i)+1)
    base=(s*(len(i)+1)+4*max(vs[0],EPS))/(len(i)+5)
    c.append(base);cl.append(base/2);ch.append(base*2);srcv.append(vs);pilotv.append(vp)
    dp=vp-vp[0];ds=vs-vs[0]
    dmean=((len(i)-1)*dp+4*ds)/(len(i)+3)
    # paired-difference uncertainty: source/target discrepancy plus pilot pair variability,
    # defined sensitivity envelope, NOT claimed statistical confidence region.
    # centered residual-square difference, unbiased sample variance difference.
    z=(r-r.mean(axis=0))**2-(r[:,[0]]-r[:,[0]].mean(axis=0))**2
    se=np.std(z,axis=0,ddof=1)/np.sqrt(len(i))
    upper=dmean+0.20*np.abs(dp-ds)+0.10*se
    upper[0]=0
    d.append(dmean);du.append(upper)
   c,d,du,cl,ch,srcv,pilotv=map(np.array,(c,d,du,cl,ch,srcv,pilotv))
   ref=allocation(caps.astype(float)**2,caps,B2)
   b=allocation(weights**2*c,caps,B2)
   bara=allocation(weights**2*c,caps,B2,ref,weights**2*cl,weights**2*ch)
   # fixed-budget adaptation of robust active sampling: minimize worst-case variance along
   # a rounded uniform/active path, using the same variance envelope, no target outcome leakage
   paths=[]
   for rho in np.linspace(0,1,21):
    desir=(1-rho)*ref+rho*b
    a=allocation(desir**2,caps,B2);paths.append(a)
   robust_path=min(paths,key=lambda m:float(np.sum(weights**2*c*(1/m-1/caps))+.5*np.linalg.norm(c)*np.linalg.norm(weights**2*(1/m-1/caps))))
   alt=np.argmin(c[:,None]+d,axis=1);v=np.maximum(c+d[np.arange(4),alt],EPS)
   altalloc=allocation(weights**2*v,caps,B2)
   fixedalt=np.argmin(du,axis=1)
   joint,jchoice,obj=joint_alloc(cl,ch,du,weights,caps,B2,b)
   ce=np.maximum(c+d[:,6],EPS);be=allocation(weights**2*ce,caps,B2)
   # Strong source-pilot comparator and paired differences for every fixed candidate.
   # Pseudo-df selected a priori from small-pilot stability analysis; same for all methods.
   k=np.array([len(i)-1 for i in pilot]);prior=12.
   ce2=np.maximum((k*pilotv[:,6]+prior*srcv[:,6])/(k+prior),EPS)
   be2=allocation(weights**2*ce2,caps,B2)
   dp=pilotv-pilotv[:,[6]];ds=srcv-srcv[:,[6]]
   de=(k[:,None]*dp+prior*ds)/(k[:,None]+prior)
   due=de+.15*np.abs(dp-ds);due[:,6]=0
   # Baseline feasible, separable paired-risk bounds for all candidate predictors.
   je,jec,obje=joint_alloc(ce2/2,ce2*2,due,weights,caps,B2,be2)
   pe=np.argmin(de,axis=1);pm=allocation(weights**2*np.maximum(ce2+de[np.arange(4),pe],EPS),caps,B2)
   assert obje<=1e-8*max(1,ce.sum())
   assert obj<=1e-8*max(1,c.sum())
   truth=yy[tt==1].mean()-yy[tt==0].mean();scale=max(yy.std(),1e-8)
   # audit only after estimator choices frozen
   ctrue=np.array([var(yy[z]-G[z,6]) for z in orders]);dtrue=np.array([var(yy[z]-G[z,jec[h]])-ctrue[h] for h,z in enumerate(orders)])
   in_box=int(np.all((ctrue>=ce2/2)&(ctrue<=ce2*2)) and np.all(dtrue<=due[np.arange(4),jec]+1e-12))
   methods=[('Label-only',ref,np.full(4,2)),('Raw-PPI',ref,np.ones(4,int)),('Cal-PPI',ref,np.zeros(4,int)),('Source-Neyman',b,np.zeros(4,int)),('BARA',bara,np.zeros(4,int)),('PPI++-power',ref,np.full(4,7)),('Power-Neyman',allocation(weights**2*np.maximum(c+d[:,7],EPS),caps,B2),np.full(4,7)),('Robust-path',robust_path,np.zeros(4,int)),('Source-ensemble-Neyman',allocation(weights**2*np.maximum(c+d[:,6],EPS),caps,B2),np.full(4,6)),('Point-joint',altalloc,alt),('Selection-only',b,fixedalt),('Joint-robust',joint,jchoice),('Projection-Neyman',allocation(weights**2*np.maximum(c+d[:,8],EPS),caps,B2),np.full(4,8)),('Projection-only',be,np.full(4,8)),('Ensemble-anchored-joint',je,jec),('Ensemble-rich-Neyman',be2,np.full(4,6)),('Strong-point-joint',pm,pe)]
   # Round 3: probability-transported risk, identical target budget. All outcomes used here are pilot only.
   q,qsrc=calibrate(qt[keep],qs,groups,pilot,yp)
   G=np.column_stack([G,q,qt[keep]])
   R3,N3=transported_risks(G,q,pilot,orders,yp)
   j3=np.argmin(R3,axis=1);m3=allocation(weights**2*R3[np.arange(4),j3],caps,B2)
   jraw=np.full(4,10);mraw=allocation(weights**2*np.maximum(np.array([np.mean(qt[keep][z]*(1-qt[keep][z])) for z in orders]),EPS),caps,B2)
   # Same augmented model library for the matched point risk comparator.
   vadd=[];padd=[]
   for h,(idx,i,z) in enumerate(zip(groups,pilot,orders)):
    arm=h//2;mask=(ttall[cal]==arm)&(scorec>=score[idx].min())&(scorec<=score[idx].max())
    if mask.sum()<5:mask=ttall[cal]==arm
    if mask.sum()<2:mask=np.ones(len(pc),bool)
    vadd.append([var(y[cal][mask]-a[mask]) for a in (qsrc[h],qs)])
    padd.append([var(yp[i]-G[i,j]) for j in (9,10)])
   vaug=np.column_stack([srcv,np.array(vadd)]);paug=np.column_stack([pilotv,np.array(padd)])
   ra=(k[:,None]*paug+prior*vaug)/(k[:,None]+prior)
   ja=np.argmin(ra,axis=1);ma=allocation(weights**2*np.maximum(ra[np.arange(4),ja],EPS),caps,B2)
   # Joint confidence set is uniform over binary completions, thus valid for pilot-adaptive candidates.
   # Compare both strict guard relative to old strong point and ensemble reference.
   # Candidate library contains clipping and intermediate convex mixtures to give guard usable alternatives.
   G=np.column_stack([G,np.clip(G[:,0:9],0,1),.5*(G[:,9]+G[:,6]),.25*G[:,9]+.75*G[:,6]])
   obj3={};bounds3={}
   for tag,ba,bj in [('CountGuard-Strong',pm,pe),('CountGuard-Ensemble',be2,np.full(4,6))]:
    G,cm,cj,cb,bb=exact_certificate(G,groups,pilot,orders,yp,weights,B2,ba,bj,qt[keep])
    obj3[tag]=cb;bounds3[tag]=bb
    methods.append((tag,cm,cj))
   methods.extend([('Transport-risk',m3,j3),('Probability-source',mraw,jraw),('Matched-strong-point',ma,ja)])
   certbox=np.nan;certval=np.nan
   for lab,alloc,chx in methods:
    if scheme=='risk' and lab not in ('Source-Neyman','Source-ensemble-Neyman','Projection-Neyman','Projection-only','Ensemble-anchored-joint','Robust-path','Certified-joint','Ensemble-rich-Neyman','Strong-point-joint','Transport-risk','Probability-source','Matched-strong-point','CountGuard-Strong','CountGuard-Ensemble'):continue
    gp=np.zeros(len(p))
    for j,idx in enumerate(groups):gp[idx]=G[idx,chx[j]]
    q=np.concatenate([z[:k] for z,k in zip(orders,alloc)])
    obs=yp.copy();obs[q]=yy[q]
    value,half,ev=estimate(obs,p,gp,groups,pilot,orders,alloc,'Cal')
    tv=sum(weights[j]**2*(1/k-1/len(z))*var(yy[z]-gp[z]) if k<len(z) else 0. for j,(z,k) in enumerate(zip(orders,alloc)))
    rows.append(dict(dataset=name,panel=panel,model=model,seed=seed,scenario=scenario,method=(lab if scheme=='score' else 'Risk-'+lab),N=len(p),budget=B,pilot=len(pidx),allocation=';'.join(map(str,alloc)),choices=';'.join(map(str,chx)),target=truth,estimate=value,nMAE=abs(value-truth)/scale,nSE=((value-truth)/scale)**2,covered=int(abs(value-truth)<=half),width=2*half/scale,design_var=tv/scale**2,estimate_var=ev/scale**2,objective=obj/scale**2 if lab=='Joint-robust' else obje/scale**2 if lab=='Ensemble-anchored-joint' else np.nan,box_contains=in_box if lab=='Ensemble-anchored-joint' else certbox if lab=='Certified-joint' else np.nan,cert_objective=obj3[lab]/scale**2 if lab in obj3 else np.nan, count_contains=int(all(L<=int(yy[z].sum())<=U and (bins is None or all(a<=int(yy[z[idx]].sum())<=b for idx,a,b in bins)) for z,(L,U,bins) in zip(orders,bounds3[lab]))) if lab in obj3 else np.nan, common_risk_error=float(np.mean(np.abs(R3[:,:11]-np.array([[var(yy[z]-G[z,j]) for j in range(11)] for z in orders]))))/scale**2 if lab=='Transport-risk' else float(np.mean(np.abs(ra-np.array([[var(yy[z]-G[z,j]) for j in range(11)] for z in orders]))))/scale**2 if lab=='Matched-strong-point' else np.nan, risk_error=float(np.mean(np.abs(R3[np.arange(4),chx]-np.array([var(yy[z]-G[z,chx[h]]) for h,z in enumerate(orders)]))))/scale**2 if lab=='Transport-risk' else float(np.mean(np.abs(ra[np.arange(4),chx]-np.array([var(yy[z]-G[z,chx[h]]) for h,z in enumerate(orders)]))))/scale**2 if lab=='Matched-strong-point' else np.nan,target_hash=hashlib.sha256(ids.tobytes()).hexdigest(),audit_ids=';'.join(map(str,ids[np.r_[pidx,q]]))))
    if scheme==choice_scheme and lab in ('Ensemble-anchored-joint','Source-ensemble-Neyman','Projection-Neyman','Certified-joint','Ensemble-rich-Neyman','Strong-point-joint','Transport-risk','Probability-source','Matched-strong-point','CountGuard-Strong','CountGuard-Ensemble'):
     rows.append(dict(rows[-1],method='Adaptive-'+lab,scheme=scheme))
 return rows

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--panel',default='development');ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--start',type=int,default=100);ap.add_argument('--out',default='dev.csv');ap.add_argument('--part',type=int,default=0);ap.add_argument('--parts',type=int,default=1);args=ap.parse_args()
 data=[]
 if args.panel=='new':
  from new_data import new
  data=[(n,x,y,g,'new') for n,x,y,g in new()]
 elif args.panel=='binarydev':
  from fresh_data import fresh
  data=[(n,x,y,g,'binarydev') for n,x,y,g in fresh() if n in ('AdultCensus','CreditDefault','BankMarketing')]
 else:data=list(datasets())+[(n,x,y,g,'external2') for n,x,y,g in ds()]
 data=[d for d in data if d[-1]==args.panel][args.part::args.parts]
 out=[];path=Path(__file__).parent/'results';path.mkdir(exist_ok=True)
 for n,x,y,g,panel in data:
  if panel!=args.panel:continue
  jobs=[(n,x,y,g,panel,m,s) for m in ('Ridge','RF','GBR') for s in range(args.start,args.start+args.seeds)]
  with ThreadPoolExecutor(3) as pool:
   for rows in pool.map(run_one,jobs):out.extend(rows)
  print(n,len(out),flush=True);pd.DataFrame(out).to_csv(path/args.out,index=False)
if __name__=='__main__':main()
