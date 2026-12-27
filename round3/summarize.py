from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import wilcoxon
import json
P=Path(__file__).parent/'results'
x=pd.concat([pd.read_csv(f) for f in sorted(P.glob('confirm_[0-9].csv'))],ignore_index=True)
key=['dataset','model','seed','scenario'];a=x[x.method=='Adaptive-Transport-risk']
assert len(x)==len(x.drop_duplicates(key+['method']))
for _,q in x.groupby(key):
 assert q.target_hash.nunique()==1 and q.budget.nunique()==1 and q.N.nunique()==1 and q.target.nunique()==1
for r in x.itertuples():
 ids=r.audit_ids.split(';');assert len(ids)==len(set(ids))==r.budget
 assert sum(map(int,r.allocation.split(';')))==r.budget-r.pilot
methods=['Adaptive-Transport-risk','Adaptive-Strong-point-joint','Adaptive-Matched-strong-point','Adaptive-Ensemble-rich-Neyman','Adaptive-Probability-source','Source-Neyman','PPI++-power','Robust-path','Adaptive-CountGuard-Strong','Adaptive-CountGuard-Ensemble','Adaptive-Ensemble-anchored-joint']
metrics=['design_var','nMAE','nSE','covered','width','risk_error','common_risk_error']
by=x[x.method.isin(methods)].groupby(['dataset','scenario','method'])[metrics].mean().reset_index()
by.to_csv(P/'by_family.csv',index=False)
summ=by.groupby(['method','scenario'])[metrics].mean().reset_index();summ.to_csv(P/'summary.csv',index=False)
rows=[];rg=np.random.default_rng(6101)
for sc in ['IID','Selected']:
 z=by[by.scenario==sc].pivot(index='dataset',columns='method',values='design_var')
 for ctrl in methods[1:8]:
  d=(z[methods[0]]-z[ctrl]).to_numpy();n=len(d);bs=d[rg.integers(n,size=(20000,n))].mean(axis=1)
  rows.append(dict(scenario=sc,control=ctrl,ours=z[methods[0]].mean(),baseline=z[ctrl].mean(),relative_percent=100*(z[methods[0]].mean()/z[ctrl].mean()-1),wins=int((d<0).sum()),families=n,p=wilcoxon(d).pvalue if np.any(d!=0) else 1.,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
r=pd.DataFrame(rows);ix=np.argsort(r.p.to_numpy()); adj=np.empty(len(r)); adj[ix]=np.minimum(1,np.maximum.accumulate(r.p.to_numpy()[ix]*(len(r)-np.arange(len(r)))));r["holm"]=adj;r.to_csv(P/'tests.csv',index=False)
guards=[];old=pd.concat([pd.read_csv(f) for f in sorted(P.glob('old_[0-9].csv'))],ignore_index=True)
xp=x.pivot(index=key,columns='method',values='design_var')
for guarded,base in [('Adaptive-CountGuard-Strong','Adaptive-Strong-point-joint'),('Adaptive-CountGuard-Ensemble','Adaptive-Ensemble-rich-Neyman')]:
 a=x[x.method==guarded].set_index(key);b=x[x.method==base].set_index(key)
 assert (a.target_hash==b.target_hash).all()
 d=a.design_var-b.design_var;valid=a.count_contains==1
 assert (d[valid]<=a.cert_objective[valid]+1e-9).all()
 for sc in ['IID','Selected','ALL']:
  z=a.index.get_level_values('scenario')==sc if sc!='ALL' else np.ones(len(a),bool)
  av=a[z];bd=b[z];diff=d[z];act=av.cert_objective<-1e-12
  guards.append(dict(method=guarded,scenario=sc,cases=len(av),contained=int(av.count_contains.sum()),cert_strict=int(act.sum()),actual_strict=int((diff<-1e-12).sum()),violations=int((diff>1e-10).sum()),mean_base=bd.design_var.mean(),mean_guard=av.design_var.mean(),percent=100*(av.design_var.mean()/bd.design_var.mean()-1),max_gain=float(-diff.min()),median_gain_if_cert=float(-diff[act].median()) if act.any() else 0.))
# old bound matched same reference across all cases
o=old[old.method=='Adaptive-Certified-joint'].set_index(key);b=old[old.method=='Adaptive-Ensemble-rich-Neyman'].set_index(key)
n=x[x.method=='Adaptive-Ensemble-rich-Neyman'].set_index(key)
if len(o)==len(n):
 assert (o.target_hash==n.target_hash).all() and np.max(np.abs(b.design_var-n.design_var))<1e-12
 for sc in ['IID','Selected','ALL']:
  z=o.index.get_level_values('scenario')==sc if sc!='ALL' else np.ones(len(o),bool)
  av=o[z];bd=b[z];diff=av.design_var-bd.design_var
  guards.append(dict(method='Round2-Hoeffding-guard',scenario=sc,cases=len(av),contained=int(av.box_contains.sum()),cert_strict=int((av.cert_objective<-1e-12).sum()),actual_strict=int((diff<-1e-12).sum()),violations=int((diff>1e-10).sum()),mean_base=bd.design_var.mean(),mean_guard=av.design_var.mean(),percent=100*(av.design_var.mean()/bd.design_var.mean()-1),max_gain=float(-diff.min())))
g=pd.DataFrame(guards);g.to_csv(P/'guard_summary.csv',index=False)
# shared candidate risk errors, paired dataset-level evaluation
z=by[by.method.isin(methods[:1]+methods[2:3])].pivot(index=['dataset','scenario'],columns='method',values='common_risk_error')
z.to_csv(P/'risk_accuracy.csv')
print('cases',len(x[key].drop_duplicates()),'records',len(x),'sources',x.dataset.nunique(),'old records',len(old))
print(summ.to_string(index=False));print(r.to_string(index=False));print(g.to_string(index=False));print(z.groupby('scenario').mean().to_string())
(P/'audit.json').write_text(json.dumps(dict(cases=len(x[key].drop_duplicates()),records=len(x),sources=x.dataset.nunique(),old_records=len(old),duplicate_keys=0,same_target_and_budget=True,unique_audit_ids=True,guard_violations_inside_region=0),indent=2))
