from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import wilcoxon
P=Path(__file__).parent/'results'
x=pd.concat([pd.read_csv(f) for f in sorted(P.glob('confirm_[0-9].csv'))],ignore_index=True)
key=['dataset','model','seed','scenario'];assert len(x)==len(x.drop_duplicates(key))
for r in x.itertuples():
 ids=r.audit_ids.split(';');assert len(ids)==len(set(ids))==r.budget
 assert sum(map(int,r.allocation.split(';')))==r.budget-r.pilot
 assert r.gain_lower>=-1e-14
metrics=['nSE_base','nSE_rb','nMAE_base','nMAE_rb','gain_lower','cond_var','strict','welch_hit','welch_width','fisher_hit','fisher_width','bonferroni_hit','bonferroni_width','predictive_e_hit','predictive_e_width','fiber','fiber_checks']
family=x.groupby(['dataset','scenario'])[metrics].mean().reset_index();family.to_csv(P/'by_family.csv',index=False)
summary=family.groupby('scenario')[metrics].mean().reset_index();summary['mse_gain_pct']=100*(1-summary.nSE_rb/summary.nSE_base);summary['gain_lower_pct']=100*summary.gain_lower/summary.cond_var;summary['fisher_width_reduction_pct']=100*(1-summary.fisher_width/summary.bonferroni_width);summary['predictive_e_width_reduction_pct']=100*(1-summary.predictive_e_width/summary.bonferroni_width);summary.to_csv(P/'summary.csv',index=False)
r=[];rng=np.random.default_rng(1234)
for sc,z in family.groupby('scenario'):
 d=(z.nSE_rb-z.nSE_base).to_numpy();bs=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
 r.append(dict(scenario=sc,p=wilcoxon(d).pvalue,wins=int((d<0).sum()),families=len(d),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
r=pd.DataFrame(r);o=np.argsort(r.p);a=np.empty(len(r));a[o]=np.minimum(1,np.maximum.accumulate(r.p.to_numpy()[o]*(len(r)-np.arange(len(r)))));r['holm']=a;r.to_csv(P/'tests.csv',index=False)
audit=dict(cases=len(x),datasets=x.dataset.nunique(),strict=int(x.strict.sum()),fiber_checks=int(x.fiber_checks.sum()),unique_audit_ids=True,duplicate_keys=0,interval_hits={k:int(x[k+'_hit'].sum()) for k in ['welch','fisher','bonferroni','predictive_e']})
(P/'audit.json').write_text(json.dumps(audit,indent=2));print(audit);print(summary.to_string(index=False));print(r.to_string(index=False))
# separate original protocol results if completed
f=sorted(P.glob('original_forest_[0-9].csv'))
if f:
 y=pd.concat([pd.read_csv(z) for z in f],ignore_index=True);y.to_csv(P/'original_forest_all.csv',index=False)
 assert len(y)==len(y.drop_duplicates(['n','trial','alpha','method']))
 assert y.groupby(['n','trial']).audit_hash.nunique().max()==1
 b=y.groupby(['alpha','n','method'])[['se','ae','bias','width','hit']].mean().reset_index();b.to_csv(P/'original_by_budget.csv',index=False)
 c=b.groupby(['alpha','method'])[['se','ae','bias','width','hit']].mean().reset_index();c.to_csv(P/'original_summary.csv',index=False)
 print('Original',len(y),y[['n','trial']].drop_duplicates().shape[0]);print(c.to_string(index=False))
