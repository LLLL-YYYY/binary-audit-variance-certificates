from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'independent_records.csv')
assert len(d)==2750 and not d.duplicated(['dataset','seed','f','method']).any()
assert d.groupby(['dataset','seed','f']).audit_hash.nunique().eq(1).all()
f=d.groupby(['dataset','f','method'])[['width','hit','n']].mean().reset_index()
f.to_csv(ROOT/'independent_by_family.csv',index=False)
tab=f.groupby(['f','method'])[['width','hit','n']].mean().reset_index()
tab.to_csv(ROOT/'independent_summary.csv',index=False)
p=f[f.f==.2].pivot(index='dataset',columns='method',values='width')
rng=np.random.default_rng(620267)
r=[]
for m in ['fisher','predictive_e','bonferroni','directional']:
 delta=(p.weighted_directional-p[m]).to_numpy()
 bs=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(axis=1)
 r.append(dict(control=m,relative_width_reduction=1-p.weighted_directional.mean()/p[m].mean(),wins=int(sum(delta<0)),families=len(delta),p_raw=wilcoxon(delta,alternative='less').pvalue,paired_mean_difference=delta.mean(),ci_lo=np.quantile(bs,.025),ci_hi=np.quantile(bs,.975)))
r=pd.DataFrame(r)
ix=np.argsort(r.loc[:1,'p_raw'].to_numpy()); raw=r.loc[ix,'p_raw'].to_numpy();adj=np.maximum.accumulate((len(raw)-np.arange(len(raw)))*raw);r.loc[ix,'p_holm_primary']=np.minimum(1,adj)
r.to_csv(ROOT/'independent_tests.csv',index=False)
print(r.to_string(index=False));print(tab.to_string(index=False))
if (ROOT/'polite_records.csv').exists():
 p=pd.read_csv(ROOT/'polite_records.csv')
 replay=ROOT.parent/'rep_pi/results/politeness_records.csv.gz'
 if replay.exists():
  original=pd.read_csv(replay,usecols=['outcome','method','alpha','budget_index','n','trial','audit_hash'])
  original=original[(original.outcome=='binary-adaptation')&(original.method=='Finite-LOO')&(original.alpha==.05)][['budget_index','n','trial','audit_hash']]
  match=p.merge(original,on=['budget_index','n','trial','audit_hash'],how='inner')
  assert len(match)==len(p)
  print('Polite matched original records:',len(p),'unique audit draws',p.audit_hash.nunique())
 else:print('Original replay records unavailable for parity check')
 s=p.groupby(['budget_index','n','method'])[['width','hit']].mean().reset_index()
 s.to_csv(ROOT/'polite_summary.csv',index=False);print(s.to_string(index=False))
