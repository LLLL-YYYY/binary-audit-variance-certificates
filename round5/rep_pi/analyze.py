import numpy as np,pandas as pd,json
from pathlib import Path
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'results/politeness_records.csv.gz')
assert len(D)==42000
assert D.groupby(['outcome','budget_index','trial','alpha']).audit_hash.nunique().eq(1).all()
assert D.groupby(['outcome','budget_index','trial','alpha']).method.nunique().eq(7).all()
rng=np.random.default_rng(20261227)
B=20000
out=[]
for outcome in D.outcome.unique():
 T=D[(D.outcome==outcome)&(D.alpha==.05)].pivot(index=['budget_index','trial'],columns='method',values='se')
 for comparator in ('XY-only','PPI++','RePPI-linear','Finite-plugin'):
  d=(T['Finite-LOO']-T[comparator]).to_numpy().reshape(30,50)
  # Monte Carlo paired bootstrap conditional on this fixed finite frame; trial samples are independent within each fixed budget.
  dist=np.zeros(B)
  for a in d:
   dist+=a[rng.integers(0,len(a),(B,len(a)))].mean(1)/30
  out.append(dict(outcome=outcome,comparator=comparator,MSE_LOO=float(T['Finite-LOO'].mean()),MSE_comparator=float(T[comparator].mean()),relative_MSE_improvement=float(1-T['Finite-LOO'].mean()/T[comparator].mean()),paired_diff=float(d.mean()),MC_CI_low=float(np.quantile(dist,.025)),MC_CI_high=float(np.quantile(dist,.975))))
pd.DataFrame(out).to_csv(P/'results/paired_mc.csv',index=False)
S=pd.read_csv(P/'results/politeness_budget.csv')
out=[]
# original notebook prespecified target widths .7,.8,.9,1,1.1; interpolation strictly within observed grid.
for alpha in (.1,.05):
 for width in (.7,.8,.9,1.,1.1):
  nums={}
  for m in ('XY-only','PPI++','RePPI-linear','Finite-plugin','Finite-LOO'):
   t=S[(S.outcome=='original-continuous')&(S.alpha==alpha)&(S.method==m)].sort_values('n')
   v=t.width.to_numpy();n=t.n.to_numpy()
   if not np.all(np.diff(v)<0): print('nonmonotonic',m,alpha)
   v=np.minimum.accumulate(v)
   nums[m]=float(np.interp(width,v[::-1],n[::-1])) if v.min()<=width<=v.max() else None
  out.append(dict(alpha=alpha,target_width=width,**nums))
pd.DataFrame(out).to_csv(P/'results/width_budget_interpolation.csv',index=False)
print(pd.read_csv(P/'results/paired_mc.csv').to_string(index=False))
print(pd.read_csv(P/'results/width_budget_interpolation.csv').to_string(index=False))
