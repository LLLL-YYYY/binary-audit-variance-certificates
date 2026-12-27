from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon,beta
R=Path(__file__).resolve().parent
KEYS=['hanna','meva']
def holm(p):
 p=np.array(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))));return out
def calc(dirname,nfractions,nmethods):
 f=R/dirname;D=[]
 for k in KEYS:
  d=pd.read_csv(f/f'{k}_raw.csv.gz');assert len(d)==nfractions*200*nmethods
  g=d.groupby(['source','n','trial'])
  assert g.size().eq(nmethods).all() and g.seed.nunique().eq(1).all() and g.strat_hash.nunique().eq(1).all() and g.srs_hash.nunique().eq(1).all()
  assert not d.duplicated(['source','n','trial','method']).any() and np.allclose(d.width,d.upper-d.lower)
  assert (d.width>=0).all() and (d.cover==((d.lower-1e-12<=d.true)&(d.true<=d.upper+1e-12))).all()
  D.append(d)
 d=pd.concat(D,ignore_index=True)
 s=d.groupby(['source','N','anchor','fraction','n','method'],as_index=False).agg(width=('width','mean'),median_width=('width','median'),coverage=('cover','mean'),count=('cover','size'),covered=('cover','sum'),MSE=('sqerr','mean'),gdiff_MSE=('gdiff_sqerr','mean'),truth=('true','first'))
 s['mc_cov_lo95']=np.where(s.covered==0,0,beta.ppf(.025,s.covered,s['count']-s.covered+1));s['mc_cov_hi95']=np.where(s.covered==s['count'],1,beta.ppf(.975,s.covered+1,s['count']-s.covered))
 s.to_csv(f/'summary.csv',index=False,float_format='%.10g');rows=[];tests=[]
 for ref in [.2,.3]:
  for ctrl in ['SRS_exact','bonferroni','fisher_joint','predictive_e']:
   for method in ['profile_exact']+(['restricted_profile'] if nmethods==7 else []):
    runs=[]
    for k in KEYS:
     base=s[(s.source==k)&(s.fraction==ref)&(s.method==ctrl)].iloc[0]
     cand=s[(s.source==k)&(s.method==method)&(s.width<=base.width+1e-14)&(s.coverage>=.95)].sort_values('n').head(1)
     a={'source':k,'ref_fraction':ref,'control':ctrl,'ref_n':int(base.n),'ref_width':base.width,'ref_cov':base.coverage,'method':method}
     if len(cand):
      x=cand.iloc[0];a.update(new_n=int(x.n),new_width=x.width,new_cov=x.coverage,labels_saved=int(base.n-x.n),fraction_saved=(base.n-x.n)/base.n)
      A=d[(d.source==k)&(d.n==x.n)&(d.method==method)].sort_values('trial').width.to_numpy();B=d[(d.source==k)&(d.n==base.n)&(d.method==ctrl)].sort_values('trial').width.to_numpy();rng=np.random.default_rng(58120 if dirname=='results_restricted' else 34908)
      if x.n==base.n:
       diff=A-B;boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(1)
      else:boot=A[rng.integers(0,len(A),(10000,len(A)))].mean(1)-B[rng.integers(0,len(B),(10000,len(B)))].mean(1)
      a.update(diff_mc_lo95=np.quantile(boot,.025),diff_mc_hi95=np.quantile(boot,.975))
     rows.append(a)
     p=d[(d.source==k)&(d.fraction==ref)].pivot(index='trial',columns='method',values='width');diff=np.array(p[method]-p[ctrl]);n=len(diff);rng=np.random.default_rng(91381+int(10*ref)+KEYS.index(k))
     boots=diff[rng.integers(0,n,(2000,n))].mean(axis=1); w=wilcoxon(diff,alternative='less',zero_method='wilcox')
     runs.append(dict(source=k,fraction=ref,control=ctrl,method=method,profile=p[method].mean(),reference=p[ctrl].mean(),mean_diff=diff.mean(),relative_width_reduction=-diff.mean()/p[ctrl].mean(),paired_CI95_lower=np.quantile(boots,.025),paired_CI95_upper=np.quantile(boots,.975),wilcoxon_p=w.pvalue))
    adj=holm([a['wilcoxon_p'] for a in runs]+[1])
    for a,v in zip(runs,adj):a['holm_p']=v;tests.append(a)
 pd.DataFrame(rows).to_csv(f/'budget_savings.csv',index=False,float_format='%.10g');pd.DataFrame(tests).to_csv(f/'paired_width_stats.csv',index=False,float_format='%.10g')
 print('verified panel',dirname,len(d),'method rows',len(d)//nmethods,'audit permutations',flush=True)
if __name__=='__main__':
 for args in [('results',8,6),('results_fine',6,6),('results_restricted',6,7)]:calc(*args)
