import hashlib,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from profile import Profile,srs
P=Path(__file__).resolve().parent
def run(restricted):
 f=P.parents[1]/'round4'/'original_data'/'galaxies.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()=='7be1d40a049f524fc51e150281541359a47c5eca80343dfac5b1c457fd7eae99';z=np.load(f);ids=np.sort(np.random.default_rng(5610032).choice(16743,1200,replace=False));q=z['Yhat'][ids];h=[np.flatnonzero(q<.5),np.flatnonzero(q>=.5)];Nh=np.array([len(i) for i in h]);N=len(q);qb=tuple(q[i].mean() for i in h);w=Nh*np.sqrt(np.maximum(.04,np.array(qb)*(1-np.array(qb))));budgets=[60,90,120,150,180,240,300,360];a=[]
 for n in budgets:
  n1=int(np.clip(int(round(n*w[0]/w.sum())),max(2,n-Nh[1]),min(int(Nh[0]),n-2)));a.append([n1,n-n1])
 (P/'design.json').write_text(json.dumps(dict(N=N,N_h=Nh.tolist(),qbar=qb,budgets=budgets,allocations=a,frame_hash=hashlib.sha256(ids.tobytes()).hexdigest()),indent=2));y=z['Y'][ids];assert np.isin(y,[0,1]).all();truth=y.mean();rows=[];prefix='restricted_' if restricted else ''
 for bi,n in enumerate(budgets):
  m=a[bi];pr=Profile(Nh,m)
  for t in range(250):
   seed=(271027 if restricted else 171027)+bi*1000+t;perm=np.random.default_rng(seed).permutation(N);sm=[perm[np.isin(perm,I)][:m[i]] for i,I in enumerate(h)];s=perm[:n];u=perm[n:];x=tuple(int(y[i].sum()) for i in sm)
   R={'profile_exact':pr.interval(x),'SRS_exact':srs(N,n,int(y[s].sum()))}
   if restricted:R['restricted_profile']=pr.interval(x,True)
   else:R.update(pr.controls(x,qb))
   ys=y[s];ps=q[s];pu=q[u];l=np.clip(((ys-ys.mean())*(ps-ps.mean())).mean()/((1+n/len(u))*q.var(ddof=1)),0,1);pp=ys.mean()+l*(pu.mean()-ps.mean());se=np.sqrt(np.var(ys-l*ps)/n+l*l*np.var(pu)/len(u));R['PPI++ normal']=(max(0,pp-1.95996398454*se),min(1,pp+1.95996398454*se));ht=sum(len(I)/N*y[j].mean() for I,j in zip(h,sm));gd=q.mean()+sum(len(I)/N*(y[j]-q[j]).mean() for I,j in zip(h,sm))
   for name,(lo,hi) in R.items():
    pt=ys.mean() if name=='SRS_exact' else pp if name=='PPI++ normal' else ht;rows.append(dict(n=n,trial=t,seed=seed,method=name,width=hi-lo,coverage=int(lo-1e-12<=truth<=hi+1e-12),mse=(pt-truth)**2,gd_mse=(gd-truth)**2,lo=lo,hi=hi,truth=truth,hash_s=hashlib.sha256(np.sort(s).tobytes()).hexdigest(),hash_strat=hashlib.sha256(np.sort(np.concatenate(sm)).tobytes()).hexdigest()))
  pr.controls.cache_clear();pr.interval.cache_clear();pr.bounds.cache_clear();pd.DataFrame(rows).to_csv(P/(prefix+'records.csv.gz'),index=False,compression={'method':'gzip','mtime':0});print(n,m,flush=True)
 df=pd.DataFrame(rows);summ=df.groupby(['n','method'])[['width','coverage','mse','gd_mse']].mean();summ.to_csv(P/(prefix+'summary.csv'));ref=summ.xs('SRS_exact',level='method');alt=summ.xs('restricted_profile' if restricted else 'profile_exact',level='method');save=[]
 for n in [180,240,300,360]:
  b=alt[(alt.width<=ref.loc[n,'width'])&(alt.coverage>=.95)].index
  if len(b):save.append((n,int(b.min()),1-b.min()/n,ref.loc[n,'coverage'],alt.loc[b.min(),'coverage'],ref.loc[n,'width'],alt.loc[b.min(),'width']))
 pd.DataFrame(save,columns=['ref_budget','profile_budget','saving','ref_coverage','profile_coverage','ref_width','profile_width']).to_csv(P/(prefix+'savings.csv'),index=False);print(summ.to_string());print(save)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--restricted',action='store_true');run(a.parse_args().restricted)
