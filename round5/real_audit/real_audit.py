import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
from exact_profile_mean import Profile,exact_srs_interval
R=Path(__file__).resolve().parent
KEYS=['summeval','hanna','meva']
PANELS={'main':([.05,.10,.15,.20,.25,.30,.40,.50],571001,'results'),
        'fine':([.18,.19,.20,.28,.29,.30],941001,'results_fine'),
        'restricted':([.18,.19,.20,.28,.29,.30],1341001,'results_restricted')}
NTRIALS=200
def allocation(N,q,n):
 w=N*np.sqrt(np.maximum(.04,np.array(q)*(1-np.array(q))))
 m1=int(round(n*w[0]/w.sum()));m1=np.clip(m1,max(2,n-N[1]),min(int(N[0]),n-2))
 return np.array([m1,n-m1],dtype=int)
def load(key,props,outdir):
 filename=R/'raw'/f'{key}.parquet';manifest=json.loads((R/'sources.json').read_text())[key]
 assert hashlib.sha256(filename.read_bytes()).hexdigest()==manifest['sha256']
 d=pd.read_parquet(filename,columns=['task','worker','generator_1','generator_2','llm_label'])
 assert d['llm_label'].isin([0,1]).all()
 gens=sorted(set(d.generator_1)|set(d.generator_2),key=str.casefold)
 desired=['GPT-2'] if key!='hanna' else ['human','reference']
 anchor=next((g for a in desired for g in gens if g.casefold()==a.casefold()),gens[0])
 d=d[(d.generator_1==anchor)|(d.generator_2==anchor)].copy()
 d['proxy']=(d['llm_label']==(d.generator_2==anchor).astype(int)).astype(int)
 group=d.groupby('task',sort=True)
 assert (group.worker.nunique()==6).all() and (group.size()==6).all()
 assert (group.generator_1.nunique()==1).all() and (group.generator_2.nunique()==1).all()
 q=group.proxy.mean();ids=q.index;orient=(group.generator_2.first()==anchor).astype(int).to_numpy()
 q=q.to_numpy(float);frame=np.array(q>=.5,dtype=int);h=[np.flatnonzero(frame==i) for i in [0,1]]
 N=np.array([len(g) for g in h],dtype=int);assert np.min(N)>=2
 info={'key':key,'anchor':anchor,'N':int(len(q)),'stratum_sizes':N.tolist(),'qbar':[float(q[g].mean()) for g in h],
       'frame_hash':hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
 info['budgets']=[int(round(len(q)*p)) for p in props];info['allocations']=[allocation(N,info['qbar'],n).tolist() for n in info['budgets']]
 (outdir/f'{key}_design_before_labels.json').write_text(json.dumps(info,indent=2)+'\n')
 d2=pd.read_parquet(filename,columns=['task','human_label']);d2=d2[d2.task.isin(ids)]
 assert d2.human_label.isin([0,1]).all();b=d2.groupby('task',sort=True).human_label
 if not (b.nunique()==1).all():
  print('INELIGIBLE conflicting gold tasks',int((b.nunique()>1).sum()),flush=True)
  raise ValueError('Frozen protocol excludes inconsistent gold labels')
 y=(b.first().reindex(ids).to_numpy()==orient).astype(int);assert len(y)==len(q)
 return y,q,h,info
def run(key,panel):
 props,offset,dirname=PANELS[panel];outdir=R/dirname;outdir.mkdir(exist_ok=True)
 y,q,h,info=load(key,props,outdir);N1=np.array(info['stratum_sizes']);N=len(y);mu=y.mean();qbar=tuple(info['qbar'])
 print(key,panel,info,'true_rate',mu,flush=True);dataset_index=KEYS.index(key);rows=[]
 for bi,n in enumerate(info['budgets']):
  st=time.time();m=info['allocations'][bi];p=Profile(N1,m)
  for t in range(NTRIALS):
   seed=offset+t+100000*dataset_index+1000*bi;perm=np.random.default_rng(seed).permutation(N)
   a=[perm[np.isin(perm,ind)][:n_h] for ind,n_h in zip(h,m)];s=perm[:n];u=perm[n:];x=tuple(int(y[i].sum()) for i in a)
   exact=p.intervals(x,qbar,panel=='restricted');gdiff=q.mean()+sum(len(ind)/N*np.mean(y[j]-q[j]) for ind,j in zip(h,a))
   ht=sum(len(ind)/N*np.mean(y[j]) for ind,j in zip(h,a));ys=y[s];ps=q[s];pu=q[u];p0=ps.mean();p1=pu.mean();pooled=q.mean()
   cov=np.mean((ys-ys.mean())*(ps-p0));den=(1+n/len(u))*np.mean((q-pooled)**2)
   lam=float(np.clip(cov/den,0,1)) if den>1e-14 else 0.;ppi=float(ys.mean()+lam*(p1-p0))
   pv=np.var(ys-lam*ps,ddof=1)/n+lam**2*np.var(pu,ddof=1)/len(u)
   ppi_ci=(max(0,ppi-norm.ppf(.975)*np.sqrt(pv)),min(1,ppi+norm.ppf(.975)*np.sqrt(pv)))
   srs=exact_srs_interval(N,n,int(ys.sum()))
   for method,(lo,hi) in {**exact,'SRS_exact':srs,'PPIplusplus_normal':ppi_ci}.items():
    point=ys.mean() if method=='SRS_exact' else ppi if method=='PPIplusplus_normal' else ht
    rows.append({'source':key,'anchor':info['anchor'],'N':N,'n':n,'fraction':props[bi],'trial':t,'seed':seed,'stratum0_n':m[0],'stratum1_n':m[1],'stratum0_x':x[0],'stratum1_x':x[1],'srs_x':int(ys.sum()),
     'strat_hash':hashlib.sha256(np.sort(np.concatenate(a)).astype('<i8').tobytes()).hexdigest(),'srs_hash':hashlib.sha256(np.sort(s).astype('<i8').tobytes()).hexdigest(),
     'method':method,'lower':lo,'upper':hi,'width':hi-lo,'cover':int(lo-1e-12<=mu<=hi+1e-12),'true':mu,'point':point,'sqerr':(point-mu)**2,'gdiff':gdiff,'gdiff_sqerr':(gdiff-mu)**2})
  pd.DataFrame(rows).to_csv(outdir/f'{key}_raw.csv.gz',index=False,compression={'method':'gzip','mtime':0})
  print(key,n,m,'sec',round(time.time()-st,2),flush=True);p.intervals.cache_clear();p.profile_interval.cache_clear();p.bounds.cache_clear()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('key',choices=KEYS);ap.add_argument('--panel',choices=PANELS,default='main')
 a=ap.parse_args();run(a.key,a.panel)
