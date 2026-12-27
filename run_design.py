"""Independent design-based evaluation. No target labels outside the audit are accessed by any estimator."""
import io,json,zipfile,math,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LinearRegression
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from scipy.stats import t
from sklearn.model_selection import KFold
D=Path(__file__).resolve().parent/'data'
def bytes_(key,name):
    with zipfile.ZipFile(D/(key+'.zip')) as z:return z.read(name)
def csv(key,name,**kw):return pd.read_csv(io.BytesIO(bytes_(key,name)),**kw)
def excel(key,name,**kw):return pd.read_excel(io.BytesIO(bytes_(key,name)),**kw)
def datasets():
    X,y=load_diabetes(return_X_y=True,scaled=False);yield 'Diabetes',X,y,X[:,2], 'development'
    for c in ['red','white']:
        v=csv('wine','winequality-'+c+'.csv',sep=';').to_numpy(float);yield 'Wine'+c.title(),v[:,:-1],v[:,-1],v[:,10],'development'
    v=excel('concrete','Concrete_Data.xls').to_numpy(float);yield 'Concrete',v[:,:-1],v[:,-1],v[:,0],'development'
    a=csv('abalone','abalone.data',header=None);v=pd.get_dummies(a.iloc[:,:-1],columns=[0],dtype=float).to_numpy(float);yield 'Abalone',v,a.iloc[:,-1].to_numpy(float),a.iloc[:,2].to_numpy(float),'development'
    a=np.array([[float(x) for x in s.split()[:8]] for s in bytes_('autompg','auto-mpg.data').decode().splitlines() if len(s.split())>=8 and '?' not in s.split()[:8]])
    yield 'AutoMPG',a[:,1:],a[:,0],a[:,3],'development'
    for key,fn,idx in [('airfoil','airfoil_self_noise.dat',0),('yacht','yacht_hydrodynamics.data',5)]:
        a=np.loadtxt(io.BytesIO(bytes_(key,fn)));yield key.title(),a[:,:-1],a[:,-1],a[:,idx],'development'
    a=excel('energy','ENB2012_data.xlsx').dropna().to_numpy(float);yield 'EnergyHeating',a[:,:8],a[:,8],a[:,0],'confirmation'
    a=csv('bike','day.csv'); cols=['season','yr','mnth','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed'];yield 'BikeDay',a[cols].to_numpy(float),a.cnt.to_numpy(float),a.temp.to_numpy(float),'confirmation'
    a=excel('power','CCPP/Folds5x2_pp.xlsx',sheet_name=0).to_numpy(float);yield 'PowerPlant',a[:,:4],a[:,4],a[:,0],'confirmation'
    a=excel('realestate','Real estate valuation data set.xlsx').to_numpy(float);yield 'RealEstate',a[:,1:-1],a[:,-1],a[:,2],'confirmation'
    with zipfile.ZipFile(io.BytesIO(bytes_('student','student.zip'))) as z: a=pd.read_csv(io.BytesIO(z.read('student-mat.csv')),sep=';')
    v=pd.get_dummies(a.drop(columns=['G1','G2','G3']),dtype=float).to_numpy(float);yield 'StudentMath',v,a.G3.to_numpy(float),a.age.to_numpy(float),'confirmation'

def allocation(a,cap,B,ref=None,lo=None,hi=None):
    """Greedy exact integer allocation. If ref given, minimize worst-case excess variance vs ref."""
    cap=np.asarray(cap,int); m=np.minimum(2,cap).copy()
    assert m.sum()<=B<=cap.sum()
    for _ in range(B-m.sum()):
        if ref is None: gain=a/(np.maximum(m,1)*(m+1))
        else:
            c=np.where(m<ref,hi,lo);gain=c/(np.maximum(m,1)*(m+1))
        gain=np.where(m<cap,gain,-np.inf)
        m[np.argmax(gain)]+=1
    return m
def fit_map(p,y):
    return (.55*IsotonicRegression(out_of_bounds='clip').fit(p,y).predict(p), LinearRegression().fit(p[:,None],y))
def gpredict(pcal,ycal,p):
    iso=IsotonicRegression(out_of_bounds='clip').fit(pcal,ycal)
    lin=LinearRegression().fit(pcal[:,None],ycal)
    return .55*iso.predict(p)+.45*lin.predict(p[:,None])
def estimate(yobs,p,g,groups,pilot,orders,m,mode):
    # only pilot and stage-2 labels passed in yobs (all other entries NaN)
    g=np.zeros_like(g) if mode=='Labels' else p if mode=='Raw' else g
    est=0.;var=0.;vlist=[]
    for k,(idx,j,z,n) in enumerate(zip(groups,pilot,orders,m)):
        w=(1 if k>=len(groups)//2 else -1)/sum(len(x) for x in groups[k//(len(groups)//2)*(len(groups)//2): (k//(len(groups)//2)+1)*(len(groups)//2)])
        q=z[:n];N=len(z)
        assert np.isfinite(yobs[j]).all() and np.isfinite(yobs[q]).all()
        e=yobs[q]-g[q]
        est+=w*(yobs[j].sum()+g[z].sum()+N*e.mean())
        vk=w*w*N*N*(1-n/N)*np.var(e,ddof=1)/n if n<N else 0.
        var+=vk;vlist.append((vk,n))
    se=np.sqrt(var)
    df=var*var/max(sum(v*v/max(n-1,1) for v,n in vlist),1e-30)
    crit=t.ppf(.975,max(df,2))
    return est,crit*se,var
def run_one(name,X,y,xgroup,phase,model,seed):
    rg=np.random.default_rng(seed); ix=rg.permutation(len(y)); n=len(ix)
    tr,cal,te=np.split(ix,[int(.43*n),int(.65*n)])
    threshold=np.median(xgroup[tr]); T=(xgroup>threshold).astype(int)
    scaler=StandardScaler().fit(X[tr]); Xt=scaler.transform(X[tr]); Xc=scaler.transform(X[cal]); Xe=scaler.transform(X[te])
    m={'Ridge':lambda:Ridge(alpha=50.),'RF':lambda:RandomForestRegressor(n_estimators=40,max_depth=6,random_state=seed,n_jobs=1),'GBR':lambda:GradientBoostingRegressor(n_estimators=50,max_depth=3,random_state=seed,learning_rate=.05)}[model]().fit(Xt,y[tr])
    pc,pt=m.predict(Xc),m.predict(Xe);gt=gpredict(pc,y[cal],pt)
    gc=np.empty_like(pc)
    for trc,vc in KFold(5,shuffle=True,random_state=seed).split(pc):
        gc[vc]=gpredict(pc[trc],y[cal][trc],pc[vc])
    rc=y[cal]-gc
    # separate target cohorts; both target-label acquisition protocols get identical budget
    outputs=[]
    for scenario in ['IID','Selected']:
        keep=np.ones(len(te),bool)
        if scenario=='Selected':
            keep=(T[te]==0)|((T[te]==1)&(pt>=np.quantile(pc[T[cal]==1],.35))) if np.any(T[cal]==1) else keep
        p,g,tt,yy,rows=pt[keep],gt[keep],T[te][keep],y[te][keep],te[keep]
        # score rank bins within each group; all choices prior to seeing target outcomes
        if min(np.sum(tt==0),np.sum(tt==1))<12:continue
        groups=[]
        for arm in (0,1):
            ids=np.flatnonzero(tt==arm);ids=ids[np.argsort(p[ids],kind='stable')];groups.extend(np.array_split(ids,2))
        # fixed total label budget, equal for all audit arms; pilot ~30% budget
        B=min(len(p),max(24,int(np.ceil(.20*len(p)))))
        pilot=[];orders=[]
        for j,idx in enumerate(groups):
            order=np.random.default_rng(np.random.SeedSequence([seed,j,193])).permutation(idx)
            npilot=min(len(idx)-2,max(3,int(round(.30*B*len(idx)/len(p)))))
            pilot.append(order[:npilot]);orders.append(order[npilot:])
        caps=np.array(list(map(len,orders)));B2=B-sum(map(len,pilot))
        if B2<8:continue
        assert 8<=B2<=caps.sum()
        weights=np.array([len(orders[j])/np.sum(tt==j//2) for j in range(4)])
        pidx=np.concatenate(pilot)
        # variance estimate with weak pooling; pilot outcomes alone used
        errs=yy[pidx]-g[pidx]; pooled=max(np.var(errs,ddof=1),1e-12)
        s=np.array([(np.var(yy[i]-g[i],ddof=1)*(len(i)-1)+2*pooled)/(len(i)+1) for i in pilot])
        # Estimate transferable source residual variance using the identical score ranges.
        sp=[]
        for j,idx in enumerate(groups):
            arm=j//2; mask=(T[cal]==arm)&(pc>=p[idx].min())&(pc<=p[idx].max())
            vs=np.var(rc[mask],ddof=1) if mask.sum()>=5 else np.var(rc[T[cal]==arm],ddof=1) if np.sum(T[cal]==arm)>=2 else pooled
            sp.append(max(float(vs),1e-12))
        sp=np.array(sp)
        # Protect against shifts: target-pilot estimates retain weight, source is a 4-df prior.
        ss=np.array([(si*(len(i)+1)+4*vs)/(len(i)+5) for si,i,vs in zip(s,pilot,sp)])
        a=weights**2*ss
        # reference approximates sample fractions proportional to remaining stratum size
        ref=allocation(caps.astype(float)**2,caps,B2)
        nom=allocation(weights**2*s,caps,B2)
        source_nom=allocation(a,caps,B2)
        lo=a/2.;hi=a*2.
        robust=allocation(a,caps,B2,ref,lo,hi)
        def regret(n):
            c=1/n-1/ref
            return float(np.sum(c*np.where(c>0,hi,lo)))
        assert regret(robust)<=1e-9*max(1,a.sum())
        truth=yy[tt==1].mean()-yy[tt==0].mean();scale=max(yy.std(),1e-8)
        # independent evaluation only: realized true variance of design for each fixed pilot
        for label,alloc,mode in [('Label-only',ref,'Labels'),('Raw-PPI',ref,'Raw'),('Cal-PPI',ref,'Cal'),('Pilot-Neyman',nom,'Cal'),('Source-Neyman',source_nom,'Cal'),('Regret-safe',robust,'Cal')]:
            q=np.concatenate([z[:k] for z,k in zip(orders,alloc)])
            obs=np.full(len(p),np.nan);obs[pidx]=yy[pidx];obs[q]=yy[q]
            value,half,var=estimate(obs,p,g,groups,pilot,orders,alloc,mode)
            gp=np.zeros_like(g) if mode=='Labels' else p if mode=='Raw' else g
            truevar=sum(weights[j]**2*(1/nj-1/len(z))*np.var(yy[z]-gp[z],ddof=1) if nj<len(z) else 0. for j,(z,nj) in enumerate(zip(orders,alloc)))
            outputs.append(dict(dataset=name,panel=phase,model=model,seed=seed,scenario=scenario,method=label,N=len(p),budget=B,pilot=len(pidx),allocation=';'.join(map(str,alloc)),target=truth,estimate=value,nMAE=abs(value-truth)/scale,nSE=((value-truth)/scale)**2,covered=int(abs(value-truth)<=half),width=2*half/scale,design_var=truevar/scale**2,estimate_var=var/scale**2,box_regret=regret(alloc)/scale**2 if label in ('Cal-PPI','Pilot-Neyman','Source-Neyman','Regret-safe') else np.nan,box_contains=int(np.all((weights**2*np.array([np.var(yy[z]-g[z],ddof=1) for z in orders])>=lo)&(weights**2*np.array([np.var(yy[z]-g[z],ddof=1) for z in orders])<=hi))),target_hash=hashlib.sha256(rows.tobytes()).hexdigest(),audit_ids=';'.join(map(str,rows[np.r_[pidx,q]]))))
        # no fresh target labels: original source estimators as contextual, not budget-matched
        # original source LCC, Tweedie, source MB only in separate script.
    return outputs

def main():
    import argparse,concurrent.futures
    ap=argparse.ArgumentParser();ap.add_argument('--panel',default='all');ap.add_argument('--seeds',type=int,default=20);ap.add_argument('--out',default='design_runs.csv');args=ap.parse_args()
    rows=[];path=Path(__file__).parent/'results';path.mkdir(exist_ok=True)
    for name,X,y,xgroup,phase in datasets():
      if args.panel not in ('all',phase):continue
      jobs=[(name,X,y,xgroup,phase,m,sd) for m in ('Ridge','RF','GBR') for sd in range(100,100+args.seeds)]
      with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for out in pool.map(lambda arg:run_one(*arg),jobs): rows.extend(out)
      print(name, len(rows),flush=True);pd.DataFrame(rows).to_csv(path/args.out,index=False)
if __name__=='__main__':main()
