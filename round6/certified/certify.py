"""Slow directed-decimal oracle on actual finite-frame profiles.
Uses correctly rounded Decimal.ln/exp with one-ulp outward expansion.
The weights are interpreted as exact stored binary64 values.
No approximate hypergeometric PMFs enter the verification.
"""
from decimal import Decimal as D,Context,ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN
from fractions import Fraction as F
from math import comb,ceil
from pathlib import Path
import numpy as np,pandas as pd,sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'round5'/'narrow_ci'))
from directional import score_weights,exp_weights_critical
L=Context(prec=50,rounding=ROUND_FLOOR);U=Context(prec=50,rounding=ROUND_CEILING);C=Context(prec=50,rounding=ROUND_HALF_EVEN)
ZERO=D(0);ONE=D(1)
def bracket(f):
 f=F(f);return L.divide(D(f.numerator),D(f.denominator)),U.divide(D(f.numerator),D(f.denominator))
def logbr(f):
 a,b=bracket(f);return C.next_minus(C.ln(a)),C.next_plus(C.ln(b))
def mul(a,b):
 # only used where both endpoints nonnegative
 return L.multiply(a[0],b[0]),U.multiply(a[1],b[1])
def add(a,b):return L.add(a[0],b[0]),U.add(a[1],b[1])
def scale_neg(a,w):
 assert w>=0
 # exact w as Decimal; multiplication handles signed inputs.
 v=D.from_float(float(w));return L.multiply(a[0],v),U.multiply(a[1],v)
def mass(N,m,j):
 a=[0]*(N+1);a[j]=comb(N-j,m-j)
 for k in range(j,N-m+j):
  num=a[k]*k*(N-k-m+j);den=(k-j+1)*(N-k);a[k+1],r=divmod(num,den);assert r==0
 return a
def tails_int(N,m,x,upper):
 den=comb(N,m)
 if upper and x==0 or not upper and x==m:return [den]*(N+1),den
 p=mass(N,m,x if upper else x+1);a=[];s=0
 for v in p:s+=v;a.append(s if upper else den-s)
 return a,den
def group(a,b,ctx):
 i=j=0;out=[ctx.add(a[0],b[0])];da=[ctx.subtract(y,x) for x,y in zip(a,a[1:])];db=[ctx.subtract(y,x) for x,y in zip(b,b[1:])]
 # exact rounding of differences is not guaranteed shape-preserving; instead merge explicit monotone envelope increments.
 raise RuntimeError('unused')
def scores(N,m,x,upper,w):
 p,den=tails_int(N,m,x,upper);p=p[x:N-m+x+1];p=p[::-1] if upper else p
 if w==0:return (ZERO,[ZERO]*(len(p)-1)),(ZERO,[ZERO]*(len(p)-1))
 lo,hi=scale_neg(logbr(F(p[0],den)),w);dl=[];du=[]
 for a,b in zip(p,p[1:]):
  l,u=scale_neg(logbr(F(b,a)),w);dl.append(l);du.append(min(ZERO,u))
 # True log-tail differences are nonincreasing. Tightened bounding increments are monotone.
 for i in range(1,len(du)):du[i]=min(du[i],du[i-1])
 for i in range(len(dl)-2,-1,-1):dl[i]=max(dl[i],dl[i+1])
 assert all(l<=u for l,u in zip(dl,du))
 return (lo,dl),(hi,du)
def merge(a,b,ctx):
 base=ctx.add(a[0],b[0]);x,y=a[1],b[1];i=j=0;res=[base]
 while i<len(x) or j<len(y):
  if j==len(y) or i<len(x) and x[i]>=y[j]:v=x[i];i+=1
  else:v=y[j];j+=1
  res.append(ctx.add(res[-1],v))
 return res
def surv(w,c):
 # S(c) of weighted independent Exp(1), with exact represented dyadic inputs.
 rates=[1/F(float(z)) for z in w if z>0];q=ceil(max(rates));lam=F(float(c))*q
 if lam>1000:raise ValueError('Uniformization limit')
 A=[bracket(1-r/q) for r in rates];B=[bracket(r/q) for r in rates]
 lamiv=bracket(lam);po=(C.next_minus(C.exp(lamiv[1].copy_negate())),C.next_plus(C.exp(lamiv[0].copy_negate())))
 v=[(ONE,ONE)]+[(ZERO,ZERO)]*(len(rates)-1);s=(ZERO,ZERO);j=0
 while True:
  z=(ZERO,ZERO)
  for t in v:z=add(z,t)
  s=add(s,mul(po,z));j+=1
  po=mul(po,(L.divide(lamiv[0],D(j)),U.divide(lamiv[1],D(j))))
  if F(j+1)>lam:
   ratio=U.divide(lamiv[1],D(j+1))
   rem=U.divide(po[1],L.subtract(ONE,ratio))
   if rem<D('1e-38'):return s[0],U.add(s[1],rem),j
  vv=[]
  for k,vv0 in enumerate(v):
   d=mul(vv0,A[k])
   if k:d=add(d,mul(v[k-1],B[k-1]))
   vv.append(d)
  v=vv
  if j>4000:raise ValueError('Uniformization iteration limit')
def critical(w):
 c=float(exp_weights_critical(w,.025));delta=1e-7
 # Fast certificate around prior root, otherwise direct verified bisection.
 a,b=c-delta,c+delta;lo=surv(w,a);hi=surv(w,b)
 if lo[0]>D('.025') and hi[1]<D('.025'):return a,b,lo[2],hi[2],str(lo[0]),str(hi[1])
 a=0.;b=max(c+1.,float(np.sum(w)*6.))
 lo=(ONE,ONE,0);hi=surv(w,b)
 while hi[1]>=D('.025'):
  b*=2;hi=surv(w,b)
 for _ in range(60):
  if b-a<1e-9:break
  mid=(a+b)/2;z=surv(w,mid)
  if z[0]>D('.025'):a=mid;lo=z
  elif z[1]<D('.025'):b=mid;hi=z
  else:break
 assert lo[0]>D('.025') and hi[1]<D('.025')
 return a,b,lo[2],hi[2],str(lo[0]),str(hi[1])
def proj(a,b,threshold,N,ctx):
 p=len(b)-1;best=None
 for i,z in enumerate(a):
  while p>=0 and ctx.add(z,b[p])<threshold:p-=1
  if p<0:break
  objective=i*N[1]+p*N[0]
  if best is None or objective>best:best=objective
 return best
def interval(M,m,x,ns,qbar):
 w=score_weights(M,m,ns,qbar)**.5;cl,ch,jl,jh,slo,shi=critical(w);res=[]
 for lower in (True,False):
  ups=[not lower,not lower,lower,lower];bounds=[scores(M[i],m[i],x[i],ups[i],w[i]) for i in range(4)]
  Glo=[merge(bounds[i][0],bounds[i+1][0],L) for i in (0,2)]
  Ghi=[merge(bounds[i][1],bounds[i+1][1],U) for i in (0,2)]
  # Inner acceptance uses lower score and stricter threshold -cl. Outer uses upper score and looser -ch.
  inner=proj(*Glo,D.from_float(cl).copy_negate(),ns,L);outer=proj(*Ghi,D.from_float(ch).copy_negate(),ns,U)
  if inner is not None and outer is not None:assert inner<=outer
  a=F(sum(M[i]-m[i]+x[i] for i in (2,3)),ns[1])-F(sum(x[:2]),ns[0]) if lower else F(sum(x[2:]),ns[1])-F(sum(M[i]-m[i]+x[i] for i in (0,1)),ns[0])
  ep=F(-1 if lower else 1) if outer is None else a+(-1 if lower else 1)*F(outer,ns[0]*ns[1])
  res.append((ep,inner==outer,inner,outer))
 return res,(cl,ch,jl,jh,slo,shi)
def main(all_profiles=False,part=0,parts=1,retry=False):
 # Fixed selection of first profile per family at 20% budget, plus first Politeness profile. No selection by endpoint.
 base=P.parents[1]/'round5'/'narrow_ci'
 d=pd.read_csv(base/'independent_records.csv');d=d[d.method=='weighted_directional'];d=d if all_profiles else d[d.f==.2].groupby('dataset',sort=True).head(1)
 p=pd.read_csv(base/'polite_records.csv');p=p[p.method=='weighted_directional'];p=p if all_profiles else p[p.budget_index==0].iloc[:1]
 rec=[]
 allr=pd.concat([d,p],ignore_index=True)
 if retry:
  failed=pd.read_csv(P/'all_profiles_summary.csv');ids=failed[(failed.status!='verified')|(failed.certified!=True)].audit_hash;allr=allr[allr.audit_hash.isin(ids)]
 for _,r in allr.iloc[part::parts].iterrows():
  M=[int(x) for x in r.M.split(';')];m=[int(x) for x in r.m.split(';')];x=[int(x) for x in r.x.split(';')];qb=[float(x) for x in r.qbar.split(';')];ns=[sum(M[:2]),sum(M[2:])];t=time.perf_counter()
  try:
   res,crit=interval(M,m,x,ns,qb)
   lo,hi=map(float,[res[0][0],res[1][0]]);cert=all(a[1] for a in res);err=max(abs(lo-r.lo),abs(hi-r.hi));print(r.dataset,sum(M),cert,err,time.perf_counter()-t,flush=True)
   rec.append(dict(dataset=r.dataset,N=sum(M),audit_hash=r.audit_hash,certified=cert,lo=lo,hi=hi,prior_lo=r.lo,prior_hi=r.hi,max_error=err,c_lo=crit[0],c_hi=crit[1],survival_lo_bound=crit[4],survival_hi_bound=crit[5],terms=max(crit[2:4]),seconds=time.perf_counter()-t,status='verified'))
  except Exception as e:
   print(r.dataset,'SKIP',str(e),flush=True);rec.append(dict(dataset=r.dataset,N=sum(M),audit_hash=r.audit_hash,status=str(e)))
  pd.DataFrame(rec).to_csv(P/('retry_profiles.csv' if retry else f'all_profiles_{part}.csv' if all_profiles else 'certified_profiles.csv'),index=False)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--all',action='store_true');a.add_argument('--retry',action='store_true');a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=1);b=a.parse_args();main(b.all,b.part,b.parts,b.retry)
