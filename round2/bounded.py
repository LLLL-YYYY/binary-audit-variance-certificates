"""Simultaneous finite-population Hoeffding bounds for fixed pre-pilot predictions.
The computed interval certifies variance excess only; not interval coverage for outcome contrast.
"""
import numpy as np
def total_interval(obs, idx, left, right, alpha):
 N=len(left);k=len(idx);rem=np.setdiff1d(np.arange(N),idx)
 radius=(np.max(right)-np.min(left))*np.sqrt(np.log(2/alpha)/(2*k))
 raw=N*np.array([obs.mean()-radius,obs.mean()+radius])-obs.sum()
 det=np.array([left[rem].sum(),right[rem].sum()])
 ans=np.array([max(raw[0],det[0]),min(raw[1],det[1])])
 return det if ans[0]>ans[1] else ans

def covariance_bounds(g,D,pilot,y,L,U,alpha):
 # y comprises only pilot observations. g,D fixed over full stratum before pilot.
 N=len(g);j=D.shape[1];rem=np.setdiff1d(np.arange(N),pilot);M=len(rem)
 low=L-g;high=U-g; r=y-g[pilot];a=alpha/(j+2)
 R=total_interval(r,pilot,low,high,a)
 sqlo=np.where((low<=0)&(high>=0),0,np.minimum(low*low,high*high));sqhi=np.maximum(low*low,high*high)
 Q=total_interval(r*r,pilot,sqlo,sqhi,a)
 sqmin=0 if R[0]<=0<=R[1] else min(R**2)
 V=np.array([max(0,(Q[0]-max(R**2)/M)/(M-1)),max(0,(Q[1]-sqmin/M)/(M-1))])
 if V[0]>V[1]:V[0]=0
 bounds=[]
 for h in range(j):
  dd=D[:,h];v=total_interval(r*dd[pilot],pilot,np.minimum(low*dd,high*dd),np.maximum(low*dd,high*dd),a)
  b=R*dd[rem].mean();bounds.append([(v[0]-max(b))/(M-1),(v[1]-min(b))/(M-1)])
 return V,np.asarray(bounds),rem

def solve_projection(A,bounds):
 # add a tiny ridge only for numerical uniqueness; actual certified risk calculated without ridge
 scale=np.sqrt(np.maximum(np.diag(A),1e-14));A0=A/scale[:,None]/scale[None,:]
 c=bounds.mean(1)/scale;rho=(bounds[:,1]-bounds[:,0])/(2*scale)
 H=A0+1e-7*np.eye(len(c));theta=np.zeros(len(c))
 for _ in range(200):
  prev=theta.copy()
  for j in range(len(c)):
   z=c[j]-H[j]@theta+H[j,j]*theta[j]
   theta[j]=np.sign(z)*max(abs(z)-rho[j],0)/H[j,j]
  if np.linalg.norm(theta-prev)<1e-10:break
 beta=theta/scale
 u=beta@A@beta-2*np.sum(np.where(beta>=0,bounds[:,0],bounds[:,1])*beta)
 if u>=-1e-12:return np.zeros(len(c)),0.
 return beta,float(u)
