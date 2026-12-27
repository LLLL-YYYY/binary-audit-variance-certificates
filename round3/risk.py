"""Bernoulli working-risk transport. No model-based probability claim for design certificate."""
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
def features(C):
    # Original source predictions, clipped log odds, and their disagreement.
    x=np.clip(C[:,[0,1,3,4,5,6]],.015,.985)
    return np.column_stack([x,logit(x),x.std(1)])
def source_probability(C,T,y,seed):
    X=features(C);Z=features(T);q=np.zeros(len(y))
    for i,j in KFold(3,shuffle=True,random_state=seed+821).split(y):
        if len(np.unique(y[i]))==1:q[j]=(y[i].sum()+.5)/(len(i)+1)
        else:q[j]=LogisticRegression(C=.3,max_iter=300).fit(X[i],y[i]).predict_proba(X[j])[:,1]
    if len(np.unique(y))==1:qt=np.full(len(T),(y.sum()+.5)/(len(y)+1))
    else:qt=LogisticRegression(C=.3,max_iter=300).fit(X,y).predict_proba(Z)[:,1]
    return np.clip(q,.005,.995),np.clip(qt,.005,.995)
def calibrate(qt,qs,groups,pilot,yp):
    q=qt.copy();a=[]
    for idx,i in zip(groups,pilot):
        eta=logit(qt[idx]);e=logit(qt[i]);delta=0.
        if abs(np.sum(yp[i]-qt[i]))<=1.96*np.sqrt(np.sum(qt[i]*(1-qt[i]))+1e-12):
            a.append(qs.copy());continue
        # Penalized intercept, target pilot likelihood; fixed prior precision.
        for _ in range(30):
            p=expit(e+delta)
            step=(np.sum(yp[i]-p)-4*delta)/(np.sum(p*(1-p))+4)
            delta+=step
            if abs(step)<1e-9:break
        q[idx]=expit(eta+delta);a.append(expit(logit(qs)+delta))
    return q,np.array(a)
def transported_risks(G,q,pilot,orders,yp):
    """Exact posterior expected finite-pop residual variance under independent Bernoulli q.
    Pilot estimates shrink the common irreducible component; known finite-frame geometry supplies
    the predictor-dependent component. q adapted on pilot; this is a working model, not a certificate."""
    R=[];nom=[]
    for i,z in zip(pilot,orders):
        irr=np.mean(q[z]*(1-q[z]))
        # calibration of irreducible uncertainty by held-out source predictions and pilot errors;
        # modest shrinkage because the pilot also estimates the intercept.
        e=yp[i]-q[i]
        vhat=(12*irr+np.sum(e*e))/(12+len(i))
        R.append(vhat+np.var(q[z,None]-G[z],axis=0,ddof=1))
        nom.append(irr+np.var(q[z,None]-G[z],axis=0,ddof=1))
    return np.array(R),np.array(nom)
