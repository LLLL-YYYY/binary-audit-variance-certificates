import sys,io,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_design import csv,bytes_
import numpy as np,pandas as pd
from scipy.io import arff
def sample(a,maxn=1800):
 return a.iloc[np.linspace(0,len(a)-1,min(len(a),maxn),dtype=int)].reset_index(drop=True)
def new():
 for key,fn,name,pos,gi in [('spam','spambase.data','Spambase',1,51),('magic','magic04.data','MagicGamma','g',0),('ionosphere','ionosphere.data','Ionosphere','g',2),('sonar','sonar.all-data','Sonar','M',10),('banknote','data_banknote_authentication.txt','Banknote',1,0)]:
  a=sample(csv(key,fn,header=None));x=a.iloc[:,:-1].to_numpy(float)
  yield name,x,(a.iloc[:,-1]==pos).to_numpy(float),x[:,gi]
 a=sample(csv('shoppers','online_shoppers_intention.csv'));x=pd.get_dummies(a.drop(columns='Revenue'),dtype=float)
 yield 'OnlineShoppers',x.to_numpy(float),a.Revenue.to_numpy(float),a.ProductRelated.to_numpy(float)
 a=np.loadtxt(io.BytesIO(bytes_('australian','australian.dat')));yield 'AustralianCredit',a[:,:-1],a[:,-1],a[:,1]
 a=np.loadtxt(io.BytesIO(bytes_('german','german.data-numeric')));yield 'GermanCredit',a[:,:-1],(a[:,-1]==2).astype(float),a[:,1]
 a=csv('blood','transfusion.data');yield 'BloodDonation',a.iloc[:,:-1].to_numpy(float),a.iloc[:,-1].to_numpy(float),a.iloc[:,3].to_numpy(float)
 a=sample(pd.concat([csv('occupancy',f) for f in ('datatraining.txt','datatest.txt','datatest2.txt')],ignore_index=True))
 yield 'Occupancy',a[['Temperature','Humidity','Light','CO2','HumidityRatio']].to_numpy(float),a.Occupancy.to_numpy(float),a.Humidity.to_numpy(float)
 a=pd.DataFrame(arff.loadarff(io.StringIO(bytes_('rice','Rice_Cammeo_Osmancik.arff').decode()))[0]);a=sample(a);yield 'Rice',a.iloc[:,:-1].to_numpy(float),(a.iloc[:,-1]==b'Cammeo').to_numpy(float),a.iloc[:,0].to_numpy(float)
if __name__=='__main__':
 for n,x,y,g in new(): print(n,x.shape,y.mean(),(g>np.median(g)).mean(),np.isfinite(x).all())
