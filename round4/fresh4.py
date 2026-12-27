import sys,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_design import csv,bytes_
import pandas as pd,numpy as np
from scipy.io import arff
def sample(a,n=1800):return a.iloc[np.linspace(0,len(a)-1,min(n,len(a)),dtype=int)].reset_index(drop=True)
def cat(a):
 return pd.get_dummies(a.astype(str),dtype=float).to_numpy(float)
def rankgroup(a):
 # Sum lexicographic codes from the first four pre-outcome features, deterministic.
 return sum(pd.Categorical(a.iloc[:,j]).codes for j in range(min(4,a.shape[1]))).astype(float)
def new4():
 a=sample(csv('mushroom','agaricus-lepiota.data',header=None));f=a.iloc[:,1:]
 yield 'Mushroom',cat(f),(a.iloc[:,0]=='p').to_numpy(float),rankgroup(f)
 a=csv('car','car.data',header=None);f=a.iloc[:,:-1]
 yield 'CarEvaluation',cat(f),(a.iloc[:,-1]!='unacc').to_numpy(float),rankgroup(f)
 a=csv('voting','house-votes-84.data',header=None);f=a.iloc[:,1:]
 yield 'CongressionalVoting',cat(f),(a.iloc[:,0]=='democrat').to_numpy(float),rankgroup(f)
 a=csv('heart','processed.cleveland.data',header=None,na_values='?').dropna();x=a.iloc[:,:-1].to_numpy(float)
 yield 'HeartCleveland',x,(a.iloc[:,-1]>0).to_numpy(float),x[:,0]
 a=sample(pd.DataFrame(arff.loadarff(io.StringIO(bytes_('phishing','Training Dataset.arff').decode()))[0]));f=a.iloc[:,:-1].map(lambda x:float(x));x=f.to_numpy(float)
 yield 'PhishingWebsites',x,(a.iloc[:,-1]==b'1').to_numpy(float),x[:,:8].sum(1)
 a=sample(csv('htru','HTRU_2.csv',header=None));x=a.iloc[:,:-1].to_numpy(float)
 yield 'HTRU2',x,a.iloc[:,-1].to_numpy(float),x[:,0]
 a=csv('churn','Customer Churn.csv');x=a.iloc[:,:-1].to_numpy(float)
 yield 'IranianChurn',x,a.iloc[:,-1].to_numpy(float),x[:,1]
 a=csv('earlydiabetes','diabetes_data_upload.csv');f=a.iloc[:,:-1];x=pd.get_dummies(f,dtype=float).to_numpy(float)
 yield 'EarlyDiabetes',x,(a.iloc[:,-1]=='Positive').to_numpy(float),a.iloc[:,0].to_numpy(float)
 a=csv('cervical','risk_factors_cervical_cancer.csv',na_values='?');f=a.iloc[:,:-4];x=f.fillna(-1).to_numpy(float)
 yield 'CervicalRisk',x,a.Biopsy.to_numpy(float),a.Age.to_numpy(float)
 a=sample(pd.read_csv(io.BytesIO(bytes_('skin','Skin_NonSkin.txt')),sep=r'\s+',header=None));x=a.iloc[:,:-1].to_numpy(float)
 yield 'SkinSegmentation',x,(a.iloc[:,-1]==1).to_numpy(float),x[:,0]
 a=csv('tic','tic-tac-toe.data',header=None);f=a.iloc[:,:-1]
 yield 'TicTacToe',cat(f),(a.iloc[:,-1]=='positive').to_numpy(float),rankgroup(f)
if __name__=='__main__':
 for n,x,y,g in new4():print(n,x.shape,y.mean(),(g>np.median(g)).mean(),np.isfinite(x).all())
