"""Independent data sources, not used in round 1 or development.
Fixed deterministic finite frames; no outcome-dependent row selection except complete cases.
"""
import sys,io,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_design import csv,excel,bytes_
import numpy as np,pandas as pd
def frame(a,maxn=1800):
 return a.iloc[np.linspace(0,len(a)-1,min(len(a),maxn),dtype=int)].reset_index(drop=True)
def fresh():
 a=csv('adult','adult.data',header=None,skipinitialspace=True,na_values='?').dropna()
 a=frame(a);x=pd.get_dummies(a.iloc[:,:14].drop(columns=[2]),dtype=float)
 yield 'AdultCensus',x.to_numpy(float),(a[14]=='>50K').to_numpy(float),a[0].to_numpy(float)
 a=excel('credit','default of credit card clients.xls',header=1);a=frame(a)
 yield 'CreditDefault',a.iloc[:,1:-1].to_numpy(float),a.iloc[:,-1].to_numpy(float),a['LIMIT_BAL'].to_numpy(float)
 a=csv('seoul','SeoulBikeData.csv',encoding='latin1').dropna();a=frame(a);a=a.drop(columns='Date')
 target='Rented Bike Count';group='Temperature(°C)';x=pd.get_dummies(a.drop(columns=target),dtype=float)
 yield 'SeoulBike',x.to_numpy(float),a[target].to_numpy(float),a[group].to_numpy(float)
 a=csv('news','OnlineNewsPopularity/OnlineNewsPopularity.csv');a.columns=a.columns.str.strip();a=frame(a)
 yield 'OnlineNews',a.drop(columns=['url','shares','timedelta']).to_numpy(float),np.log1p(a.shares.to_numpy(float)),a.n_tokens_content.to_numpy(float)
 a=csv('supercon','train.csv');a=frame(a,1600)
 yield 'Superconductivity',a.iloc[:,:-1].to_numpy(float),a.iloc[:,-1].to_numpy(float),a.iloc[:,0].to_numpy(float)
 with zipfile.ZipFile(io.BytesIO(bytes_('bank','bank.zip'))) as z:a=pd.read_csv(io.BytesIO(z.read('bank-full.csv')),sep=';')
 a=frame(a);x=pd.get_dummies(a.drop(columns=['y','duration']),dtype=float)
 yield 'BankMarketing',x.to_numpy(float),(a.y=='yes').to_numpy(float),a.age.to_numpy(float)
 a=csv('airquality','AirQualityUCI.csv',sep=';',decimal=',').dropna(axis=1,how='all').dropna()
 a=a.replace(-200,np.nan).dropna(subset=['CO(GT)','PT08.S1(CO)','PT08.S2(NMHC)','PT08.S3(NOx)','PT08.S4(NO2)','PT08.S5(O3)','T','RH','AH'])
 a=frame(a);cols=['PT08.S1(CO)','PT08.S2(NMHC)','PT08.S3(NOx)','PT08.S4(NO2)','PT08.S5(O3)','T','RH','AH']
 yield 'AirQuality',a[cols].to_numpy(float),a['CO(GT)'].to_numpy(float),a['T'].to_numpy(float)
 a=csv('auto','automobile/imports-85.data',header=None,na_values='?').dropna(subset=[25,13]);x=pd.get_dummies(a.iloc[:,:25],dtype=float).fillna(0)
 yield 'Automobile',x.to_numpy(float),a[25].to_numpy(float),a[13].to_numpy(float)
 a=csv('hardware','machine.data',header=None);x=a.iloc[:,2:8].to_numpy(float)
 yield 'ComputerHardware',x,a[8].to_numpy(float),a[3].to_numpy(float)
 a=np.loadtxt(io.BytesIO(bytes_('naval','UCI CBM Dataset/data.txt')));a=a[np.linspace(0,len(a)-1,1800,dtype=int)]
 yield 'NavalPropulsion',a[:,:-2],a[:,-2],a[:,0]
if __name__=='__main__':
 for n,x,y,g in fresh():print(n,x.shape,np.isfinite(x).all(),np.isfinite(y).all(),min(sum(g>np.median(g)),sum(g<=np.median(g))))
