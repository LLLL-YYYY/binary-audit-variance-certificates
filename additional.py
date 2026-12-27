"""Additional external confirmation, frozen estimator imported unchanged."""
import numpy as np,pandas as pd
from run_design import csv,run_one
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def ds():
 a=csv('forest','forestfires.csv');x=pd.get_dummies(a.drop(columns='area'),dtype=float);yield 'ForestFires',x.to_numpy(float),np.log1p(a.area.to_numpy(float)),a.temp.to_numpy(float)
 a=csv('qsar','qsar_aquatic_toxicity.csv',sep=';',header=None).to_numpy(float);yield 'QSARToxicity',a[:,:-1],a[:,-1],a[:,3]
 a=csv('facebook','dataset_Facebook.csv',sep=';');cols=['Page total likes','Type','Category','Post Month','Post Weekday','Post Hour','Paid','Total Interactions'];a=a[cols].dropna();x=pd.get_dummies(a.drop(columns='Total Interactions'),dtype=float);yield 'FacebookMetrics',x.to_numpy(float),np.log1p(a['Total Interactions'].to_numpy(float)),a['Page total likes'].to_numpy(float)
 a=csv('appliances','energydata_complete.csv').iloc[::8].reset_index(drop=True);x=a.drop(columns=['date','Appliances','rv1','rv2']);yield 'Appliances',x.to_numpy(float),a.Appliances.to_numpy(float),a.T_out.to_numpy(float)
 a=csv('communities','communities.data',header=None,na_values='?');x=a.iloc[:,5:-1].dropna(axis=1).to_numpy(float);yield 'Communities',x,a.iloc[:,-1].to_numpy(float),a.iloc[:,5].to_numpy(float)
 a=csv('wdbc','wdbc.data',header=None);yield 'WDBC',a.iloc[:,2:].to_numpy(float),(a[1]=='M').to_numpy(float),a.iloc[:,2].to_numpy(float)
if __name__=="__main__":
    out=[]; R=Path(__file__).parent/'results'
    for n,x,y,g in ds():
     jobs=[(n,x,y,g,'external2',m,sd) for m in ('Ridge','RF','GBR') for sd in range(200,220)]
     with ThreadPoolExecutor(3) as pool:
      for res in pool.map(lambda arg:run_one(*arg),jobs):out.extend(res)
     print(n, len(out), flush=True);pd.DataFrame(out).to_csv(R/'external2.csv',index=False)
