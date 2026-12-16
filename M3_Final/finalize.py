"""AI-assisted convergence-checked SVR search; no test data used for selection."""
import argparse,json,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold,TimeSeriesSplit,ParameterGrid
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.exceptions import ConvergenceWarning
from M3 import load_data,make_features
from threadpoolctl import threadpool_limits

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();here=Path(__file__).parent;out=here/'results';out.mkdir(exist_ok=True)
 tr=load_data(a.data_dir/'train1.csv');X=make_features(tr);y=tr.flow_m3_h.to_numpy();order=np.argsort(tr.elapsed_s.to_numpy());folds=list(KFold(5,shuffle=True,random_state=42).split(X));rows=[]
 def fit(params,t):
  m=make_pipeline(StandardScaler(),SVR(**params,max_iter=2000000,tol=.01));
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',ConvergenceWarning);m.fit(X.iloc[t],y[t])
  return m
 grid={'C':[300,1000,3000,6000],'gamma':['scale',.03,.1],'epsilon':[.05,.2]}
 if a.resume:
  rows=pd.read_csv(out/'M3b_grid.csv').to_dict('records')
  assert len(rows)==len(list(ParameterGrid(grid)))
 for params in ([] if a.resume else ParameterGrid(grid)):
  scores=[];statuses=[];iterations=[]
  for t,v in folds:
   m=fit(params,t);statuses.append(int(m[-1].fit_status_));iterations.append(int(m[-1].n_iter_));scores.append(float(np.sqrt(mean_squared_error(y[v],m.predict(X.iloc[v])))))
  rows.append({**params,'mean_rmse':np.mean(scores),'std_rmse':np.std(scores),'converged':not any(statuses),'max_iterations':max(iterations),**{f'fold{i+1}':s for i,s in enumerate(scores)}});print(rows[-1],flush=True)
  pd.DataFrame(rows).to_csv(out/'M3b_grid.csv',index=False)
 valid=[r for r in rows if r['converged']];best=min(valid,key=lambda r:r['mean_rmse']);params={k:best[k] for k in grid};config={'params':params,'tol':.01,'max_iter':2000000,'cv_rmse':best['mean_rmse'],'train_sha256':hashlib.sha256((a.data_dir/'train1.csv').read_bytes()).hexdigest()};(out/'frozen_config.json').write_text(json.dumps(config,indent=2));audit=[]
 for label,splits in [('shuffled',folds),('blocked',[(order[t],order[v]) for t,v in KFold(5).split(order)]),('expanding',[(order[t],order[v]) for t,v in TimeSeriesSplit(5).split(order)])]:
  for i,(t,v) in enumerate(splits):
   m=fit(params,t);assert m[-1].fit_status_==0;audit.append(dict(strategy=label,fold=i+1,iterations=int(m[-1].n_iter_),fit_status=0,rmse=np.sqrt(mean_squared_error(y[v],m.predict(X.iloc[v])))))
 m=fit(params,np.arange(len(y)));assert m[-1].fit_status_==0;pd.DataFrame(audit).to_csv(out/'convergence_audit.csv',index=False);joblib.dump(m,out/'M3b.joblib');te=load_data(a.data_dir/'test1.csv');truth=te.flow_m3_h.to_numpy();pred=m.predict(make_features(te));assert np.isfinite(pred).all();np.testing.assert_allclose(joblib.load(out/'M3b.joblib').predict(make_features(te)),pred);prev=pd.read_csv(here/'predictions.csv');np.testing.assert_allclose(prev.actual,truth);prev=prev.rename(columns={'M3':'M3a'});prev['M3b']=pred;prev.to_csv(out/'predictions.csv',index=False);old=pd.read_csv(here/'comparison.csv');old.loc[old.model=='M3','model']='M3a';result=dict(model='M3b',cv_rmse=best['mean_rmse'],MAE=mean_absolute_error(truth,pred),RMSE=np.sqrt(mean_squared_error(truth,pred)),R2=r2_score(truth,pred),train_rows=len(y),test_rows=len(truth));pd.concat([old,pd.DataFrame([result])]).to_csv(out/'comparison.csv',index=False);print(config,result,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
