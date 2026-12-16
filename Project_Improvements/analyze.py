"""Supplementary diagnostics; frozen official predictions, training-only experiments. AI-assisted."""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold,TimeSeriesSplit,ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'M1_M2_final'))
from compare import predict,rmse
from M3 import make_features
from task1 import make_features as linear_features
from models import CustomDecisionTreeRegressor,CustomMLPRegressor

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);a=p.parse_args();root=Path(__file__).parent;o=root/'results';o.mkdir(exist_ok=True)
 tr,te=[pd.read_csv(a.data_dir/f) for f in ['train1.csv','test1.csv']]; y=tr.flow_m3_h.to_numpy(); X=make_features(tr); V=make_features(te); L=linear_features(tr); folds=list(KFold(5,shuffle=True,random_state=42).split(X)); order=np.argsort(tr.elapsed_s.to_numpy()); chrono=[(order[t],order[v]) for t,v in TimeSeriesSplit(5).split(order)]; blocked=[(order[t],order[v]) for t,v in KFold(5).split(order)]
 selected=json.loads((root.parent/'M1_M2_final/results/selected.json').read_text()); params={k:json.loads(v['params']) for k,v in selected.items()}; rng=np.random.default_rng(42)
 def save(rows,name): pd.DataFrame(rows).to_csv(o/(name+'.csv'),index=False)
 def scores(name,par,F,splits): return [rmse(y[v],predict(name,par,F[t],y[t],F[v])) for t,v in splits]
 def record(rows,name,variant,errs): rows.append(dict(model=name,variant=variant,mean=np.mean(errs),sd=np.std(errs,ddof=1),**{f'fold{i+1}':e for i,e in enumerate(errs)}))
 n=tr.speed_rpm/1000
 if not (o/'ablation.csv').exists():
  rows=[]
  for name,par in params.items():
   F=(L if name=='Task1' else X).to_numpy(); record(rows,name,'shuffled_saved',[selected[name][f'fold{i+1}'] for i in range(5)])
   for label,splits in [('expanding_time',chrono),('blocked_equal_size',blocked)]: record(rows,name,label,scores(name,par,F,splits))
  save(rows,'validation_sensitivity'); print('validation done',flush=True)
  ed=[]
  for label,d in [('train',tr),('test',te)]:
   f=make_features(d); f['flow_m3_h']=d.flow_m3_h
   for c in f: ed.append(dict(dataset=label,feature=c,min=f[c].min(),max=f[c].max(),mean=f[c].mean(),sd=f[c].std(),missing=f[c].isna().sum()))
  save(ed,'distributions'); save([dict(feature=c,lag1=tr.sort_values('elapsed_s')[c].autocorr()) for c in ['speed_rpm','power_w','flow_m3_h']]+[dict(feature='delta_p_bar',lag1=X.iloc[order].delta_p_bar.autocorr())],'autocorrelation')
  s=StandardScaler().fit(X.iloc[:,:3]); xt=s.transform(X.iloc[:,:3]); xv=s.transform(V.iloc[:,:3]); nn=NearestNeighbors(n_neighbors=2).fit(xt); dtrain=nn.kneighbors(xt)[0][:,1]; dtest=nn.kneighbors(xv,n_neighbors=1)[0][:,0]; save([dict(train_nn_median=np.median(dtrain),test_nn_median=np.median(dtest),test_outside_raw_range=((V.iloc[:,:3]<X.iloc[:,:3].min())|(V.iloc[:,:3]>X.iloc[:,:3].max())).any(axis=1).sum(),condition_number=np.linalg.cond(StandardScaler().fit_transform(L)),train_duplicates=tr.duplicated().sum(),test_duplicates=te.duplicated().sum(),train_missing=tr.isna().sum().sum(),test_missing=te.isna().sum().sum())],'coverage')
  n=tr.speed_rpm/1000; dp=X.delta_p_bar; fig,ax=plt.subplots(2,3,figsize=(12,7));
  for a0,z,w,xlab,ylab in zip(ax.ravel(),[n,n,n,tr.flow_m3_h,n,tr.elapsed_s],[y,dp,tr.power_w,dp,y/n,y],['Speed (krpm)']*3+['Flow','Speed (krpm)','Elapsed (s)'],['Flow','Pressure rise (bar)','Power (W)','Pressure rise (bar)','Q/n','Flow']): a0.scatter(z,w,c=n,s=9);a0.set(xlabel=xlab,ylabel=ylab)
  fig.tight_layout();fig.savefig(o/'physics_eda.png',dpi=150);plt.close(fig)
  fig,ax=plt.subplots(1,3,figsize=(10,3));
  for a0,c in zip(ax,X.columns[:3]): a0.hist(X[c],bins=20,density=True,alpha=.5,label='train');a0.hist(V[c],bins=20,density=True,alpha=.5,label='test');a0.set_title(c);a0.legend()
  fig.tight_layout();fig.savefig(o/'coverage.png',dpi=150);plt.close(fig)
  # Fixed hyperparameter ablation: not a separately optimized comparison.
  raw=X.iloc[:,:3].to_numpy(); affinity=np.column_stack([raw,dp/n**2,tr.power_w/n**3]); rows=[]
  for name in ['M1','M2','M3']:
   for label,F in [('speed',raw[:,:1]),('speed_power',raw[:,:2]),('raw_three',raw),('current',X.to_numpy()),('affinity',affinity)]: record(rows,name,label,scores(name,params[name],F,folds))
  save(rows,'ablation');print('ablation done',flush=True)
 if not (o/'alternative_models.csv').exists():
  rows=[]
  for seed in range(5): record(rows,'M2',f'seed_{seed}',scores('M2',{**params['M2'],'seed':seed},X.to_numpy(),folds))
  for epochs in [3000,5000]: record(rows,'M2',f'epochs_{epochs}',scores('M2',{**params['M2'],'epochs':epochs},X.to_numpy(),folds))
  save(rows,'nn_sensitivity');print('nn done',flush=True)
  rows=[]
  for name,grid in [('RF',{'n_estimators':[100,200],'max_depth':[None,10],'min_samples_leaf':[1,3]}),('SVR',{'C':[10,100,1000],'gamma':['scale',.1],'epsilon':[.05,.2]}),('Ridge',{'alpha':[.001,.01,.1,1]})]:
   for par in ParameterGrid(grid):
    def model(): return RandomForestRegressor(**par,random_state=42,n_jobs=1) if name=='RF' else make_pipeline(StandardScaler(),SVR(**par) if name=='SVR' else Ridge(**par))
    F=L.to_numpy() if name=='Ridge' else X.to_numpy(); errs=[rmse(y[v],model().fit(F[t],y[t]).predict(F[v])) for t,v in folds];record(rows,name,json.dumps(par),errs)
  save(rows,'alternative_models');print('alternatives done',flush=True)
 pred=pd.read_csv(root.parent/'M1_M2_final/results/predictions.csv'); assert np.allclose(pred.actual,te.flow_m3_h); rows=[]; bins=np.quantile(y,[1/3,2/3]); groups=np.digitize(pred.actual,bins)
 fig,ax=plt.subplots(2,2,figsize=(9,7));
 for a0,name in zip(ax.ravel(),params):
  r=pred.actual-pred[name];a0.scatter(pred.actual,r,s=12);a0.axhline(0,color='black');a0.set(title=name,xlabel='Actual flow',ylabel='Residual');
  for g in range(3):
   z=r[groups==g];rows.append(dict(model=name,region=['low','medium','high'][g],n=len(z),mae=abs(z).mean(),rmse=np.sqrt(np.mean(z*z)),bias=z.mean()))
 save(rows,'regional_errors');fig.tight_layout();fig.savefig(o/'residuals.png',dpi=150);plt.close(fig)
 e2=(pred.actual-pred.M2).to_numpy();e3=(pred.actual-pred.M3).to_numpy();rows=[]
 for block in [1,5,10]:
  ix=np.argsort(te.elapsed_s);u=e2[ix];v=e3[ix];idx=(rng.integers(0,len(u),size=(10000,int(np.ceil(len(u)/block)),1))+np.arange(block))%len(u);idx=idx.reshape(10000,-1)[:,:len(u)];diff=np.sqrt(np.mean(u[idx]**2,axis=1))-np.sqrt(np.mean(v[idx]**2,axis=1));rows.append(dict(block=block,observed=np.sqrt(np.mean(u*u))-np.sqrt(np.mean(v*v)),lower=np.quantile(diff,.025),upper=np.quantile(diff,.975)))
 save(rows,'paired_bootstrap')
 # Task0 fixed subset coefficient stability, not selection stability.
 terms=[(1,1),(1,2),(2,2),(2,3),(3,0),(3,1),(3,2),(3,3)];F=np.column_stack([n**i*y**j for i,j in terms]);pwr=tr.power_w.to_numpy();co=[]
 for _ in range(500):
  ix=rng.integers(0,len(y),len(y));m=LinearRegression().fit(F[ix],pwr[ix]);co.append(np.r_[m.intercept_,m.coef_])
 co=np.array(co);save([dict(term=str(t),median=np.median(co[:,i]),lower=np.quantile(co[:,i],.025),upper=np.quantile(co[:,i],.975)) for i,t in enumerate([(0,0)]+terms)],'task0_coefficient_stability')
 m=LinearRegression().fit(F,pwr); pred0=m.predict(F);save([dict(min_prediction=pred0.min(),negative_predictions=(pred0<0).sum(),observed_min=pwr.min(),observed_max=pwr.max())],'task0_physical_check')
 for depth in [1,3]:
  m=CustomDecisionTreeRegressor(max_depth=depth,min_samples_leaf=2).fit(np.ones((8,2)),np.arange(8));assert np.allclose(m.predict(np.ones((3,2))),3.5);assert m.depth()==0
 print('all diagnostics done',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
