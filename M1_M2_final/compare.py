"""Common train-only CV, full refit, official test comparison. AI-assisted; review before submission."""
import argparse,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import KFold,ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
from models import CustomDecisionTreeRegressor,CustomMLPRegressor
from pathlib import Path as _Path
import sys
sys.path.insert(0,str(_Path(__file__).resolve().parent.parent / 'M3_Final'))
from M3 import make_features,load_data,GRID
from task1 import make_features as linear_features

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def predict(name,params,X,y,V):
    if name=='M2':
        sx=StandardScaler().fit(X); sy=StandardScaler().fit(y[:,None]); model=CustomMLPRegressor(**params); model.fit(sx.transform(X),sy.transform(y[:,None]).ravel()); return sy.inverse_transform(model.predict(sx.transform(V))[:,None]).ravel()
    if name=='M1': model=CustomDecisionTreeRegressor(**params)
    elif name=='M3': model=HistGradientBoostingRegressor(**params,random_state=42,early_stopping=False)
    else:
        k=params['columns']; X,V=X[:,:k],V[:,:k]; sx=StandardScaler().fit(X); X,V=sx.transform(X),sx.transform(V); model=LinearRegression()
    return model.fit(X,y).predict(V)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'results'); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    train=load_data(a.data_dir/'train1.csv'); y=train.flow_m3_h.to_numpy(); X=make_features(train).to_numpy(); L=linear_features(train).to_numpy(); folds=list(KFold(5,shuffle=True,random_state=42).split(X)); records=[]; winners={}
    grids={'Task1':{'columns':[3,6,10]},'M1':{'max_depth':[3,4,5,6,8,10],'min_samples_leaf':[1,3,5,10,20]},'M2':{'hidden':[(16,),(32,16)],'activation':['relu'],'lr':[.02,.05],'epochs':[1000,2000]},'M3':GRID}
    for name,grid in grids.items():
        F=L if name=='Task1' else X; rows=[]
        for params in ParameterGrid(grid):
            errors=[rmse(y[v],predict(name,params,F[t],y[t],F[v])) for t,v in folds]; row={'model':name,'params':json.dumps(params),'cv_rmse':float(np.mean(errors)),**{f'fold{i+1}':e for i,e in enumerate(errors)}}; rows.append(row)
        records+=rows; best=min(rows,key=lambda r:r['cv_rmse']); winners[name]=best; print(best,flush=True)
    pd.DataFrame(records).to_csv(a.output_dir/'cv_results.csv',index=False); (a.output_dir/'selected.json').write_text(json.dumps(winners,indent=2));
    # Reference checks on training-only synthetic and held-out examples.
    t,v=folds[0]; tree=CustomDecisionTreeRegressor(max_depth=3,min_samples_leaf=3).fit(X[t],y[t]); ref=DecisionTreeRegressor(max_depth=3,min_samples_leaf=3,random_state=42).fit(X[t],y[t]); checks={'tree_reference_max_difference':float(np.max(np.abs(tree.predict(X[v])-ref.predict(X[v])))), 'tree_depth':tree.depth()}
    rng=np.random.RandomState(1); xx=rng.randn(20,6); yy=rng.randn(20); net=CustomMLPRegressor(hidden=(6,4),activation='tanh',epochs=10); net.init_weights(6); dw,db=net.gradients(xx,yy); errs=[]
    for P,G in zip(net.W+net.b,dw+db):
        for idx in np.ndindex(P.shape):
            old=P[idx]; P[idx]=old+1e-6; plus=.5*np.mean((net.predict(xx)-yy)**2); P[idx]=old-1e-6; minus=.5*np.mean((net.predict(xx)-yy)**2); P[idx]=old; errs.append(abs((plus-minus)/2e-6-G[idx]))
    checks['gradient_max_absolute_error']=max(errs); assert max(errs)<1e-7
    # Same initialization, full batch SGD, no momentum or regularization.
    net=CustomMLPRegressor(hidden=(6,4),activation='tanh',lr=.05,epochs=10); net.init_weights(6); w=[z.copy() for z in net.W]; b=[z.copy() for z in net.b]; ref=MLPRegressor(hidden_layer_sizes=(6,4),activation='tanh',solver='sgd',learning_rate_init=.05,momentum=0,alpha=0,batch_size=len(xx),shuffle=False,random_state=0); ref.partial_fit(xx,yy); ref.coefs_=w; ref.intercepts_=b
    for _ in range(10): ref.partial_fit(xx,yy)
    net.fit(xx,yy); checks['nn_reference_max_difference']=float(np.max(np.abs(net.predict(xx)-ref.predict(xx)))); assert checks['nn_reference_max_difference']<1e-8
    (a.output_dir/'correctness.json').write_text(json.dumps(checks,indent=2)); print(checks,flush=True)
    test=load_data(a.data_dir/'test1.csv'); truth=test.flow_m3_h.to_numpy(); V=make_features(test).to_numpy(); LV=linear_features(test).to_numpy(); results=[]; preds={'actual':truth}
    for name,best in winners.items():
        pred=predict(name,json.loads(best['params']),L if name=='Task1' else X,y,LV if name=='Task1' else V); assert pred.shape==truth.shape and np.isfinite(pred).all(); preds[name]=pred; results.append({'model':name,'cv_rmse':best['cv_rmse'],'MAE':mean_absolute_error(truth,pred),'RMSE':rmse(truth,pred),'R2':r2_score(truth,pred),'train_rows':len(y),'test_rows':len(truth)})
    pd.DataFrame(preds).to_csv(a.output_dir/'predictions.csv',index=False); pd.DataFrame(results).to_csv(a.output_dir/'comparison.csv',index=False); print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
