"""Complete Case 1 EDA: original DSA.ipynb exploratory analysis + extended diagnostics.
AI-assisted consolidation. No model training or modification of input data.
Run from project root: python case1_eda.py --data-dir Data
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent/'Data')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'case1_eda_results')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data = {k: pd.read_csv(args.data_dir/f'{k}1.csv') for k in ('train','test')}
    quality, distributions, categories = [], [], []
    def save(fig, name):
        fig.tight_layout(); fig.savefig(out/name, dpi=150); plt.close(fig)
    def features(d):
        n,p,dp = d.speed_rpm,d.power_w,d.outlet_pressure_bar-d.inlet_pressure_bar
        return pd.DataFrame({'speed_rpm':n,'power_w':p,'delta_p_bar':dp,'power_per_rpm':p/(n+1e-12),'power_over_delta_p':p/(abs(dp)+1e-12),'speed_x_delta_p':n*dp})
    for label,d in data.items():
        print(f'\n{label}: {d.shape}\n{d.head().to_string(index=False)}')
        d.head().to_csv(out/f'{label}_preview.csv',index=False)
        quality.append(dict(dataset=label,rows=len(d),columns=len(d.columns),missing=d.isna().sum().sum(),duplicates=d.duplicated().sum()))
        pd.DataFrame({'dtype':d.dtypes.astype(str),'missing':d.isna().sum(),'unique':d.nunique()}).to_csv(out/f'{label}_column_integrity.csv')
        fig,ax=plt.subplots(figsize=(10,4)); ax.imshow(d.isna().to_numpy().T,aspect='auto',cmap='viridis',vmin=0,vmax=1); ax.set(yticks=range(len(d.columns)),yticklabels=d.columns,xlabel='Observation',title=f'{label}: missing values (yellow = missing)'); save(fig,f'{label}_missing.png')
        numeric=d.select_dtypes(include='number'); stats=numeric.describe().T; stats['variance']=numeric.var(); stats['mode']=numeric.mode().iloc[0]; stats.to_csv(out/f'{label}_descriptive_statistics.csv')
        for c in d.columns:
            if c in numeric:
                fig,ax=plt.subplots(1,2,figsize=(9,3.5)); v=d[c].dropna(); ax[0].hist(v,bins=30,edgecolor='black'); ax[0].set(xlabel=c,ylabel='Frequency'); ax[1].boxplot(v); ax[1].set(ylabel=c,xticks=[]); fig.suptitle(f'{label}: {c}'); save(fig,f'{label}_{c}_distribution.png')
            else:
                counts=d[c].value_counts(dropna=False); fig,ax=plt.subplots(figsize=(7,3.5)); counts.plot.bar(ax=ax); ax.set(title=f'{label}: {c}',ylabel='Count'); save(fig,f'{label}_{c}_distribution.png')
                for value,count in counts.items(): categories.append(dict(dataset=label,feature=c,value=value,count=count))
        f=features(d); f['flow_m3_h']=d.flow_m3_h
        for c in f: distributions.append(dict(dataset=label,feature=c,min=f[c].min(),max=f[c].max(),mean=f[c].mean(),sd=f[c].std(),missing=f[c].isna().sum()))
    pd.DataFrame(quality).to_csv(out/'quality.csv',index=False); pd.DataFrame(categories).to_csv(out/'categorical_counts.csv',index=False); pd.DataFrame(distributions).to_csv(out/'distributions.csv',index=False)
    tr,te=data['train'],data['test']; X,V=features(tr),features(te); n=tr.speed_rpm/1000; y=tr.flow_m3_h; dp=X.delta_p_bar
    order=tr.elapsed_s.argsort().to_numpy(); pd.DataFrame([dict(feature=c,lag1=tr.iloc[order][c].autocorr()) for c in ['speed_rpm','power_w','flow_m3_h']]+[dict(feature='delta_p_bar',lag1=dp.iloc[order].autocorr())]).to_csv(out/'autocorrelation.csv',index=False)
    raw=X.iloc[:,:3]; test=V.iloc[:,:3]; scaler=StandardScaler().fit(raw); xt=scaler.transform(raw); xv=scaler.transform(test); nn=NearestNeighbors(n_neighbors=2).fit(xt)
    p=tr.power_w; L=np.column_stack([n,p,dp,n*p,n*dp,p*dp,n*n,p*p,dp*dp,n**3]); outside=((test<raw.min())|(test>raw.max()))
    pd.DataFrame([dict(train_nn_median=np.median(nn.kneighbors(xt)[0][:,1]),test_nn_median=np.median(nn.kneighbors(xv,n_neighbors=1)[0][:,0]),test_outside_raw_range=outside.any(axis=1).sum(),condition_number=np.linalg.cond(StandardScaler().fit_transform(L)),train_duplicates=tr.duplicated().sum(),test_duplicates=te.duplicated().sum(),train_missing=tr.isna().sum().sum(),test_missing=te.isna().sum().sum())]).to_csv(out/'coverage.csv',index=False)
    fig,ax=plt.subplots(2,3,figsize=(12,7)); safe_n=n.replace(0,np.nan)
    for a,z,w,xlab,ylab in zip(ax.ravel(),[n,n,n,y,n,tr.elapsed_s],[y,dp,p,dp,y/safe_n,y],['Speed (krpm)']*3+['Flow (m³/h)','Speed (krpm)','Elapsed (s)'],['Flow (m³/h)','Pressure rise (bar)','Power (W)','Pressure rise (bar)','Q/n','Flow (m³/h)']): a.scatter(z,w,c=n,s=9); a.set(xlabel=xlab,ylabel=ylab)
    save(fig,'physics_eda.png')
    fig,ax=plt.subplots(1,3,figsize=(11,3.5))
    for a,c in zip(ax,raw.columns):
        bins=np.histogram_bin_edges(pd.concat([raw[c],test[c]]),bins=20); a.hist(raw[c],bins=bins,density=True,alpha=.5,label='train'); a.hist(test[c],bins=bins,density=True,alpha=.5,label='test'); a.set_title(c); a.legend()
    save(fig,'coverage.png')
    fig,ax=plt.subplots(1,2,figsize=(9,4)); ax[0].scatter(n,dp/safe_n**2,s=10); ax[1].scatter(n,p/safe_n**3,s=10); ax[0].set(xlabel='Speed (krpm)',ylabel='Δp/n²'); ax[1].set(xlabel='Speed (krpm)',ylabel='P/n³'); save(fig,'affinity_diagnostics.png')
    print(f'\nEDA complete. Results: {out.resolve()}')

if __name__=='__main__':
    main()
