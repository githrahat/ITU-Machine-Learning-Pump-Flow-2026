"""NumPy-only models adapted from the group's M1.py and M2.py; AI-assisted revision."""
import numpy as np
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature,self.threshold,self.left,self.right,self.value=feature,threshold,left,right,value
class CustomDecisionTreeRegressor:
    def __init__(self,max_depth=6,min_samples_leaf=1):
        self.max_depth,self.min_samples_leaf=max_depth,min_samples_leaf
    def fit(self,X,y):
        self.root=self.build(np.asarray(X),np.asarray(y),0); return self
    def build(self,X,y,d):
        n=len(y); m=self.min_samples_leaf
        if d>=self.max_depth or n<2*m or np.ptp(y)==0: return Node(value=y.mean())
        total=y.sum(); best=total**2/n; split=None
        for j in range(X.shape[1]):
            order=np.argsort(X[:,j],kind='mergesort'); xs=X[order,j]; s=np.cumsum(y[order][:-1]); k=np.arange(1,n)
            score=s*s/k+(total-s)**2/(n-k)
            score=np.where((xs[1:]>xs[:-1])&(k>=m)&(n-k>=m),score,-np.inf)
            i=np.argmax(score)
            if score[i]>best+1e-12: best=score[i]; split=(j,(xs[i]+xs[i+1])/2)
        if split is None: return Node(value=y.mean())
        j,t=split; mask=X[:,j]<=t
        return Node(j,t,self.build(X[mask],y[mask],d+1),self.build(X[~mask],y[~mask],d+1))
    def predict(self,X):
        X=np.asarray(X); out=np.empty(len(X))
        def visit(node,idx):
            if node.value is not None: out[idx]=node.value; return
            mask=X[idx,node.feature]<=node.threshold; visit(node.left,idx[mask]); visit(node.right,idx[~mask])
        visit(self.root,np.arange(len(X))); return out
    def depth(self,node=None):
        if node is None: node=self.root
        return 0 if node.value is not None else 1+max(self.depth(node.left),self.depth(node.right))
class CustomMLPRegressor:
    def __init__(self,hidden=(32,16),activation='relu',lr=.05,epochs=3000,seed=0):
        self.hidden,self.activation,self.lr,self.epochs,self.seed=hidden,activation,lr,epochs,seed
    def init_weights(self,n):
        rng=np.random.RandomState(self.seed); self.W=[]; self.b=[]; sizes=[n,*self.hidden,1]
        for a,b in zip(sizes[:-1],sizes[1:]):
            bound=np.sqrt(6/(a+b)); self.W.append(rng.uniform(-bound,bound,(a,b))); self.b.append(rng.uniform(-bound,bound,b))
    def forward(self,X):
        A=[X]; Z=[]
        for i,(w,b) in enumerate(zip(self.W,self.b)):
            z=A[-1]@w+b; Z.append(z); A.append(z if i==len(self.W)-1 else (np.maximum(z,0) if self.activation=='relu' else np.tanh(z)))
        return Z,A
    def gradients(self,X,y):
        Z,A=self.forward(X); delta=(A[-1]-y.reshape(-1,1))/len(X); dw=[None]*len(self.W); db=dw.copy()
        for i in reversed(range(len(self.W))):
            dw[i]=A[i].T@delta; db[i]=delta.sum(0)
            if i: delta=(delta@self.W[i].T)*((Z[i-1]>0) if self.activation=='relu' else 1-np.tanh(Z[i-1])**2)
        return dw,db
    def fit(self,X,y):
        self.init_weights(X.shape[1])
        for _ in range(self.epochs):
            dw,db=self.gradients(X,y)
            for i in range(len(self.W)): self.W[i]-=self.lr*dw[i]; self.b[i]-=self.lr*db[i]
        return self
    def predict(self,X): return self.forward(X)[1][-1].ravel()
