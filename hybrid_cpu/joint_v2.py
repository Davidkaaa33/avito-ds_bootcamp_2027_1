import json,math
import numpy as np
from scipy.sparse import vstack
from scipy.optimize import minimize
from sklearn.feature_extraction import FeatureHasher
from features_v2 import build,norm,CUES,TOKEN

def matrix(rows,gen):
 X,y,keys=build(rows,gen)
 def none_features():
  for r in rows:
   ts=json.loads(r['payload']);v=r['vertical'];f={'none_bias':1,'none_v:'+v:1,'none_nturn':math.log1p(len(ts))}
   for side in (False,True):
    text=norm(' '.join(t['text'] for t in ts if bool(t['side'])==side));prefix='none_'+str(side)
    for k,p in CUES.items():
     if p.search(text):f[prefix+k]=1;f[v+prefix+k]=1
    for w in set(TOKEN.findall(text)):f[prefix+w]=1
   yield f
 N=FeatureHasher(n_features=X.shape[1],dtype=np.float32).transform(none_features())
 X=vstack([X,N],format='csr');keys=keys+[(i,'NONE') for i in range(len(rows))]
 groups=np.asarray([i for i,s in keys]);pos=np.array([s==rows[i].get('target') for i,s in keys]);counts=np.bincount(groups[pos],minlength=len(rows))
 active=counts>0
 weights=np.array([5. if r['vertical']=='Services' else 1. for r in rows])*active
 return X,keys,groups,pos,weights

def fit(X,group,pos,w,reg):
 n=len(w);den=w.sum();pgroup=group[pos];wt=w[group]
 def fun(beta):
  z=X@beta
  maxima=np.full(n,-np.inf);np.maximum.at(maxima,group,z);exp=np.exp(z-maxima[group]);denom=np.bincount(group,weights=exp,minlength=n);pr=exp/denom[group]
  pm=np.full(n,-np.inf);np.maximum.at(pm,pgroup,z[pos]);pe=np.exp(z[pos]-pm[pgroup]);pd=np.bincount(pgroup,weights=pe,minlength=n);active=w>0
  loss=np.dot(w[active],(maxima[active]+np.log(denom[active]))-(pm[active]+np.log(pd[active])))/den+reg/2*np.dot(beta,beta)
  dz=pr*wt;dz[pos]-=pe/pd[pgroup]*w[pgroup];grad=np.asarray(X.T@dz).ravel()/den+reg*beta
  return loss,grad
 result=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-8,'gtol':1e-5,'maxcor':8});print('optimizer',result.nit,result.fun,result.message,flush=True);return result.x
