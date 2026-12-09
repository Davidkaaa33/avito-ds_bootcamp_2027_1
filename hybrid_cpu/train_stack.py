import argparse,pickle
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from joint_v2 import fit
from features_v2 import read
from grouping import grouped_ids

def load(p,split):
 X=load_npz(p/(split+'_joint.npz'))
 with (p/(split+'_keys.pkl')).open('rb') as f:k,g,pos,w=pickle.load(f)
 return X,k,g,pos,w

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fold',type=int,required=True,choices=range(4));a=p.parse_args();rows=read(a.archive)[0];X,k,g,pos,w=load(a.out,'train')
 strata=[r['vertical']+'/'+str(r['target']!='NONE') for r in rows];groups=grouped_ids(rows)
 splitter=StratifiedGroupKFold(3,shuffle=True,random_state=2026)
 folds=list(splitter.split(np.arange(len(rows)),strata,groups))
 for fit_idx,held_idx in folds:
  if set(groups[fit_idx]) & set(groups[held_idx]):
   raise AssertionError('A dialogue group crosses an OOF boundary')
 if a.fold==3:
  mask=np.ones(len(rows),bool);targets=['val','test']
 else:
  mask=np.zeros(len(rows),bool);mask[folds[a.fold][0]]=True;targets=['oof']
 weights=w*mask;mi=(weights[g]>0);counts=np.bincount(g[pos],minlength=len(w));sample=weights[g[mi]]/np.where(pos[mi],np.sqrt(counts[g[mi]]),1)
 print('fit joint fold',a.fold,flush=True);beta=fit(X,g,pos,weights,.0003)
 print('fit logistic',flush=True);log=LogisticRegression(C=.25,solver='liblinear',max_iter=100,random_state=42).fit(X[mi],pos[mi],sample_weight=sample)
 for split in targets:
  if split=='oof':
   idx=np.flatnonzero(~mask[g]);Z=X[idx]
  else:
   Z,*_=load(a.out,split);idx=np.arange(Z.shape[0])
  np.savez_compressed(a.out/f'{split}_scores_{a.fold}.npz',idx=idx,joint=Z@beta,lexical=log.decision_function(Z))
  print('saved',split,len(idx),flush=True)
if __name__=='__main__':main()
