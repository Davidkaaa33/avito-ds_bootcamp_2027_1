import argparse
from pathlib import Path
import numpy as np
from finish_stack import load,dense,read,SpanCandidates,CatBoostClassifier,CatBoostRanker
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['prepare','classifier','ranker'],required=True);a=p.parse_args();train,val,test=read(a.archive)
 if a.mode=='prepare':
  gen=SpanCandidates(r['target'] for r in train)
  for split,rows in [('train',train),('val',val),('test',test)]:
   k,g,pos,w,s=load(a.out,split);X=dense(rows,gen,k,g,s);np.save(a.out/f'{split}_dense.npy',X);print(split,X.shape,flush=True)
  return
 k,g,pos,w,_=load(a.out,'train');X=np.load(a.out/'train_dense.npy');active=w[g]>0;order=np.flatnonzero(active);order=order[np.argsort(g[order],kind='stable')];weights=w[g];counts=np.bincount(g[pos],minlength=len(w));sample=weights[order]/np.where(pos[order],np.sqrt(counts[g[order]]),1)
 if a.mode=='classifier':
  m=CatBoostClassifier(iterations=260,depth=5,learning_rate=.07,l2_leaf_reg=6,verbose=False,thread_count=5,random_seed=42,allow_writing_files=False);m.fit(X[order],pos[order].astype(int),sample_weight=sample)
 else:
  m=CatBoostRanker(iterations=220,depth=5,learning_rate=.07,l2_leaf_reg=6,loss_function='QuerySoftMax',verbose=False,thread_count=5,random_seed=42,allow_writing_files=False);m.fit(X[order],pos[order].astype(int),group_id=g[order],group_weight=weights[order])
 for split in ('val','test'):
  A=np.load(a.out/f'{split}_dense.npy');z=m.predict(A,prediction_type='RawFormulaVal') if a.mode=='classifier' else m.predict(A);np.save(a.out/f'{split}_{a.mode}.npy',z)
 print('fit',a.mode,flush=True)
if __name__=='__main__':main()
