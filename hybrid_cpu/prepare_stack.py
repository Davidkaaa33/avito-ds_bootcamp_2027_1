import argparse,pickle
from pathlib import Path
from scipy.sparse import save_npz
from span_generator import SpanCandidates
from features_v2 import read
from joint_v2 import matrix

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);train,val,test=read(a.archive);gen=SpanCandidates(r['target'] for r in train)
 for split,rows in [('train',train),('val',val),('test',test)]:
  X,keys,groups,pos,w=matrix(rows,gen)
  save_npz(a.out/(split+'_joint.npz'),X)
  with (a.out/(split+'_keys.pkl')).open('wb') as f:pickle.dump((keys,groups,pos,w),f)
  print(split,X.shape,flush=True)
if __name__=='__main__':main()
