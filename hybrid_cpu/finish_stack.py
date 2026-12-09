import argparse,csv,json,math,pickle
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from catboost import CatBoostClassifier,CatBoostRanker
from sklearn.model_selection import StratifiedKFold
from features_v2 import read,amount,norm,CUES,DIG
from span_generator import SpanCandidates
from semantic_features import candidate_features,dialogue_features
from lexical_rank import amount_estimate
V=('Goods','Transport','Realty','Services')
def load(p,split):
 with (p/(split+'_keys.pkl')).open('rb') as f:k,g,pos,w=pickle.load(f)
 if split=='train':
  scores=np.zeros((len(k),2));seen=np.zeros(len(k),bool)
  for i in range(3):
   z=np.load(p/f'oof_scores_{i}.npz');j=z['idx'];scores[j]=np.stack([z['joint'],z['lexical']],axis=1);seen[j]=True
  assert seen.all()
 else:
  z=np.load(p/f'{split}_scores_3.npz');scores=np.stack([z['joint'],z['lexical']],axis=1)
 return k,g,pos,w,scores

def dense(rows,gen,keys,g,scores):
 per=[[] for _ in rows]
 for j,i in enumerate(g):per[i].append(j)
 features=[None]*len(keys)
 for i,r in enumerate(rows):
  ts=json.loads(r['payload']);v=r['vertical'];indices=per[i];zz=scores[indices];none=zz[-1];assert keys[indices[-1]]==(i,'NONE')
  top=zz.max(0);lse=logsumexp(zz,axis=0);cand=[]
  for j,t in enumerate(ts):
   if not t['side']:cand.extend((j,a,b,t['text'][a:b]) for a,b in gen(t['text']))
  assert len(cand)+1==len(indices)
  am=[amount(s,v) for j,a,b,s in cand];maxam=max(am,default=0)
  robust_am=[amount_estimate(s,v)[1] for j,a,b,s in cand];max_robust_am=max(robust_am,default=0)
  amount_members={}
  for n,value in enumerate(robust_am):
   if value>0: amount_members.setdefault(value,[]).append(n)
  dialogue_semantics=dialogue_features(ts)
  for n,((j,a,b,s),idx) in enumerate(zip(cand+[(0,0,0,'NONE')],indices)):
   assert keys[idx]==(i,s)
   z=scores[idx];is_none=s=='NONE';text=ts[j]['text'] if ts else '';l=norm(text[max(0,a-100):a]);rr=norm(text[b:b+100]);prev=norm(ts[j-1]['text'][-180:]) if j else '';nxt=norm(ts[j+1]['text'][:180]) if j+1<len(ts) else ''
   seller=next((norm(u['text'][-200:]) for u in reversed(ts[:j]) if u['side']),'');nextseller=next((norm(u['text'][:200]) for u in ts[j+1:] if u['side']),'');amt=0 if is_none else am[n]
   riv=[x for (j0,a0,b0,s0),x in zip(cand,am) if (j0!=j or b0<=a or a0>=b) and x>0]
   d=[*z,*(z-none),*(z-top),*(z-lse),*none,*top,*lse,*np.sum(zz>z,axis=0),*np.std(zz,axis=0),float(is_none),*[float(v==x) for x in V],len(cand),len(ts),len(set(keys[x][1] for x in indices)),j/max(1,len(ts)-1),a/max(1,len(text)),len(text),len(s),float(a==0),float(b==len(text)),float(not l.strip() and not rr.strip(' ?.!,)')),float(not rr.strip(' ?.!,)')),math.log1p(amt),math.log((amt+1)/(maxam+1)),sum(x>amt for x in riv),sum(x<amt for x in riv),sum(x==amt for x in riv),len(DIG.findall(s)),sum(ch.isdigit() for ch in s),float(bool(DIG.search(s))),float(' ' in s),float(',' in s),float('.' in s),float(any(ch.isalpha() for ch in s)),float('₽' in s),float('руб' in s.lower()),float('тыс' in s.lower()),float('к' in s.lower()),float('млн' in s.lower())]
   for txt in (l[-60:],rr[:60],prev,nxt,seller,nextseller):d.extend(float(bool(p.search(txt))) for p in CUES.values())
   # Numeric-equivalence features separate amount choice from exact surface choice.
   if not is_none and n < len(cand):
    members=amount_members.get(robust_am[n],[]) if robust_am[n]>0 else []
    if members:
     member_scores=zz[members]
     same_top=np.max(member_scores,axis=0)
     same_lse=logsumexp(member_scores,axis=0)
     same_rank=sorted(members,key=lambda q:(-float(np.mean(zz[q])),q)).index(n)
     d.extend([np.log1p(len(members)),same_rank/max(1,len(members)-1),
               *(np.clip(z-same_top,-20,20)/4),*(np.clip(same_lse-lse,-20,20)/4),
               np.log1p(sum(1 for q in members if cand[q][3]!=s)),
               np.log1p(sum(1 for q in members if cand[q][3]==s))])
    else:
     d.extend([0.0]*8)
    robust=robust_am[n]
    d.extend([np.log1p(robust)/16,
              np.log((robust+1)/(max_robust_am+1)) if robust>0 and max_robust_am>0 else 0.0,
              np.log((robust+1)/(amt+1)) if robust>0 and amt>0 else 0.0])
    d.extend(dialogue_semantics)
    d.extend(candidate_features(ts,j,a,b))
   else:
    d.extend([0.0]*11)
    d.extend(dialogue_semantics)
    d.extend([0.0]*28)
   features[idx]=d
 return np.asarray(features,dtype=np.float32)

def top(rows,keys,g,z,pen=0):
 d=[{} for _ in rows]
 for (i,s),x in zip(keys,z):d[i][s]=max(float(x),d[i].get(s,-np.inf))
 s=[];c=[]
 for x in d:
  none=x.pop('NONE')
  if not x:s.append('NONE');c.append(-np.inf);continue
  q=max(x,key=x.get);best=x[q];s.append(q);c.append(best-none-pen*math.log(sum(math.exp(t-best) for t in x.values())))
 return np.asarray(s,object),np.asarray(c)

def fit_thresholds(v,gold,s,c,idx):
 th={}
 for vert in V:
  ids=idx[(v[idx]==vert)&np.isfinite(c[idx])];target=np.count_nonzero((v[idx]==vert)&(gold[idx]!='NONE'));ids=ids[np.argsort(-c[ids],kind='stable')]
  if not len(ids):th[vert]=np.inf;continue
  ends=np.flatnonzero(np.r_[c[ids[:-1]]!=c[ids[1:]],True]);correct=np.cumsum(s[ids]==gold[ids]);f=2*correct[ends]/(target+ends+1);th[vert]=float(c[ids[ends[np.argmax(f)]]])
 return th
def apply(v,s,c,th):return np.where(c>=np.array([th[x] for x in v]),s,'NONE')
def metrics(v,gold,p):
 out={}
 for vert in V:
  m=v==vert;t=int(np.sum(m&(gold!='NONE')));n=int(np.sum(m&(p!='NONE')));correct=int(np.sum(m&(gold==p)&(gold!='NONE')));out[vert]={'F1':2*correct/max(1,t+n),'T':t,'P':n,'C':correct}
 return {'macro_f1':float(np.mean([x['F1'] for x in out.values()])), 'verticals':out}
def evaluate(v,gold,s,c,folds):
 p=np.full(len(v),'NONE',object)
 for cal,held in folds:p[held]=apply(v[held],s[held],c[held],fit_thresholds(v,gold,s,c,cal))
 return metrics(v,gold,p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();train,val,test=read(a.archive);datasets={}
 for split,rows in [('train',train),('val',val),('test',test)]:
  k,g,pos,w,scores=load(a.out,split);X=np.load(a.out/f'{split}_dense.npy');datasets[split]=(k,g,pos,w,scores,X);print(split,X.shape,flush=True)
 preds={}
 for split in ('val','test'):
  kk,gg,pp,ww,ss,XX=datasets[split];preds[split]={'joint':ss[:,0],'lexical':ss[:,1],'meta':np.load(a.out/f'{split}_classifier.npy'),'ranker':np.load(a.out/f'{split}_ranker.npy')}
  np.savez_compressed(a.out/f'{split}_stack_scores.npz',**preds[split])
 vv=np.asarray([r['vertical'] for r in val]);gold=np.asarray([r['target'] for r in val]);folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(val,[f"{v}/{y!='NONE'}" for v,y in zip(vv,gold)]));vvtest=np.asarray([r['vertical'] for r in test]);vk,vg,*_=datasets['val'];tk,tg,*_=datasets['test'];report=[];configs={}
 configs.update({name:{name:1} for name in preds['val']})
 configs['joint_lexical']={'joint':.5,'lexical':.5};configs['joint_meta']={'joint':.5,'meta':.5};configs['meta_ranker']={'meta':.5,'ranker':.5};configs['joint_ranker']={'joint':.5,'ranker':.5};configs['all']={name:.25 for name in preds['val']}
 results={}
 for name,mix in configs.items():
  for pen in (0.,.5,1.):
   z=sum(preds['val'][k]*w for k,w in mix.items());s,c=top(val,vk,vg,z,pen);r={'name':name,'penalty':pen,'cross_fitted':evaluate(vv,gold,s,c,folds),'all_val_calibrated':metrics(vv,gold,apply(vv,s,c,fit_thresholds(vv,gold,s,c,np.arange(len(val)))))};report.append(r);results[(name,pen)]=(s,c);print(name,pen,r['cross_fitted']['macro_f1'],flush=True)
 best=max(report,key=lambda r:r['cross_fitted']['macro_f1']);name,pen=best['name'],best['penalty'];s,c=results[(name,pen)];z=sum(preds['test'][k]*w for k,w in configs[name].items());st,ct=top(test,tk,tg,z,pen);pr=apply(vvtest,st,ct,fit_thresholds(vv,gold,s,c,np.arange(len(val))))
 with (a.out/'answer_stack.csv').open('w',encoding='utf8',newline='') as f:wr=csv.writer(f);wr.writerow(['chat_id','target_price']);wr.writerows((r['chat_id'],x) for r,x in zip(test,pr))
 (a.out/'stack_report.json').write_text(json.dumps(report,indent=2));(a.out/'stack_best.json').write_text(json.dumps(best,indent=2));print('BEST',json.dumps(best),flush=True)
if __name__=='__main__':main()
