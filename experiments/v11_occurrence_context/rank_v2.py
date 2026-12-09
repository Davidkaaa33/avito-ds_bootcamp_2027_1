"""CPU experiment: boundary-aware lexical ranker, dialogue presence, OOF tree stack."""
import argparse, json, zipfile, re, gc
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from cpu_rank import Gen, norm, PH, numval, CUES, metric

# Rich exact-span generator, preserving whitespace and compound prices.
class ExactGen(Gen):
 def __init__(self, targets):
  super().__init__(targets)
  for x in [r'тыс[а-яё]*\.?',r'млн\.?',r'мл\.?',r'мил\.?',r'лям(?:а|ов)?',r'т\.?',r'тыщ\.?',r'(?:тыс\.?|тысяч(?:а|и)?|млн\.?|миллион(?:а|ов)?)[ \u00a0\u202f]*(?:рублей|руб\.?|р\.?|₽)',r'руб(?:лей)?/?мес(?:яц)?|\+[ \u00a0\u202f]*ку|мр|тиш|ть']:
   self.suf.append(re.compile(x,re.I))
  self.num=re.compile(r"\d+(?:(?:[ \u00a0\u202f]*[.,:’'\`/-][ \u00a0\u202f]*|[ \u00a0\u202f](?=\d{3}(?!\d)))\d+)*")
  self.long=re.compile(r'(?i)[ .\t\u00a0\u202f]*(?:миллион[а-яё]*|млн\.?|мл\.?|мил\.?|лям[а-яё]*|[млкk]|тысяч[а-яё]*|тыс\.?|[₽$€]|\+)[ .\t\u00a0\u202f]*')
 def __call__(self,t):
  out=set(super().__call__(t)); t=PH.sub(lambda m:' '*len(m[0]),t)
  for m in self.num.finditer(t):
   units=list(re.finditer(r'\d+',m[0]))
   for i,x in enumerate(units):
    a=m.start()+x.start();starts={a}
    for pat in self.pre:
     p=pat.search(t[max(0,a-40):a]);
     if p:starts.add(a-len(p[0]))
    for y in units[i:]:
     end=m.start()+y.end();ends={end};p=self.long.match(t,end)
     if p:
      q=self.num.match(t,p.end());
      if q:ends.add(q.end())
     for b in list(ends):
      c=b+len(t[b:])-len(t[b:].lstrip(' \t\u00a0\u202f'))
      for pat in self.suf:
       q=pat.match(t,c)
       if q and not(q.end()<len(t) and t[q.end()-1].isalnum() and t[q.end()].isalnum()):ends.add(q.end())
     out.update((aa,bb) for aa in starts for bb in ends)
  return sorted(out)

VS=['Goods','Realty','Services','Transport']
WORD=re.compile(r'\w+|[^\w\s]',re.U)
def shape(t):return re.sub(r'\d+',lambda m:'D'+str(len(m[0])),t.lower().replace('ё','е'))
def clean(t):return PH.sub(' PLACE ',t.lower().replace('ё','е'))
def tok(t):return WORD.findall(t)
def ng(t,n):return (t[i:i+n] for i in range(len(t)-n+1))
def boundary_analyzer(doc):
 l,s,r,prev,nxt,turn,v=doc.split('\x01')
 features=['vert:'+v,'shape:'+s,'shape:'+v+':'+s]
 for p,x in [('L',l[-35:]+'#'),('R','#'+r[:35]),('S','#'+s+'#')]:
  for n in (2,3,4,5):
   features.extend(p+str(n)+':'+z for z in ng(x,n))
 for n in range(1,8):
  if len(l)>=n:features.extend(['ls:'+l[-n:],'vls:'+v+':'+l[-n:]])
  if len(r)>=n:features.extend(['rs:'+r[:n],'vrs:'+v+':'+r[:n]])
 for p,x in [('LW',tok(l)[-6:]),('RW',tok(r)[:6]),('PW',tok(prev)[-20:]),('NW',tok(nxt)[:20]),('TW',tok(turn))]:
  for n in (1,2,3):features.extend(p+':'+z for z in (' '.join(x[i:i+n]) for i in range(len(x)-n+1)))
  if p in ('LW','RW'):
   for i,w in enumerate(x[::-1] if p=='LW' else x):features.append(p+str(i)+':'+w)
 features.extend(['joint:'+l[-10:]+'#'+r[:10], 'jointshape:'+l[-7:]+'#'+s+'#'+r[:7]])
 return features

def extract(df,gen):
 docs=[[],[]];chatdocs=[];f=[];y=[];g=[];spans=[];starts=[0]
 for rid,row in enumerate(df.itertuples(index=False)):
  ts=json.loads(row.payload);texts=[t['text'] for t in ts];sides=[t['side'] for t in ts];ns=[norm(t) for t in texts];v=VS.index(row.vertical);gold=getattr(row,'target','NONE'); cand={}
  for i,t in enumerate(texts):
   if sides[i]:continue
   for a,b in gen(t):
    s=t[a:b]
    if s and s!='NONE':cand.setdefault(s,[]).append((i,a,b))
  chat=' '.join((' S ' if side else ' B ')+n for n,side in zip(ns,sides)); chatdocs.append('V'+str(v)+' '+chat[:900]+' '+chat[-1600:]); vals={s:numval(s) for s in cand};maxv=max(vals.values(),default=1);allprices=[numval(x) for t in texts for x in re.findall(r'\d+(?:[., ]\d+)*',t)];sellerprices=[numval(x) for t,side in zip(texts,sides) if side for x in re.findall(r'\d+(?:[., ]\d+)*',t)];
  for s,hits in cand.items():
   i,a,b=hits[-1];t=texts[i];left=t[max(0,a-100):a];right=t[b:b+100];prev=' '.join(ns[max(0,i-2):i])[-300:];nxt=' '.join(ns[i+1:i+3])[:240];p=norm(left);q=norm(right);sh=shape(s);value=vals[s]
   docs[0].append('\x01'.join(z.replace('\x01',' ') for z in (p,sh,q,prev,nxt,ns[i][:500],str(v))))
   docs[1].append('V'+str(v)+' PREV '+prev+' CUR '+p+' PRICE '+sh+' ENDPRICE '+q+' NEXT '+nxt)
   feat=[v,i/max(1,len(ts)-1),a/max(1,len(t)),b/max(1,len(t)),len(t),len(s),len(hits),len(cand),len(ts),np.log1p(value),value/max(1,maxv),sum(x>value for x in vals.values()),sum(x==value for x in vals.values()),sum(c.isdigit() for c in s),sum(c.isalpha() for c in s),int(bool(re.search(r'[₽$€]',s))),int(bool(re.search(r'[.,]',s))),int(' ' in s),int(not left.strip()),int(not right.strip()),int('?' in t),int(sides[i-1]) if i else -1,int(sides[i+1]) if i+1<len(ts) else -1,int(a>0 and t[a-1].isalnum()),int(b<len(t) and t[b].isalnum()),int(any(s in txt for txt,side in zip(texts,sides) if side)),sum(not side for side in sides),sum(side for side in sides),int(i==hits[0][0]),hits[0][0]/max(1,len(ts)-1),sum(s in x and x!=s for x in cand),sum(x in s and x!=s for x in cand),np.log1p(max(sellerprices,default=0)),np.log1p(max(allprices,default=0)),sum(x==value for x in sellerprices),int(value in (1,2,3,4,5,6,7,8,9,10,12,24,100)),int(1900<=value<=2030),int(value%100==0),int(value%1000==0)]
   for pat in CUES:feat.extend([bool(pat.search(z)) for z in [left[-40:],right[:40],t,prev,nxt,chat]])
   f.append(feat);y.append(s==gold);g.append(rid);spans.append(s)
  starts.append(len(spans))
 return docs,chatdocs,np.asarray(f,np.float32),np.asarray(y,np.int8),np.asarray(g,np.int32),np.asarray(spans,object),np.asarray(starts)

def lexical(d,frames):
 train=frames[0];y=d[0][3];g=d[0][4];folds=list(StratifiedKFold(4,shuffle=True,random_state=42).split(train,train.vertical+'_'+(train.target!='NONE').astype(str)));outs=[[],[],[]]
 for field,vec in [(0,TfidfVectorizer(analyzer=boundary_analyzer,min_df=3,max_features=130000,sublinear_tf=True,dtype=np.float32)),(1,TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=100000,sublinear_tf=True,dtype=np.float32)),(2,TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=100000,sublinear_tf=True,dtype=np.float32)),(3,TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True,dtype=np.float32))]:
  ischat=field>=2; docs=[a[1] if ischat else a[0][field] for a in d];X=vec.fit_transform(docs[0]);xt=[vec.transform(doc) for doc in docs[1:]]; yy=(train.target!='NONE').astype(int).values if ischat else y;idx=np.arange(len(train)) if ischat else g;p=np.zeros(len(yy),np.float32);pp=[np.zeros(x.shape[0],np.float32) for x in xt]
  print('vector',field,X.shape,X.nnz,flush=True)
  for k,(tr,va) in enumerate(folds):
   m=np.isin(idx,tr);n=np.isin(idx,va);model=LogisticRegression(C=8 if not ischat else 5,max_iter=90,solver='liblinear',class_weight={0:1,1:2} if not ischat else None);weights=np.where(train.vertical.values[idx[m]]=='Services',2.,1.);model.fit(X[m],yy[m],sample_weight=weights);p[n]=model.predict_proba(X[n])[:,1];print('fold',field,k,flush=True)
   for j,x in enumerate(xt):pp[j]+=model.predict_proba(x)[:,1]/len(folds)
  for j,q in enumerate([p,*pp]):outs[j].append(q[d[j][4]] if ischat else q)
  del X,xt,vec;gc.collect()
 return outs

def matrix(d,ps):
 a=np.column_stack([d[2],*ps]);st=d[6];extras=[]
 for p in ps:
  top=np.zeros(len(p),np.float32);delta=top.copy();avg=top.copy();order=top.copy();second=top.copy()
  for x,z in zip(st[:-1],st[1:]):
   if x==z:continue
   q=p[x:z];top[x:z]=q.max();delta[x:z]=q.max()-q;avg[x:z]=q.mean();order[x:z]=np.argsort(np.argsort(-q));second[x:z]=np.sort(q)[-2] if len(q)>1 else 0
  extras.extend([top,delta,avg,order,second])
 return np.column_stack([a,*extras])

def ranks(d,score):
 rank=[];conf=[];margin=[]
 for a,b in zip(d[6][:-1],d[6][1:]):
  if a==b:rank.append('NONE');conf.append(-10.);margin.append(0.);continue
  q=score[a:b];i=int(np.argmax(q));rank.append(d[5][a+i]);conf.append(float(q[i]));margin.append(float(q[i]-np.partition(q,-2)[-2]) if len(q)>1 else float(q[i]))
 return np.array(rank,object),np.array(conf),np.array(margin)
def tune(df,variants,indices):
 out={}
 for v in VS:
  ii=indices[df.vertical.values[indices]==v];g=df.target.values[ii];best=(-1,None)
  for j,(r,c,m) in enumerate(variants):
   for alpha in (0.,.15,.35,.6):
    q=c+alpha*m; qs=q[ii];rr=r[ii]
    for t in np.unique(np.r_[np.quantile(qs,np.linspace(0,1,100)),max(qs)+.1]):
     p=np.where(qs>=t,rr,'NONE'); f=2*np.sum((g!='NONE')&(g==p))/max(1,np.sum(g!='NONE')+np.sum(p!='NONE'))
     if f>best[0]:best=(f,(j,alpha,float(t)))
  out[v]=best[1]
 return out
def apply(df,variants,cfg,idx):
 p=np.full(len(idx),'NONE',object)
 for v,(j,a,t) in cfg.items():
  b=df.vertical.values[idx]==v;ii=idx[b];r,c,m=variants[j];p[b]=np.where((c[ii]+a*m[ii])>=t,r[ii],'NONE')
 return p

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(args.archive) as z:frames=[pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/'+s+'.csv'))),dtype=str,keep_default_na=False) for s in ['train','val','test']]
 train,val,test=frames;gen=ExactGen(train.target);d=[]
 for df in frames:
  a=extract(df,gen);d.append(a);print('candidates',len(a[2]),'coverage',int(a[3].sum()),flush=True)
 ps=lexical(d,frames);X=[matrix(a,p) for a,p in zip(d,ps)];y=d[0][3];gid=d[0][4];weights=np.where(train.vertical.values[gid]=='Services',2.,1.)
 clf=CatBoostClassifier(iterations=700,depth=7,learning_rate=.07,loss_function='Logloss',thread_count=4,verbose=100,random_seed=42,allow_writing_files=False);clf.fit(X[0],y,sample_weight=weights);clf.save_model(str(out/'clf.cbm'))
 # Ranking on groups with known exact targets; separate presence learned via classifier.
 good=np.bincount(gid,weights=y,minlength=len(train))>0;mask=good[gid]
 ranker=CatBoostRanker(iterations=600,depth=7,learning_rate=.06,loss_function='QuerySoftMax',thread_count=4,verbose=100,random_seed=42,allow_writing_files=False);ranker.fit(Pool(X[0][mask],y[mask],group_id=gid[mask],group_weight=weights[mask]));ranker.save_model(str(out/'rank.cbm'))
 variants=[[],[]]
 for j,a in enumerate(d[1:]):
  cp=clf.predict_proba(X[j+1])[:,1];rs=ranker.predict(X[j+1]);# normalize ranking scores within each group
  rp=cp.copy();
  for lo,hi in zip(a[6][:-1],a[6][1:]):
   if hi==lo:continue
   z=rs[lo:hi];q=np.exp(z-z.max());rp[lo:hi]=q/q.sum()*min(1.,cp[lo:hi].sum())
  for mix in (0.,.25,.5,.75,1.):variants[j].append(ranks(a,(1-mix)*cp+mix*rp))
  variants[j].append(ranks(a,ps[j+1][0]));variants[j].append(ranks(a,(ps[j+1][0]+ps[j+1][1])*.5))
 oof=np.empty(len(val),object);strata=val.vertical+'_'+(val.target!='NONE').astype(str)
 for tr,va in StratifiedKFold(5,shuffle=True,random_state=812).split(val,strata):oof[va]=apply(val,variants[0],tune(val,variants[0],tr),va)
 cfg=tune(val,variants[0],np.arange(len(val)));full=apply(val,variants[0],cfg,np.arange(len(val)));testp=apply(test,variants[1],cfg,np.arange(len(test)));report={'cross_fitted':metric(val,oof),'full_val':metric(val,full),'config':cfg,'candidate_coverage':int(d[1][3].sum())};print(report,flush=True);(out/'report.json').write_text(json.dumps(report,indent=2));
 for n,df,p in [('val_predictions',val,oof),('val_full_calibrated',val,full),('answer_cpu_v2',test,testp)]:pd.DataFrame({'chat_id':df.chat_id,'target_price':p}).to_csv(out/(n+'.csv'),index=False)
 np.savez_compressed(out/'variants.npz',val_rank=np.array([v[0].astype(str) for v in variants[0]]),val_conf=np.array([v[1] for v in variants[0]]),val_margin=np.array([v[2] for v in variants[0]]),test_rank=np.array([v[0].astype(str) for v in variants[1]]),test_conf=np.array([v[1] for v in variants[1]]),test_margin=np.array([v[2] for v in variants[1]]))
if __name__=='__main__':main()
