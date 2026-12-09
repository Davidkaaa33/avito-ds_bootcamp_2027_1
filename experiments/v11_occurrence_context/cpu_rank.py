import re,json,zipfile,argparse,gc
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
NUM=re.compile(r'\d+(?:(?:[.,:/-]|[ \u00a0\u202f](?=\d{3}(?!\d)))\d+)*')
PH=re.compile(r'<[A-Z_]+(?:-#\d+)?>')
WORD=re.compile(r'\b[а-яё]+\b',re.I)
MONEY=re.compile(r'руб[а-яё]*|млн|мил[лъь]?ион[а-яё]*|лям[а-яё]*|тыс[а-яё]*|тыщ[а-яё]*|сотк[а-яё]*|полтинник[а-яё]*|од[иноу]{2,3}|дв[ае]|тр[еи]|четыре|пять|шесть|семь|восемь|девять|десять|[а-яё]+надцать|двадцать|тридцать|сорок|[а-яё]+десят|сто|двести|триста|четыреста|[а-яё]+сот|полтора|полторы|пару|пол|пят[её]рку',re.I)
class Gen:
 def __init__(self,targets):
  suf={r'[₽$€]',r'млн\.?',r'миллион(?:а|ов)?',r'тыс\.?',r'тысяч(?:а|и)?',r'т\.?\s*р\.?',r'[кkт]',r'р\.?',r'руб\.?',r'рубл(?:ь|я|ей)'};pre=set()
  for x in targets:
   m=re.match(r'^(\D+)\d',x); n=re.search(r'\d(\D+)$',x)
   if m:pre.add(re.escape(m[1].casefold()))
   if n and n[1].strip():suf.add(re.escape(n[1].strip().casefold()))
  self.suf=[re.compile(x,re.I) for x in sorted(suf)];self.pre=[re.compile(x+'$',re.I) for x in sorted(pre)]
 def __call__(self,t):
  t=PH.sub(lambda m:' '*len(m[0]),t);out=set()
  for m in NUM.finditer(t):
   parts=list(re.finditer(r'\d+',m[0]))
   for i,x in enumerate(parts):
    a=m.start()+x.start();starts={a}
    for pat in self.pre:
     p=pat.search(t[max(0,a-40):a]);
     if p:starts.add(a-len(p[0]))
    for y in parts[i:]:
     b=m.start()+y.end();ends={b};c=b+len(t[b:])-len(t[b:].lstrip(' \t\u00a0\u202f'))
     for pat in self.suf:
      q=pat.match(t,c)
      if q and not(q.end()<len(t) and t[q.end()-1].isalnum() and t[q.end()].isalnum()):ends.add(q.end())
     out.update((aa,bb) for aa in starts for bb in ends)
  w=list(WORD.finditer(t))
  for i,m in enumerate(w):
   if not MONEY.fullmatch(m[0]):continue
   out.add(m.span());prev=m
   for n in w[i+1:i+5]:
    if not MONEY.fullmatch(n[0]) or not t[prev.end():n.start()].isspace() or n.end()-m.start()>45:break
    out.add((m.start(),n.end()));prev=n
  return sorted(out)
def norm(t):return re.sub(r'\d+',lambda m:' N'+str(min(len(m[0]),7))+' ',PH.sub(' PLACE ',t).lower().replace('ё','е'))
CUES=[re.compile(x,re.I) for x in [r'бюджет|рассчитыва|располага',r'готов|соглас|устро|подойдет|подойдёт',r'за\s|по\s|до\s|от\s',r'торг|скид|уступ|скин|дешев',r'цен|стоим|сумм|руб|тыс',r'возьм|забер|куп|отда|прод|выкуп',r'дорого|нет|не\s|отказ|мало',r'кг|см|мм|м²|км|час|минут|год|дней|месяц',r'край|максим|предел|потолок',r'предлож|хочу|хотел|можно|давай',r'сколько|поч[её]м|какая|какой']]
def numval(s):
 x=re.sub(r'[^\d.,]','',s).replace(',','.')
 if not x:return 0
 try:v=float(x.replace('.','')) if re.fullmatch(r'\d{1,3}(?:\.\d{3})+',x) else float(x)
 except:v=float(re.sub(r'\D','',x)[:12] or 0)
 if re.search(r'млн|миллион|лям',s,re.I):v*=1e6
 elif re.search(r'тыс|тыщ|тысяч|[кkт](?:\W|$)',s,re.I):v*=1e3
 return min(v,1e12)
def extract(df,gen):
 docs=[[],[]]; feats=[]; labels=[]; groups=[]; spans=[]; starts=[0]; vs=['Goods','Realty','Services','Transport']
 for rid,r in enumerate(df.itertuples(index=False)):
  ts=json.loads(r.payload); texts=[x['text'] for x in ts]; ns=[norm(t) for t in texts]; sides=[x['side'] for x in ts]; gold=getattr(r,'target','NONE'); cand={}
  for i,t in enumerate(texts):
   if sides[i]:continue
   for a,b in gen(t):
    s=t[a:b]
    if s and s!='NONE':cand.setdefault(s,[]).append((i,a,b))
  vals={s:numval(s) for s in cand}; maxv=max(vals.values(),default=1);v=vs.index(r.vertical)
  for s,hits in cand.items():
   i,a,b=hits[-1];t=texts[i];left=t[max(0,a-75):a];right=t[b:b+75];prev=' '.join(ns[max(0,i-2):i])[-160:];nxt=' '.join(ns[i+1:i+3])[:120];local=norm(left)+' PRICE '+norm(right);value=vals[s]
   docs[0].append(local+' SHAPE '+norm(s));docs[1].append('V'+str(v)+' PREV '+prev+' CUR '+local+' NEXT '+nxt)
   f=[v,i/max(1,len(ts)-1),a/max(1,len(t)),b/max(1,len(t)),len(t),len(s),len(hits),len(cand),len(ts),np.log1p(value),value/max(1,maxv),sum(x>value for x in vals.values()),sum(x==value for x in vals.values()),sum(c.isdigit() for c in s),sum(c.isalpha() for c in s),int(bool(re.search(r'[₽$€]',s))),int(bool(re.search(r'[.,]',s))),int(' ' in s),int(not left.strip()),int(not right.strip()),int('?' in t),int(sides[i-1]) if i else -1,int(sides[i+1]) if i+1<len(ts) else -1,int(a>0 and t[a-1].isalnum()),int(b<len(t) and t[b].isalnum()),int(any(s in txt for txt,side in zip(texts,sides) if side)),sum(not side for side in sides)]
   for pat in CUES:f.extend([bool(pat.search(z)) for z in [left[-40:],right[:40],t,prev,nxt]])
   feats.append(f);labels.append(s==gold);groups.append(rid);spans.append(s)
  starts.append(len(spans))
 return docs,np.asarray(feats,np.float32),np.asarray(labels,np.int8),np.asarray(groups,np.int32),np.asarray(spans,object),np.asarray(starts)
def metric(df,p):
 scores={}
 for v in ['Goods','Realty','Services','Transport']:
  m=df.vertical.values==v;g=df.target.values[m];a=p[m];scores[v]=2*np.sum((g!='NONE')&(g==a))/max(1,np.sum(g!='NONE')+np.sum(a!='NONE'))
 return dict(scores,macro=np.mean(list(scores.values())))
def choose(df,rank,conf,idx):
 out={}
 for v in df.vertical.unique():
  ii=idx[df.vertical.values[idx]==v];g=df.target.values[ii];r=rank[ii];c=conf[ii];best=(-1,0)
  for t in np.unique(np.r_[0,np.quantile(c,np.linspace(0,1,160)),1.01]):
   p=np.where(c>=t,r,'NONE'); f=2*np.sum((g!='NONE')&(g==p))/max(1,np.sum(g!='NONE')+np.sum(p!='NONE'))
   if f>best[0]:best=(f,float(t))
  out[v]=best[1]
 return out
def rank_scores(scores,spans,starts):
 rank=[];conf=[]
 for a,b in zip(starts[:-1],starts[1:]):
  if a==b:rank.append('NONE');conf.append(-1.);continue
  q=scores[a:b];i=int(np.argmax(q));rank.append(spans[a+i]);conf.append(float(q[i]))
 return np.array(rank,object),np.array(conf)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(args.archive) as z:frames=[pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/'+s+'.csv'))),dtype=str,keep_default_na=False) for s in ['train','val','test']]
 train,val,test=frames;gen=Gen(train.target);data=[]
 for df in frames:
  a=extract(df,gen);data.append(a);print('candidates',len(a[1]),'coverage',int(a[2].sum()),flush=True)
 y=data[0][2];gid=data[0][3];folds=list(StratifiedKFold(3,shuffle=True,random_state=42).split(train,train.vertical+'_'+(train.target!='NONE').astype(str)));oof=[];pred=[[],[]]
 for field,an,ngr,limit in [(0,'char',(2,4),60000),(1,'word',(1,2),60000)]:
  vec=TfidfVectorizer(analyzer=an,ngram_range=ngr,min_df=3,max_features=limit,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b');X=vec.fit_transform(data[0][0][field]);xt=[vec.transform(d[0][field]) for d in data[1:]];p=np.zeros(len(y),np.float32);pp=[np.zeros(x.shape[0],np.float32) for x in xt]
  print('vector',field,X.shape,X.nnz,flush=True)
  for k,(tr,va) in enumerate(folds):
   m=np.isin(gid,tr);n=np.isin(gid,va);model=LogisticRegression(C=8,max_iter=70,solver='liblinear',class_weight={0:1,1:2});model.fit(X[m],y[m]);p[n]=model.predict_proba(X[n])[:,1];print('fold',field,k,flush=True)
   for j,x in enumerate(xt):pp[j]+=model.predict_proba(x)[:,1]/len(folds)
  oof.append(p);[pred[j].append(pp[j]) for j in range(2)];del X,xt,vec;gc.collect()
 def matrix(d,ps):
  a=np.column_stack([d[1],*ps]);st=d[5];extras=[]
  for p in ps:
   top=np.zeros(len(p),np.float32);delta=top.copy();avg=top.copy();order=top.copy()
   for x,z in zip(st[:-1],st[1:]):
    if x==z:continue
    q=p[x:z];top[x:z]=q.max();delta[x:z]=q.max()-q;avg[x:z]=q.mean();order[x:z]=np.argsort(np.argsort(-q))
   extras.extend([top,delta,avg,order])
  return np.column_stack([a,*extras])
 X=matrix(data[0],oof);xt=[matrix(d,p) for d,p in zip(data[1:],pred)];weights=np.where(train.vertical.values[gid]=='Services',2.,1.)
 model=CatBoostClassifier(iterations=350,depth=7,learning_rate=.1,loss_function='Logloss',thread_count=4,verbose=50,random_seed=42,allow_writing_files=False);model.fit(X,y,sample_weight=weights);model.save_model(str(out/'meta.cbm'))
 ranks=[];confs=[]
 for d,x in zip(data[1:],xt):
  r,c=rank_scores(model.predict_proba(x)[:,1],d[4],d[5]);ranks.append(r);confs.append(c)
 rank,conf=ranks[0],confs[0];oofp=rank.copy();strata=val.vertical+'_'+(val.target!='NONE').astype(str)
 for tr,va in StratifiedKFold(5,shuffle=True,random_state=812).split(val,strata):
  thresholds=choose(val,rank,conf,tr);oofp[va]=np.where(conf[va]>=val.vertical.iloc[va].map(thresholds).values,rank[va],'NONE')
 thresholds=choose(val,rank,conf,np.arange(len(val)));full=np.where(conf>=val.vertical.map(thresholds).values,rank,'NONE');p=np.where(confs[1]>=test.vertical.map(thresholds).values,ranks[1],'NONE')
 report={'cross_fitted':metric(val,oofp),'full_val':metric(val,full),'thresholds':thresholds};print(report,flush=True);(out/'report.json').write_text(json.dumps(report,indent=2));
 for name,df,a in [('val_predictions',val,oofp),('val_full_calibrated',val,full),('answer_cpu_context',test,p)]:pd.DataFrame({'chat_id':df.chat_id,'target_price':a}).to_csv(out/(name+'.csv'),index=False)
 np.savez_compressed(out/'rank_scores.npz',val_rank=rank.astype(str),val_conf=conf,test_rank=ranks[1].astype(str),test_conf=confs[1])
if __name__=='__main__':main()
