import csv, io, json, zipfile, re, math
import numpy as np
from sklearn.feature_extraction import FeatureHasher

DIG=re.compile(r'\d+'); PH=re.compile(r'<[A-Z_]+(?:-#\d+)?>')
TOKEN=re.compile(r'\w+|[^\w\s]')
def read(path):
 with zipfile.ZipFile(path) as z:
  return [list(csv.DictReader(io.TextIOWrapper(z.open(next(n for n in z.namelist() if n.rsplit('/',1)[-1]==s+'.csv')),encoding='utf-8-sig'))) for s in ('train','val','test')]
def norm(t):return re.sub(r'\s+',' ',DIG.sub('0',PH.sub(' _ ',t.casefold().replace('ё','е'))))
CUES={k:re.compile(p,re.I) for k,p in {
 'offer':r'за\s|забер|возьм|отда|предлаг|уступ|бюджет|готов|соглас|устро|рассчиты|максим|хочу|запла|опла|потян|сойд|куп|продам|продать|привез|выкуп|могу\s+куп|приобрести|приобрету|беру|забираю',
 'question':r'сколько|какая|какую|цен|стоим|торг|скид|\?',
 'reject':r'дорого|перебор|не\s+(?:готов|подход|устраив)|откаж|неа|слишком|не\s+смогу|не\s+подойдет|не\s+подойд[её]т',
 'budgetask':r'како[йя]\s+(?:бюджет|сумм)|сколько\s+(?:готов|может|предлаг|хотит|можете|можно)|ваш[аи]?\s+(?:цен|сумм|бюджет)|на\s+какую\s+сумм|ваш\s+расчет|сколько\s+край|какой\s+максимум',
 'units':r'км|час|минут|лет|год|шт|кг|м²|кв\.|этаж|комнат|мм|см|гб|процент|%|дюйм|возраст|модель|размер|площад',
 'buyer_offer':r'мой\s+(?:бюджет|максимум)|ближе\s+к|готов[аы]?\s+(?:забрать|купить|приобрести|оплатить|платить)|заберу|куплю|приобрету|могу\s+предложить|давайте|предлагаю\s+за|могу\s+за|за\s+\d[\d\s.,]*\s*(?:заберу|куплю|отдадите|сделаете)|за\s+\d',
 'quote':r'купил[аи]?\s+за|покупал[аи]?\s+за|наш[её]л[аи]?\s+за|у\s+конкур|на\s+авито|в\s+объявлен|в\s+прайс|мне\s+предлагал|для\s+привлечения|цена\s+для',
 'accept':r'устроит|подойдет|подойд[её]т|согласен|согласна|договорились|хорошо|ладно|давайте|записывай|запишите|беру|принято',
 'unitrate':r'за\s*(?:час|штук|шт\.?|слайд|карточк|услуг|работ|квадрат|м²|мес|день)',
 'past':r'раньше|прошл[а-я]+|год\s+назад|давно|уже\s+купил|покупал|продавал|заверш[её]н',
 'year':r'19[89]\d|20[0-3]\d|года|\bгод\b'
}.items()}

def amount(s,v):
 d=DIG.findall(s)
 if not d:return 0.
 a=float(d[0][:12]);q=s.casefold()
 if len(d)>1 and all(len(x)==3 for x in d[1:]) and len(d)<4:a=float(''.join(d)[:12])
 elif len(d)==2 and re.search(r'\d[.,]\d',s):a=float(d[0][:12]+'.'+d[1][:8])
 if re.search(r'млн|милл?ион|лям|лимон|\d\s*м\b',q):a*=1e6
 elif re.search(r'тыс|тыщ|\d\s*(?:[тkк]|т[ .]?р)\b',q):a*=1e3
 elif v in ('Realty','Transport') and not re.search(r'руб|₽|\d\s*р\b',q):a*=1e6 if a<15 else (1e3 if a<10000 else 1)
 return a

def build(rows,gen):
 keys=[];labels=[]
 def features():
  for ri,r in enumerate(rows):
   ts=json.loads(r['payload']);v=r['vertical'];gold=r.get('target','NONE');cand=[]
   for i,t in enumerate(ts):
    if not t['side']:cand.extend((i,a,b,t['text'][a:b]) for a,b in gen(t['text']))
   amounts=[amount(s,v) for i,a,b,s in cand];maxamt=max(amounts,default=0)
   for (i,a,b,s),amt in zip(cand,amounts):
    t=ts[i]['text'];left=norm(t[max(0,a-100):a]);right=norm(t[b:b+100]);shape=norm(s);prev=norm(ts[i-1]['text'][-180:]) if i else '';nxt=norm(ts[i+1]['text'][:180]) if i+1<len(ts) else ''
    buyer_dialogue=norm(' '.join(u['text'] for u in ts if not u['side']))
    seller_dialogue=norm(' '.join(u['text'] for u in ts if u['side']))
    full_message=norm(t)
    rawdigits=DIG.findall(s)
    explicit_money=float(bool(re.search(r'₽|руб|тыс|тыщ|млн|миллион|лям|к\b|р\b',s,re.I)))
    year_like=float(bool(re.search(r'19[89]\d|20[0-3]\d',s)))
    long_number=float(any(len(x)>=7 for x in rawdigits))
    short_number=float(bool(rawdigits) and max(map(len,rawdigits))<=2)
    f={'bias':1,'v:'+v:1,'shape:'+shape:1,'start':float(a==0),'end':float(b==len(t)),'only':float(not left.strip() and not right.strip(' ?.!,)')),'len':math.log1p(len(s)),'msglen':math.log1p(len(t)),'nturn':math.log1p(len(ts)),'idx':i/max(1,len(ts)-1),'pos':a/max(1,len(t)),'ncand':math.log1p(len(cand))}
    rivals=[aa for (j,aa0,bb0,ss),aa in zip(cand,amounts) if (j!=i or bb0<=a or aa0>=b) and aa>0]
    f.update({'logamt':math.log1p(amt)/10,'relative':max(-5,math.log((amt+1)/(maxamt+1))),'largest':float(amt==maxamt),'digits:'+str(len(DIG.sub('',s))):1,'rawshape:'+re.sub(r'\d','9',s.casefold()):1,'vshape:'+v+':'+shape:1,'nmore':math.log1p(sum(x>amt for x in rivals)),'nless':math.log1p(sum(x<amt for x in rivals)),'nrepeat':math.log1p(sum(x==amt for x in rivals)),'vlogamt:'+v:math.log1p(amt)/10,'trailing':float(not right.strip(' ?.!,)')),'prevside':float(i>0 and ts[i-1]['side']),'nextside':float(i+1<len(ts) and ts[i+1]['side'])})
    prevseller=next((norm(u['text'][-200:]) for u in reversed(ts[:i]) if u['side']),'')
    nextseller=next((norm(u['text'][:200]) for u in ts[i+1:] if u['side']),'')
    for ctx,txt in [('l',left[-60:]),('r',right[:60]),('prev',prev),('next',nxt),('prevseller',prevseller),('nextseller',nextseller),('msg',full_message),('buyerall',buyer_dialogue),('sellerall',seller_dialogue)]:
     for k,p in CUES.items():
      if p.search(txt):f[ctx+k]=1;f[v+ctx+k]=1
     words=TOKEN.findall(txt);words=words[-12:][::-1] if ctx=='l' else words[:12]
     for j,w in enumerate(words):
      f[ctx+':'+w]=1
      if j<4:f[ctx+str(j)+':'+w]=1
      if j+1<len(words):f[ctx+':'+w+' '+words[j+1]]=1
    f.update({'explicit_money':explicit_money,'year_like':year_like,'long_number':long_number,'short_number':short_number})
    for ctx,txt in [('l',left[-25:]+'~'),('r','~'+right[:25]),('s','^'+shape+'
     for n in (3,4,5):
      for j in range(len(txt)-n+1):f[ctx+':'+txt[j:j+n]]=1
    for k in (3,5,8,12):f['L'+left[-k:]]=1;f['R'+right[:k]]=1;f['J'+left[-k:]+'|'+right[:k]]=1
    keys.append((ri,s));labels.append(int(s==gold));yield f
 X=FeatureHasher(n_features=2**17,dtype=np.float32).transform(features());return X,np.asarray(labels,np.int8),keys
)]:
     for n in (3,4,5):
      for j in range(len(txt)-n+1):f[ctx+':'+txt[j:j+n]]=1
    for k in (3,5,8,12):f['L'+left[-k:]]=1;f['R'+right[:k]]=1;f['J'+left[-k:]+'|'+right[:k]]=1
    keys.append((ri,s));labels.append(int(s==gold));yield f
 X=FeatureHasher(n_features=2**17,dtype=np.float32).transform(features());return X,np.asarray(labels,np.int8),keys
