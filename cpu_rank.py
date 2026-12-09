"""Shared candidate generator and feature helpers for rank_v2.py."""
import re
import numpy as np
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
     p=pat.search(t[max(0,a-40):a])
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
def metric(df,p):
 scores={}
 for v in ['Goods','Realty','Services','Transport']:
  m=df.vertical.values==v;g=df.target.values[m];a=p[m];scores[v]=2*np.sum((g!='NONE')&(g==a))/max(1,np.sum(g!='NONE')+np.sum(a!='NONE'))
 return dict(scores,macro=np.mean(list(scores.values())))
