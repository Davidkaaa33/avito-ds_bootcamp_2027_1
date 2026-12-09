"""Conservative dialogue correction over the confirmed v6 submission."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
import io

V6_SHA = 'd63cc06292bb65eccce0bc5b6457d9cb1f02434e0d3d9a92dfe2cc5a15022325'
AMOUNT = r"\d+(?:(?:[.,'’]|[ \u00a0\u202f](?=\d{3}\b))\d+)*(?:[ \u00a0\u202f]*(?:тыс\.?|тыщ[а-яё]*|тысяч[а-яё]*|млн\.?|миллион[а-яё]*|лям[а-яё]*|руб(?:лей|ля|ль)?\.?|[кkт]|р\.?|[₽$€]))?"
MIN_Q = re.compile(r"^(?:\s*[^\n]{0,20})?(?:кака[яю]|какой|назовите|скажите|самая|ваша|ваш|сколько).{0,35}(?:крайн[а-яё]*|минимальн[а-яё]*|последн[а-яё]*|окончательн[а-яё]*).{0,28}(?:цен[а-яё]*|сумм[а-яё]*|ценник)|^(?:кака[яю]|какой|ваша|ваш|цен[а-яё]*|ценник).{0,25}(?:цен[а-яё]*|сумм[а-яё]*|ценник).{0,25}(?:крайн[а-яё]*|минимальн[а-яё]*|последн[а-яё]*|окончательн[а-яё]*)|^\s*(?:крайн[а-яё]*|минимальн[а-яё]*|последн[а-яё]*|окончательн[а-яё]*)\s+(?:цен[а-яё]*|сумм[а-яё]*|ценник).{0,30}(?:какая|какой|сколько)",re.I)
PURE = re.compile(r"^\s*(?:за\s+|до\s+)?(?P<price>"+AMOUNT+r")\s*[.!?)]*\s*$",re.I)
READY = re.compile(r"\bготов(?:а|ы)?\s+(?:взять|купить)\s+за\s+(?P<price>"+AMOUNT+r")(?![а-яёa-z0-9])",re.I)
DISCOUNT = re.compile(r"\bпару\s+рублей\s+скинете\b",re.I)

def signals(row):
    turns=json.loads(row['payload'])
    buyer=[t['text'] for t in turns if not t['side']]
    result={}
    if row['vertical']=='Services':
        answers=set()
        for q,a in zip(turns,turns[1:]):
            if q['side'] and not a['side'] and MIN_Q.search(q['text']):
                match=PURE.fullmatch(a['text'])
                if match: answers.add(match['price'].strip())
        if len(answers)==1:result['min_price']=next(iter(answers))
    if row['vertical']=='Transport' and re.search(r'рассроч', ' '.join(buyer),re.I):
        prices={m['price'].strip() for text in buyer for m in READY.finditer(text)}
        if len(prices)==1:result['installment']=next(iter(prices))
    if row['vertical']=='Goods' and any(DISCOUNT.search(t) for t in buyer):
        # Do not suppress a dialogue with additional buyer numbers or money words.
        stripped=' '.join(DISCOUNT.sub('',t) for t in buyer)
        if not re.search(r'\d|тысяч|тыщ|сотк|миллион|рубл|лям|₽',re.sub(r'<[^>]+>','',stripped),re.I):
            result['discount_only']='NONE'
    return result

def load(archive,split):
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if PurePosixPath(n).name==split+'.csv')
        with io.TextIOWrapper(z.open(name),encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))

def validate(rows,pred):
    ids=[r['chat_id'] for r in rows]
    if len(set(ids))!=len(ids) or set(ids)!=set(pred):raise ValueError('Mismatched IDs')
    for r in rows:
        p=pred[r['chat_id']]
        if not p or (p!='NONE' and not any(not t['side'] and p in t['text'] for t in json.loads(r['payload']))):
            raise ValueError('Invalid exact buyer span')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest()!=V6_SHA:ap.error('Expected confirmed v6 bytes')
    if args.output.exists():ap.error('Output exists; will not overwrite')
    for split in ('train','val'):
        n=Counter();c=Counter()
        for r in load(args.archive,split):
            for k,p in signals(r).items():n[k]+=1;c[k]+=p==r['target']
        print(split,json.dumps({k:{'matches':n[k],'exact':c[k]} for k in n}))
    rows=load(args.archive,'test')
    with args.baseline.open(encoding='utf-8-sig',newline='') as f:
        original=list(csv.DictReader(f))
    pred={r['chat_id']:r['target_price'] for r in original}
    if len(pred)!=len(original):raise ValueError('Duplicate baseline IDs')
    validate(rows,pred)
    changes=Counter()
    for r in rows:
        cid=r['chat_id'];old=pred[cid];s=signals(r)
        for k,p in s.items():
            if (k in ('min_price','installment') and old=='NONE') or (k=='discount_only' and old.casefold()=='пару рублей'):
                if old!=p:pred[cid]=p;changes[k]+=1
    validate(rows,pred)
    with args.output.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['chat_id','target_price']);w.writerows((r['chat_id'],pred[r['chat_id']]) for r in original)
    print('changes',dict(changes),'sha256',hashlib.sha256(args.output.read_bytes()).hexdigest())

if __name__=='__main__':main()
