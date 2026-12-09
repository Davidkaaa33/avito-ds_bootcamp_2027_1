"""Paired stratified bootstrap release gate for the Avito exact-price F1 metric."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

VERTICALS=('Goods','Realty','Services','Transport')
V6_VAL={'Goods':.9379968203,'Realty':.9096573209,'Services':.8163265306,'Transport':.9445178336}

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def aligned(path,rows):
    p={}
    for r in read(path):
        cid=r['chat_id'];answer=r['target_price']
        if cid in p or not answer:raise ValueError('Duplicate ID or empty prediction')
        p[cid]=answer
    ids=[r['chat_id'] for r in rows]
    if len(set(ids))!=len(ids) or set(ids)!=set(p):raise ValueError('Prediction IDs differ from val')
    for r in rows:
        answer=p[r['chat_id']]
        if answer!='NONE' and not any(not t['side'] and answer in t['text'] for t in json.loads(r['payload'])):
            raise ValueError('Prediction is not an exact buyer span')
    return np.array([p[x] for x in ids],dtype=object)

def components(g,p):
    return np.array([(p!='NONE')&(p==g),p!='NONE',g!='NONE'],dtype=np.int64).T

def f1(c):
    return 2*c[...,0]/np.maximum(1,c[...,1]+c[...,2])

def evaluate(v,g,base,new,reps,seed):
    rng=np.random.default_rng(seed);before={};after={};deltas=np.zeros(reps)
    for vertical in VERTICALS:
        keep=v==vertical;gg=g[keep];b=components(gg,base[keep]);n=components(gg,new[keep])
        if not len(gg):raise ValueError('Missing vertical '+vertical)
        before[vertical]=float(f1(b.sum(0)));after[vertical]=float(f1(n.sum(0)))
        bb=np.zeros((reps,3),dtype=np.int64);nn=bb.copy()
        for indices in (np.flatnonzero(gg=='NONE'),np.flatnonzero(gg!='NONE')):
            if not len(indices):continue
            for start in range(0,reps,128):
                k=min(128,reps-start);sample=rng.choice(indices,(k,len(indices)),replace=True)
                bb[start:start+k]+=b[sample].sum(1);nn[start:start+k]+=n[sample].sum(1)
        deltas+=(f1(nn)-f1(bb))/len(VERTICALS)
    bm=float(np.mean(list(before.values())));nm=float(np.mean(list(after.values())))
    return {'baseline_macro':bm,'challenger_macro':nm,'delta':nm-bm,'baseline_verticals':before,'challenger_verticals':after,'bootstrap_delta_95':[float(x) for x in np.quantile(deltas,[.025,.975])],'changes':int(np.count_nonzero(base!=new))}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--val',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--challenger',type=Path,required=True);p.add_argument('--min-delta',type=float,default=.02);p.add_argument('--min-score',type=float,default=.93);p.add_argument('--reps',type=int,default=5000);p.add_argument('--proxy-audit',action='store_true',help='Allow non-v6 baseline for diagnostics only; never passes release gate');a=p.parse_args()
    if a.reps<1000 or a.min_delta<0 or not 0<=a.min_score<=1:p.error('Invalid thresholds or replications')
    rows=read(a.val);v=np.array([r['vertical'] for r in rows]);g=np.array([r['target'] for r in rows],dtype=object)
    if set(v)!=set(VERTICALS):raise ValueError('Unexpected verticals')
    b=aligned(a.baseline,rows);n=aligned(a.challenger,rows);r=evaluate(v,g,b,n,a.reps,812)
    match=all(abs(r['baseline_verticals'][k]-x)<1e-8 for k,x in V6_VAL.items())
    r['v6_metric_match']=match;r['thresholds']={'min_score':a.min_score,'min_delta_lower_95':a.min_delta};r['release_gate_pass']=bool(not a.proxy_audit and match and r['challenger_macro']>=a.min_score and r['bootstrap_delta_95'][0]>=a.min_delta)
    r['warning']='Matching aggregate metrics does not prove baseline identity. Bootstrap is conditional on this development val and cannot guarantee unseen Stepik gain. Use independently generated predictions; do not tune on held-out labels.'
    print(json.dumps(r,indent=2,ensure_ascii=False))
    return 0 if r['release_gate_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
