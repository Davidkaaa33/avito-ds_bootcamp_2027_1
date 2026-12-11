"""Independent train-only presence models + nested OOF exact-price acceptance.

The original five-model stack still chooses the candidate. A regularized
decision model estimates whether that candidate is correct. All outer
evaluation rows are excluded from meta fitting and threshold selection.
No private audit access, no GPU, no automatic submission.
"""
import argparse
import json
import re
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from clean_text_stack import checked_lock, fit_text, candidates, train_stack, CUTOFF, save_predictions
from train_service_offer import SOURCES
from blend_gpu_scores import read_scores
from validation_guard import group, sha, bootstrap, write_json
from solve import load_data, metrics, fit_thresholds

VERTS=("Goods","Transport","Realty","Services")
NUM=re.compile(r"\d+(?:[.,]\d+)*")
CUE=re.compile(r"\d|руб|тыс|миллион|цен|бюджет|запла|предлаг|торг",re.I)


def views(row):
    turns=json.loads(row["payload"])
    lines=[("seller " if t["side"] else "buyer ")+NUM.sub(" NUM ",t["text"].lower()) for t in turns]
    buyer=[lines[i] for i,t in enumerate(turns) if not t["side"]]
    local=[]
    for i,t in enumerate(turns):
        if not t["side"] and CUE.search(t["text"]):
            local.append(" ".join(lines[max(0,i-1):i+2]))
    return (" ".join(lines), " ".join(buyer+["context"]+local))


def fit_presence(rows):
    y=np.array([r["target"]!="NONE" for r in rows])
    v=np.array([r["vertical"] for r in rows])
    fields=list(zip(*(views(r) for r in rows)))
    models=[]
    for field in (0,1):
        for analyzer,ngram in (("word",(1,2)),("char",(3,5))):
            vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=2,
                                max_features=70000,sublinear_tf=True,dtype=np.float32)
            x=vec.fit_transform(fields[field])
            clf=LogisticRegression(C=3,solver="liblinear",max_iter=250,random_state=6113)
            clf.fit(x,y,sample_weight=np.where(v=="Services",3.,np.where(v=="Realty",1.5,1.)))
            models.append((field,vec,clf))
    return models


def signals(models,rows):
    fields=list(zip(*(views(r) for r in rows)))
    return np.column_stack([clf.decision_function(vec.transform(fields[field])) for field,vec,clf in models])


def top_rank(models,data,n,ix):
    ids,spans,x=data
    use=np.isin(ids,ix)
    out=np.full(n,"NONE",dtype=object)
    best=np.full(n,-np.inf);second=best.copy()
    if not use.any():return out,best,second
    z=np.mean([m.decision_function(x[use]) for m in models],axis=0)
    for i,s,q in zip(ids[use],spans[use],z):
        if q>best[i]:
            second[i]=best[i];best[i]=q;out[i]=s
        elif q>second[i]:second[i]=q
    return out,best,second


def decision_features(rows,sources,signal,top,rank,second):
    result=[]
    for i,(r,ds) in enumerate(zip(rows,zip(*sources))):
        k=top[i]; vals=[];votes=0;avail=0
        for d in ds:
            order=sorted(d,key=lambda s:(-d[s],s))
            m=float(np.clip(d[order[0]],-24,24)) if order else -24.
            z=float(np.clip(d.get(k,-24.),-24,24))
            present=k in d
            votes+=int(bool(order) and order[0]==k);avail+=int(present)
            vals.extend([z,m,z-m,float(present),1/(1+order.index(k)) if present else 0.,
                         np.log1p(len(d))])
        turns=json.loads(r["payload"]);buyers=[t["text"] for t in turns if not t["side"]]
        z=float(np.clip(rank[i],-24,24));q=float(np.clip(second[i],-24,24))
        result.append([z,z-q,*signal[i],*vals,votes,avail,np.log1p(len(turns)),
                       np.log1p(sum(len(s) for s in buyers)),np.log1p(len(k)),
                       *[float(r["vertical"]==v) for v in VERTS]])
    x=np.asarray(result,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError("Nonfinite features")
    return x


def fit_gate(x,span,t,v,ix):
    ix=ix[span[ix]!="NONE"]
    y=span[ix]==t[ix]
    if len(np.unique(y))!=2:raise ValueError("Gate requires both classes")
    scale=StandardScaler().fit(x[ix])
    clf=LogisticRegression(C=.08,solver="lbfgs",max_iter=500,random_state=6113)
    clf.fit(scale.transform(x[ix]),y,sample_weight=np.where(v[ix]=="Services",3.,1.))
    return scale,clf


def gate_score(model,x,span):
    scale,clf=model
    z=clf.decision_function(scale.transform(x))
    z[span=="NONE"]=-np.inf
    return z


def threshold(v,t,span,z,ix):
    return fit_thresholds(v[ix],t[ix],span[ix],z[ix])


def apply(v,span,z,cuts):
    return np.where((span!="NONE") & (z>=np.array([cuts[k] for k in v])),span,"NONE")


def f1(t,p):
    return 2*int(np.sum((p!="NONE")&(p==t)))/max(1,int(np.sum(t!="NONE")+np.sum(p!="NONE")))


def select(v,t,span,rank,z,ix):
    cuts=threshold(v,t,span,z,ix)
    base=np.where(rank>=CUTOFF,span,"NONE")
    new=apply(v,span,z,cuts)
    use={}
    for vert in VERTS:
        j=ix[v[ix]==vert]
        margin=.01 if vert=="Services" else .005
        use[vert]=bool(np.sum(t[j]!="NONE")>=20 and f1(t[j],new[j])>=f1(t[j],base[j])+margin)
    return cuts,use


def routed(v,span,rank,z,cuts,use):
    return np.where(np.array([use[k] for k in v]),apply(v,span,z,cuts),
                    np.where(rank>=CUTOFF,span,"NONE"))


def splits(v,t,g,ix,seed,n):
    strata=np.array([f"{a}/{b!='NONE'}" for a,b in zip(v,t)])
    sg=StratifiedGroupKFold(n,shuffle=True,random_state=seed)
    return [(ix[a],ix[b]) for a,b in sg.split(t[ix],strata[ix],g[ix])]


def evaluate(rows,data,sources,signal,v,t,g,folds,label):
    n=len(t)
    p0=np.full(n,"NONE",dtype=object);p1=p0.copy()
    oof_span=p0.copy();oof_rank=np.full(n,-np.inf);oof_second=oof_rank.copy()
    settings=[]
    for i,(tr,ho) in enumerate(folds):
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Outer overlap")
        span=np.full(n,"NONE",dtype=object);rank=np.full(n,-np.inf);second=rank.copy()
        for it,ih in splits(v,t,g,tr,7411,3):
            if np.intersect1d(g[it],g[ih]).size:raise ValueError("Inner overlap")
            a,b,c=top_rank(train_stack(data,t,g,it),data,n,ih)
            span[ih]=a[ih];rank[ih]=b[ih];second[ih]=c[ih]
        x=decision_features(rows,sources,signal,span,rank,second)
        model=fit_gate(x,span,t,v,tr)
        z=gate_score(model,x,span)
        cuts,use=select(v,t,span,rank,z,tr)
        a,b,c=top_rank(train_stack(data,t,g,tr),data,n,ho)
        x=decision_features(rows,sources,signal,a,b,c)
        z=gate_score(model,x,a)
        p0[ho]=np.where(b[ho]>=CUTOFF,a[ho],"NONE")
        p1[ho]=routed(v,a,b,z,cuts,use)[ho]
        oof_span[ho]=a[ho];oof_rank[ho]=b[ho];oof_second[ho]=c[ho]
        settings.append({"use":use,"cutoffs":cuts})
        print(label,"fold",i+1,"gate",use,flush=True)
    b=metrics(v,t,p0);m=metrics(v,t,p1)
    return {"baseline":b,"candidate":m,"delta":m["macro_f1"]-b["macro_f1"],
            "settings":settings},p0,p1,(oof_span,oof_rank,oof_second)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    archive=checked_lock(a.root)
    train,val,test=load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Train/eval group overlap")
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"report.json").exists():raise ValueError("Existing report; use new output")
    paths=[a.root/"baseline"/name for name in SOURCES]+[a.root/"hard_negative_v1"]
    provenance={"archive":sha(archive),"scores":{str(p):{s:sha(p/(s+"_scores.jsonl")) for s in ("val","test")} for p in paths}}
    print("FIT_TRAIN_ONLY_PRESENCE",len(train),flush=True)
    presence=fit_presence(train);text=fit_text(train)
    def make(rows,split):
        raw=[read_scores(path/(split+"_scores.jsonl"),rows) for path in paths]
        return candidates(rows,raw[:5],text),raw,signals(presence,rows)
    data,raw,signal=make(val,"val")
    v=np.asarray([r["vertical"] for r in val]);t=np.asarray([r["target"] for r in val]);g=np.asarray([group(r) for r in val])
    ix=np.arange(len(t));fresh=np.asarray(["__train_" in r["chat_id"] for r in val])
    reports={}
    for seed in (812,1493,2027):
        r,b,m,oof=evaluate(val,data,raw,signal,v,t,g,splits(v,t,g,ix,seed,5),str(seed))
        if seed==812:
            r["paired_bootstrap"]=bootstrap(v,t,b,m,g)
            save_predictions(a.out/"oof_baseline.csv",val,b)
            save_predictions(a.out/"oof_candidate.csv",val,m)
            x=decision_features(val,raw,signal,*oof)
            final_gate=fit_gate(x,oof[0],t,v,ix)
            cuts,use=select(v,t,oof[0],oof[1],gate_score(final_gate,x,oof[0]),ix)
        reports[str(seed)]=r
        print(seed,r["baseline"]["macro_f1"],r["candidate"]["macro_f1"],r["delta"],flush=True)
        write_json(a.out/"progress.json",reports)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    reports["source_transfer"],_,_,_=evaluate(val,data,raw,signal,v,t,g,transfer,"source_transfer")
    deltas=[reports[str(s)]["delta"] for s in (812,1493,2027)]
    ci=reports["812"]["paired_bootstrap"]["paired_delta_95"]
    accepted=bool(min(deltas)>0 and np.mean(deltas)>=.01 and reports["source_transfer"]["delta"]>0 and ci[0]>0)
    reports["decision"]={"development_gate_passed":accepted,"mean_delta":float(np.mean(deltas)),"use":use,"cutoffs":cuts}
    reports["provenance"]=provenance
    write_json(a.out/"report.json",reports)
    if accepted:
        base=train_stack(data,t,g,ix)
        d,s,sig=make(test,"test");tv=np.asarray([r["vertical"] for r in test])
        a1,b1,c1=top_rank(base,d,len(test),np.arange(len(test)))
        x=decision_features(test,s,sig,a1,b1,c1)
        pred=routed(tv,a1,b1,gate_score(final_gate,x,a1),cuts,use)
        save_predictions(a.out/"answer_masked.csv",test,pred)
        joblib.dump({"presence":presence,"text":text,"base":base,"gate":final_gate,
                     "cuts":cuts,"use":use,"provenance":provenance},a.out/"presence_stack.joblib",compress=3)
    print("PRESENCE_GATE_COMPLETE",reports["decision"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=4,user_api="openmp"):
        main()
