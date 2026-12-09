"""Train-only price-template audit; outputs only aggregate counts.

Example:
    python explicit_budget_audit.py --archive data.zip
No predictions or source conversations are written to the repository.
"""
import argparse
import collections
import json
import re
from pathlib import Path
from solve import load_data

AMOUNT = r"\d+(?:(?:[.,]|[ \u00a0\u202f](?=\d{3}\b))\d+)*(?:[ \u00a0\u202f]*(?:тысяч[а-яё]*|тыс\.?|тыщ[а-яё]*|млн\.?|миллион[а-яё]*|лям[а-яё]*|руб(?:лей|ля|ль)?\.?|р\.?|[кk]|[₽$€]))?(?![а-яёa-z0-9])"
PATTERNS = {
    "form": r"Бюджет на услугу (?:до|от):\s*(?P<price>\d+(?:[ \u00a0]\d{3})*)",
    "budget": r"\bбюджет(?:ом)?\s*(?:на [^\n:]{1,35}:|[:=—-])?\s*(?:до|около|примерно|в районе|не более)?\s*(?P<price>"+AMOUNT+r")",
    "expect": r"\b(?:рассчитыва[а-яё]*|расчитыва[а-яё]*|располага[а-яё]*)\s*(?:примерно|около|до|на|в пределах|не более)?\s*(?P<price>"+AMOUNT+r")",
    "fit": r"\b(?:в|до)\s+(?P<price>"+AMOUNT+r")\s*(?:уложиться|уложимся|уложить[а-яё]*)",
    "offer_question": r"\bза\s+(?P<price>"+AMOUNT+r")\s+(?:договоримся|договориться|отдадите|продадите|забер[её]те|возьм[её]те|сделаете|сможете|уступите|готовы (?:взять|отдать|сделать))\b",
    "ready": r"\b(?:готов(?:а|ы)?\s+(?:заплатить|дать|отдать|купить|взять)|(?:могу|можем)\s+(?:заплатить|дать|отдать|купить|взять))\s+(?:за\s+|до\s+)?(?P<price>"+AMOUNT+r")",
    "agree": r"\b(?:договорились|согласен|согласна|согласны)\s+(?:на|за)\s+(?P<price>"+AMOUNT+r")",
    "want": r"\b(?:хочу|хотелось бы|хотел[аи]? бы)\s+(?:за|до|в пределах)\s+(?P<price>"+AMOUNT+r")",
}
PATTERNS = {k: re.compile(v, re.I) for k,v in PATTERNS.items()}

def rules(row):
    out = collections.defaultdict(list)
    for t in json.loads(row["payload"]):
        if t["side"]:
            continue
        for k,pat in PATTERNS.items():
            for m in pat.finditer(t["text"]):
                price=m["price"].strip()
                if price not in out[k]:
                    out[k].append(price)
    return {k:x[-1] for k,x in out.items() if len(x)==1 or k=="form"}

def audit(rows, labelled):
    counts=collections.Counter()
    correct=collections.Counter()
    for r in rows:
        for k,p in rules(r).items():
            key=(r["vertical"],k)
            counts[key]+=1
            if labelled and p==r["target"]:
                correct[key]+=1
    return [{"vertical":v,"rule":k,"matches":n,
             **({"correct":correct[v,k],"precision":correct[v,k]/n} if labelled else {})}
            for (v,k),n in sorted(counts.items())]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path)
    source.add_argument("--data-dir",type=Path)
    args=parser.parse_args()
    train,val,test=load_data(args.archive,args.data_dir)
    print(json.dumps({s:audit(rows,s!="test") for s,rows in
                      zip(("train","val","test"),(train,val,test))},
                     ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
