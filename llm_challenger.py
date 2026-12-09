"""Export independent local LLM predictions for a conservative hybrid ensemble."""
import argparse
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import llm_ensemble as llm
from span_coverage import SpanCandidates
from solve import load_data, metrics, write_answer

llm.VIEWS.extend([
    "Проверь каждое число покупателя: это бюджет, встречное предложение, согласие, отказ, цена из объявления или неценовое число? Выбери максимальную из действительных цен покупателя; при отсутствии верни 0.",
    "Особенно строго проверяй NONE: короткое число после вопроса о бюджете может быть предложением; вопрос о текущей цене сам по себе не является торгом. Сравни значения сумм, а не длины строк. Выбери только точный ID кандидата.",
    "Учитывай весь ход переговоров, а не только последнюю реплику. Не выбирай отклонённую покупателем чужую цену. Учитывай условные предложения и контекст сокращений; из принятого диапазона выбери верхнюю границу."
])

class Empty:
    def examples(self, row, k):
        return []

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path)
    source.add_argument("--data-dir",type=Path)
    ap.add_argument("--model",required=True)
    ap.add_argument("--url",default="http://127.0.0.1:8000/v1")
    ap.add_argument("--view",type=int,choices=range(len(llm.VIEWS)),default=2)
    ap.add_argument("--shots",type=int,default=4)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--max-tokens",type=int,default=4096)
    ap.add_argument("--cache",type=Path,default=Path("llm_cache.sqlite"))
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--val-only",action="store_true")
    args=ap.parse_args()
    u=urlparse(args.url)
    if u.scheme not in ("http","https") or u.hostname not in ("127.0.0.1","localhost","::1") or u.username or u.password:
        ap.error("Only local inference endpoints are supported")
    if args.shots<0 or min(args.workers,args.max_tokens)<1:
        ap.error("Invalid inference parameters")
    train,val,test=load_data(args.archive,args.data_dir)
    gen=SpanCandidates(r["target"] for r in train)
    retrieval=llm.Retrieval(train) if args.shots else Empty()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(args.cache)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS predictions(hash TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        p=llm.predict(val,gen,retrieval,args.model,args.url,args.view,args,db)
        write_answer(args.output_dir/"val_predictions.csv",val,p)
        report={"model":args.model,"view":args.view,"shots":args.shots,
                "metrics":metrics(np.array([r["vertical"] for r in val]),
                                  np.array([r["target"] for r in val]),p)}
        (args.output_dir/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))
        if not args.val_only:
            p=llm.predict(test,gen,retrieval,args.model,args.url,args.view,args,db)
            write_answer(args.output_dir/"test_predictions.csv",test,p)
    finally:
        db.close()

if __name__=="__main__":
    main()
