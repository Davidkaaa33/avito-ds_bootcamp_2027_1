"""Replay a private review checkpoint; this is not automatic LLM inference."""
import argparse,csv,json,hashlib
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',type=Path,required=True)
 p.add_argument('--patch',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 with a.base.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 byid={r['chat_id']:r for r in rows}
 assert len(byid)==len(rows)
 seen=set()
 for x in json.loads(a.patch.read_text(encoding='utf8')):
  cid=x['chat_id']
  if cid in seen or cid not in byid or byid[cid]['target_price']!=x['before']:
   raise ValueError(f'Checkpoint mismatch for {cid}')
  seen.add(cid);byid[cid]['target_price']=x['after']
 with a.output.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['chat_id','target_price']);w.writeheader();w.writerows(rows)
 print(len(rows),len(seen),hashlib.sha256(a.output.read_bytes()).hexdigest())
if __name__=='__main__':main()
