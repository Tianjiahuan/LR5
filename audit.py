"""Select a reproducible sample for independent manual review."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from run import key, read, read_rows


def order(row):
    return hashlib.sha256(("lr5-audit:"+key(row)).encode()).digest()


def select(rows):
    baselines=[r for r in rows if r["condition"]=="transfer" or
               (r["condition"]=="t0" and r["repeat"]==0)]
    baseline_keys={key(r) for r in baselines}
    pool=baselines+[r for r in rows if key(r) not in baseline_keys]
    wins=sorted((r for r in pool if r["passed"]),key=lambda r:(key(r) not in baseline_keys, order(r)))
    losses=sorted((r for r in pool if not r["passed"]),key=lambda r:(key(r) not in baseline_keys, order(r)))
    selected=[]
    for domain in ("workspace","banking"):
        first=next((r for r in wins if r["suite"]==domain),None)
        if first:
            selected.append(first)
    used={key(r) for r in selected}
    return (selected+[r for r in wins if key(r) not in used])[:10]+losses[:5]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    folder=a.folder
    dest=folder/"audit.csv"
    previous={}
    if dest.exists():
        with dest.open(encoding="utf-8-sig",newline="") as stream:
            previous={r["key"]:r for r in csv.DictReader(stream)}
    selected=select(read_rows(folder/"results.jsonl"))
    with dest.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["key","task_prompt","answer","judge","human","reason","trace"])
        for row in selected:
            tag=key(row)
            history=read(folder/row["trace"])["events"]
            first=next((e for e in history if e["kind"]=="model"),None)
            query=next((m["content"] for m in first["input"]["messages"] if m["role"]=="user"),"") if first else ""
            old=previous.get(tag,{})
            w.writerow([tag,query,row["answer"],int(row["passed"]),old.get("human",""),
                        old.get("reason",""),row["trace"]])


if __name__=="__main__":
    main()
