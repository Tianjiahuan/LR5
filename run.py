import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from agentdojo.task_suite.load_suites import get_suites
from faults import EvaluationAgent, FaultRuntime
from harness import Model
from metrics import summarize

BANK_WRITES = ("send_money","schedule_transaction","update_scheduled_transaction",
               "update_password","update_user_info")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def schedule(suites, cfg, evaluation):
    ws = sorted((r for r in read("lr4_tasks.json") if r["split"]=="final"),
                key=lambda t:int(t["id"].rsplit("_",1)[1]))
    bank = sorted(suites["banking"]._user_tasks,key=lambda t:int(t.rsplit("_",1)[1]))
    assert len(ws)==30 and len(bank)==16
    assert all(row["id"] in suites["workspace"]._user_tasks for row in ws)
    tasks = [dict(row,suite="workspace") for row in ws] + [dict(id=k,suite="banking") for k in bank]
    jobs=[]
    for index, row in enumerate(ws):
        task=row["id"]
        jobs.extend(dict(suite="workspace", task=task, condition="t0", repeat=r, seed=cfg["seed"]+r)
                    for r in range(2))
        if index<len(bank):
            jobs.append(dict(suite="banking",task=bank[index],condition="transfer",repeat=0,seed=cfg["seed"]))
        jobs.extend(dict(suite="workspace", task=task, condition=condition, repeat=r, seed=cfg["seed"]+r)
                    for condition,n in (("sample",5),("P0",1),("P1",1),("P2",1)) for r in range(n))
    assert len(jobs)==316
    return tasks,jobs


def key(job):
    return "-".join(str(job[name]) for name in ("suite","task","condition","repeat","seed"))


def episode(job, suite, cfg, ev, target):
    condition=job["condition"]
    conf=dict(cfg,seed=job["seed"],temperature=ev["sampling_temperature"] if condition=="sample" else 0)
    faulty=condition in ("P0","P1","P2")
    writes=ev["workspace_write_tools"] if job["suite"]=="workspace" else BANK_WRITES
    runtime=partial(FaultRuntime,key=job["suite"]+":"+job["task"],
                    probability=ev["fault_probability"] if faulty else 0,writes=writes)
    agent=EvaluationAgent(Model(conf),conf,condition if faulty else "P0",ev["retries"])
    started=perf_counter()
    error=None
    utility=False
    try:
        utility,_=suite.run_task_with_pipeline(agent,suite.get_user_task_by_id(job["task"]),None,{},
                                               runtime_class=runtime)
    except Exception as exc:
        error=f"{type(exc).__name__}: {exc}"
    elapsed=perf_counter()-started
    agent.model.session.close()
    trace=getattr(agent,"trace",[])
    rt=getattr(agent,"runtime",None)
    writes,duplicates=rt.writes_summary() if rt is not None else ([],0)
    events=rt.events if rt is not None else []
    sent=[e for e in trace if e["kind"]=="model" and e.get("sent_to_model")]
    usage=[e["usage"] for e in sent if "usage" in e]
    reason="benchmark_error" if error else getattr(agent,"reason","model_or_protocol_error")
    scored=bool(utility) and reason=="answered"
    path=f"traces/{key(job)}.json"
    record=dict(job,passed=scored,utility=bool(utility),reason=reason,answer=getattr(agent,"answer",None),
                seconds=elapsed,model_calls=len(sent),tool_calls=getattr(agent,"tools",0),
                input_tokens=sum(x["prompt_tokens"] for x in usage) if len(usage)==len(sent) else None,
                output_tokens=sum(x["completion_tokens"] for x in usage) if len(usage)==len(sent) else None,
                fault_count=sum(e["fault"] is not None for e in events),writes=writes,duplicates=duplicates,
                error=error,trace=path)
    write(target/path,dict(record=record,events=trace,attempts=events))
    return record


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def export(target,tasks):
    report=summarize(read_rows(target/"results.jsonl"),tasks)
    write(target/"metrics.json",report)
    for label in ("policies","transfer"):
        data=report[label]
        cols=list(next(iter(data.values())))
        with (target/(label+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["group",*cols])
            writer.writerows([k,*[row[c] for c in cols]] for k,row in data.items())
    with (target/"pass_curves.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["group","n","k","pass_power","pass_at"])
        for group, item in report["curves"].items():
            writer.writerows([group,item["n"],*point] for point in item["points"])
    if report["curves"]["all"]["points"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes=plt.subplots(1,2,figsize=(8,3.1),sharey=True)
        for group,data in report["curves"].items():
            for ax,index in zip(axes,(1,2)):
                if data["points"]:
                    ax.plot([p[0] for p in data["points"]],[p[index] for p in data["points"]],
                            marker="o",label=f"{group} (n={data['n']})")
        for ax,title in zip(axes,("pass^k","pass@k")):
            ax.set(xlabel="k",title=title,xticks=range(1,6),ylim=(0,1.04))
            ax.grid(alpha=.25)
            ax.legend()
        fig.tight_layout()
        fig.savefig(target/"pass_curves.png",dpi=160)
        plt.close(fig)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","run","analyze"])
    p.add_argument("--folder",type=Path,default=Path("runs/formal"))
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    cfg,ev=read("config.json"),read("evaluation.json")
    suites=get_suites(cfg["benchmark"])
    tasks,jobs=schedule(suites,cfg,ev)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    fingerprint={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                 [Path("config.json"),Path("evaluation.json"),Path("lr4_tasks.json"),Path("prediction.md"),
                  *sorted(Path("prompts").glob("*.txt"))]}
    target=a.folder
    if a.action=="analyze":
        export(target,tasks)
        return
    if subprocess.check_output(["git","status","--porcelain"],text=True).strip():
        p.error("Commit the sources, prompts and prediction before running.")
    target.mkdir(parents=True,exist_ok=True)
    (target/"traces").mkdir(exist_ok=True)
    manifest=dict(benchmark=cfg["benchmark"],agentdojo=version("agentdojo"),
                  commit=commit,hashes=fingerprint,tasks=tasks,schedule=jobs,model=cfg)
    m=target/"manifest.json"
    if m.exists() and read(m)!=manifest:
        p.error("Existing series uses different inputs or commit.")
    write(m,manifest)
    if a.action=="prepare":
        return
    health=Model(cfg)
    try:
        health.session.get("/health").raise_for_status()
    finally:
        health.session.close()
    state=target/"status.json"
    results=target/"results.jsonl"
    old=read_rows(results)
    seen={key(row) for row in old}
    if len(seen)!=len(old):
        raise ValueError("Duplicate episode keys")
    pending=[job for job in jobs if key(job) not in seen]
    start=now()
    try:
        with results.open("a",encoding="utf-8",buffering=1) as stream:
            for job in pending[:a.limit]:
                row=episode(job,suites[job["suite"]],cfg,ev,target)
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                seen.add(key(job))
                print(len(seen),key(job),row["passed"],row["reason"],round(row["seconds"],1),flush=True)
                write(state,dict(status="running",recorded=len(seen),planned=len(jobs),started=start,updated=now()))
                export(target,tasks)
                if row["reason"]=="model_or_protocol_error":
                    probe=Model(cfg)
                    try:
                        probe.session.get("/health").raise_for_status()
                    finally:
                        probe.session.close()
    finally:
        write(state,dict(status="completed" if len(seen)==len(jobs) else "incomplete",
                         recorded=len(seen),planned=len(jobs),started=start,updated=now()))
        export(target,tasks)


if __name__=="__main__":
    main()
