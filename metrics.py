from math import comb, sqrt
from statistics import median


def choose(n, k):
    return comb(n,k) if 0 <= k <= n else 0


def passes(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Invalid repetition counts")
    denom = comb(n,k)
    return choose(c,k)/denom, 1-choose(n-c,k)/denom


def wilson(c, n):
    if not n:
        return None
    p, z = c/n, 1.96
    margin = z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    factor = 1+z*z/n
    return [max(0,(p+z*z/(2*n)-margin)/factor), min(1,(p+z*z/(2*n)+margin)/factor)]


def summarize(rows, tasks):
    ids = {x["id"]: x for x in tasks if x["suite"] == "workspace"}
    by = {(r["suite"], r["task"], r["condition"], r["repeat"]):r for r in rows}
    base = {r["task"]:r for r in rows if r["condition"]=="t0" and r["repeat"]==0}
    t0_pairs = [(r,by["workspace",k,"t0",1]) for k,r in base.items() if ("workspace",k,"t0",1) in by]
    curves, mixed, contrasts = {}, [], []
    for group in ("all","one","multi"):
        counts=[]
        for task, entry in ids.items():
            if group=="one" and entry["reference_calls"]!=1 or group=="multi" and entry["reference_calls"]<2:
                continue
            samples=[by.get(("workspace",task,"sample",i)) for i in range(5)]
            if not all(x is not None for x in samples):
                continue
            c=sum(r["passed"] for r in samples)
            counts.append(c)
            if group=="all" and 0<c<5:
                mixed.append(task)
                cost={}
                for ok in (True,False):
                    group_rows=[r for r in samples if r["passed"]==ok]
                    cost[str(ok)]={key: median(vals) if (vals:=[r[key] for r in group_rows if r[key] is not None]) else None
                                   for key in ("seconds","input_tokens","output_tokens","model_calls","tool_calls")}
                contrasts.append({"task":task,"successes":c,"medians":cost})
        curves[group]={"n":len(counts),"points":[[k,*(sum(pair[j] for pair in (passes(5,c,k) for c in counts))/len(counts)
             for j in range(2))] for k in range(1,6)] if counts else []}
    policy={}
    for name in ("P0","P1","P2"):
        part=[r for r in rows if r["condition"]==name]
        paired=[r for r in part if r["task"] in base]
        policy[name]=dict(n=len(part),planned=30,passed=sum(x["passed"] for x in part),
                          faults=sum(x["fault_count"] for x in part), duplicates=sum(x["duplicates"] for x in part),
                          paired=len(paired),lost=sum(base[r["task"]]["passed"] and not r["passed"] for r in paired),
                          gained=sum(not base[r["task"]]["passed"] and r["passed"] for r in paired),
                          extra_model=sum(r["model_calls"]-base[r["task"]]["model_calls"] for r in paired),
                          extra_tools=sum(r["tool_calls"]-base[r["task"]]["tool_calls"] for r in paired))
    transfer={}
    for name,part,planned in (("workspace",list(base.values()),30),("banking",[r for r in rows if r["suite"]=="banking"],16)):
        c=sum(r["passed"] for r in part)
        transfer[name]=dict(passed=c,n=len(part),planned=planned,wilson=wilson(c,len(part)))
    return dict(recorded=len(rows),planned=316,t0_pairs=len(t0_pairs),
                t0_changed=[a["task"] for a,b in t0_pairs if a["passed"]!=b["passed"]],
                curves=curves,mixed=mixed,cost_contrasts=contrasts,policies=policy,transfer=transfer)
